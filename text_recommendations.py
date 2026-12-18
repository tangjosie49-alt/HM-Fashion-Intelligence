
"""
H&M Recommendation Engine — Live MiniLM Text Recommendations

Notebook 08 business cases:
1. Explore Existing Variants
2. Standard Text Similarity
3. Discover Similar Designs

All results come from live ChromaDB queries.
No recommendation CSVs or new embeddings are needed.
"""

from functools import lru_cache

import chromadb

from streamlitbackend import config


# ============================================================
# 1. Connect to the Existing EC2 ChromaDB
# ============================================================

@lru_cache(maxsize=3)
def _collection(experiment="B"):
    """Open an existing text collection without rebuilding it."""

    names = {
        "A": config.BASELINE_TEXT_COLLECTION,
        "B": config.DEFAULT_TEXT_COLLECTION,
    }

    experiment = str(experiment).upper()

    if experiment not in names:
        raise ValueError("Experiment must be A or B.")

    client = chromadb.PersistentClient(
        path=str(config.TEXT_CHROMA_PATH)
    )

    return client.get_collection(
        name=names[experiment],
        embedding_function=None
    )


def _article_id(article_id):
    """Preserve H&M article IDs, including leading zeros."""

    article_id = str(article_id).strip().zfill(10)

    if len(article_id) != 10 or not article_id.isdigit():
        raise ValueError("Expected a 10-digit article ID.")

    return article_id


def _query_article(collection, article_id, include_vector=False):
    """Retrieve the selected product and its stored embedding."""

    fields = (
        ["metadatas", "embeddings"]
        if include_vector
        else ["metadatas"]
    )

    record = collection.get(
        ids=[article_id],
        include=fields
    )

    if not record["ids"]:
        raise ValueError(
            f"Article {article_id} is missing from ChromaDB."
        )

    metadata = record["metadatas"][0] or {}

    if include_vector:

        vectors = record["embeddings"]

        if vectors is None or len(vectors) == 0:
            raise RuntimeError(
                f"Missing stored embedding for {article_id}."
            )

        return metadata, vectors[0].tolist()

    return metadata


def _family(metadata, article_id):
    """Read the original 7-digit H&M product family."""

    family = metadata.get("product_code")

    if not family:
        raise ValueError(
            f"Missing product_code for {article_id}."
        )

    return str(family)


def _result(query_id, article_id, metadata,
            method, experiment, score=None):
    """Return a consistent result structure for Streamlit."""

    metadata = metadata or {}

    return {
        "query_article_id": query_id,
        "article_id": str(article_id),
        "method": method,
        "experiment": experiment,
        "product_code": metadata.get("product_code"),
        "prod_name": metadata.get("prod_name"),
        "product_type_name": metadata.get("product_type_name"),
        "colour_group_name": metadata.get("colour_group_name"),
        "graphical_appearance_name": metadata.get(
            "graphical_appearance_name"
        ),
        "section_name": metadata.get("section_name"),
        "index_group_name": metadata.get("index_group_name"),
        "cosine_similarity": (
            round(float(score), 4)
            if score is not None else None
        ),
    }


# ============================================================
# 2. Business Case 1 — Explore Existing Variants
#
# Same product family, excluding original article.
# Does not use cosine similarity.
# ============================================================

def explore_existing_variants(query_id, experiment="B"):

    query_id = _article_id(query_id)

    collection = _collection(experiment)

    original = _query_article(collection, query_id)

    family = _family(original, query_id)

    # Live metadata lookup in ChromaDB.
    matches = collection.get(
        where={"product_code": family},
        include=["metadatas"]
    )

    results = []

    for article_id, metadata in zip(
        matches["ids"],
        matches["metadatas"]
    ):

        if article_id == query_id:
            continue

        metadata = metadata or {}

        row = _result(
            query_id,
            article_id,
            metadata,
            "existing_variants",
            experiment.upper()
        )

        original_color = original.get("colour_group_name")
        candidate_color = metadata.get("colour_group_name")

        row["different_color_group"] = (
            original_color != candidate_color
            if original_color is not None
            and candidate_color is not None
            else None
        )

        original_pattern = original.get(
            "graphical_appearance_name"
        )
        candidate_pattern = metadata.get(
            "graphical_appearance_name"
        )

        row["different_pattern"] = (
            original_pattern != candidate_pattern
            if original_pattern is not None
            and candidate_pattern is not None
            else None
        )

        results.append(row)

    # Match the original Notebook 08 sorting approach.
    results.sort(
        key=lambda row: (
            row["colour_group_name"] or "",
            row["graphical_appearance_name"] or "",
            row["article_id"]
        )
    )

    for rank, row in enumerate(results, start=1):
        row["rank"] = rank

    return results


# ============================================================
# 3. Business Case 2 — Standard Text Similarity
#
# Live nearest-neighbor search in ChromaDB.
# Excludes original article, but NOT its family.
# ============================================================

def find_similar_products(
    query_id,
    top_k=config.DEFAULT_TOP_K,
    experiment="B",
    exclude_same_family=False
):

    query_id = _article_id(query_id)

    if not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer.")

    collection = _collection(experiment)

    original, vector = _query_article(
        collection,
        query_id,
        include_vector=True
    )

    where_filter = None

    if exclude_same_family:
        where_filter = {
            "product_code": {
                "$ne": _family(original, query_id)
            }
        }

    # Search using the embedding already stored in ChromaDB.
    search = collection.query(
        query_embeddings=[vector],
        n_results=min(collection.count(), top_k + 1),
        where=where_filter,
        include=["metadatas", "distances"]
    )

    results = []

    for article_id, metadata, distance in zip(
        search["ids"][0],
        search["metadatas"][0],
        search["distances"][0]
    ):

        if article_id == query_id:
            continue

        similarity = 1 - float(distance)

        # No threshold by default, as selected in Notebook 08.
        threshold = config.MIN_COSINE_SIMILARITY

        if threshold is not None and similarity < threshold:
            continue

        results.append(
            _result(
                query_id,
                article_id,
                metadata,
                "text_similarity",
                experiment.upper(),
                similarity
            )
        )

        if len(results) == top_k:
            break

    for rank, row in enumerate(results, start=1):
        row["rank"] = rank

    return results


# ============================================================
# 4. Business Case 3 — Discover Similar Designs
#
# Default rules from Notebook 08:
# - Same broad customer group
# - Same product type
# - Exclude original product family
# - One article per recommended family
# ============================================================

def discover_similar_designs(
    query_id,
    experiment="B",
    top_k=config.DEFAULT_TOP_K,
    customer_scope="same_group",
    exclude_query_family=True,
    unique_families=True,
    same_product_type=True
):

    query_id = _article_id(query_id)

    if not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer.")

    if customer_scope not in {
        "same_group", "same_section", "all"
    }:
        raise ValueError("Invalid customer_scope.")

    collection = _collection(experiment)

    original, vector = _query_article(
        collection,
        query_id,
        include_vector=True
    )

    conditions = []

    if customer_scope == "same_group":

        group = original.get("index_group_name")

        if not group:
            raise ValueError("Missing index_group_name.")

        conditions.append({"index_group_name": group})

    elif customer_scope == "same_section":

        section = original.get("section_name")

        if not section:
            raise ValueError("Missing section_name.")

        conditions.append({"section_name": section})

    if same_product_type:

        product_type = original.get("product_type_name")

        if not product_type:
            raise ValueError("Missing product_type_name.")

        conditions.append({
            "product_type_name": product_type
        })

    if exclude_query_family:

        conditions.append({
            "product_code": {
                "$ne": _family(original, query_id)
            }
        })

    # Combine ChromaDB eligibility filters.
    if len(conditions) > 1:
        where_filter = {"$and": conditions}
    elif len(conditions) == 1:
        where_filter = conditions[0]
    else:
        where_filter = None

    results = []

    # Gradually widen the search if distinct families are scarce.
    # Bound the retrieval pool for future full-catalog scaling.
    pool_sizes = sorted({
        min(collection.count(), size)
        for size in [
            max(20, top_k * 5),
            100,
            300,
            1000
        ]
    })

    for pool_size in pool_sizes:

        if pool_size < 1:
            break

        search = collection.query(
            query_embeddings=[vector],
            n_results=pool_size,
            where=where_filter,
            include=["metadatas", "distances"]
        )

        results = []
        seen_families = set()

        for article_id, metadata, distance in zip(
            search["ids"][0],
            search["metadatas"][0],
            search["distances"][0]
        ):

            if article_id == query_id:
                continue

            metadata = metadata or {}
            family = metadata.get("product_code")

            if unique_families and not family:
                continue

            if unique_families and family in seen_families:
                continue

            similarity = 1 - float(distance)

            threshold = config.MIN_COSINE_SIMILARITY

            if threshold is not None and similarity < threshold:
                continue

            seen_families.add(family)

            results.append(
                _result(
                    query_id,
                    article_id,
                    metadata,
                    "similar_designs",
                    experiment.upper(),
                    similarity
                )
            )

            if len(results) == top_k:
                break

        if (
            len(results) == top_k
            or len(search["ids"][0]) < pool_size
        ):
            break

    for rank, row in enumerate(results, start=1):
        row["rank"] = rank

    return results


# ============================================================
# 5. Validate All Three Business Cases
#
# Runs only when executing this script directly.
# Does NOT run when Streamlit imports the functions.
# ============================================================

if __name__ == "__main__":

    test_cases = {
        "0108775015": 2,   # Black strap top
        "0577396001": 0,   # White embroidered dress
        "0783707004": 74   # Patterned socks
    }

    print("\n===== LIVE TEXT RECOMMENDATION TESTS =====")

    for query_id, expected_variants in test_cases.items():

        variants = explore_existing_variants(query_id)

        standard = find_similar_products(query_id)

        designs = discover_similar_designs(query_id)

        print(f"\nQuery article: {query_id}")
        print("Existing variants:", len(variants))
        print("Standard similarity:", len(standard))
        print("Similar designs:", len(designs))

        print(
            "Standard Top-5:",
            [row["article_id"] for row in standard]
        )

        print(
            "Design Top-5:",
            [row["article_id"] for row in designs]
        )

        assert len(variants) == expected_variants
        assert len(standard) == config.DEFAULT_TOP_K
        assert len(designs) == config.DEFAULT_TOP_K

        assert all(
            row["article_id"] != query_id
            for row in standard + designs
        )

        assert len({
            row["product_code"] for row in designs
        }) == len(designs)

    print(
        "\nSUCCESS — All three Notebook 08 "
        "business cases passed."
    )
