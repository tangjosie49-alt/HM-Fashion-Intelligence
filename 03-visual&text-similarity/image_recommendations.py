
# ============================================================
# H&M Recommendation Engine
# Live Image and Multimodal Recommendations — Notebook 10
#
# Purpose:
#   1. Query the existing image ChromaDB on EC2.
#   2. Support CLIP, FashionCLIP, and SigLIP2.
#   3. Support three FashionCLIP fusion configurations.
#   4. Return Top-k recommendations and product metadata.
#
# Important:
#   - Uses stored embeddings from ChromaDB.
#   - Does NOT regenerate embeddings.
#   - Does NOT read precomputed recommendation CSVs.
#   - Does NOT modify the database.
# ============================================================

from functools import lru_cache

import chromadb

from streamlitbackend import config


# ------------------------------------------------------------
# 1. Connect to Existing Image ChromaDB
# ------------------------------------------------------------

@lru_cache(maxsize=1)
def get_image_client():
    """Reuse the persistent image ChromaDB connection."""

    return chromadb.PersistentClient(
        path=str(config.IMAGE_CHROMA_PATH)
    )


@lru_cache(maxsize=10)
def get_collection(collection_name):
    """Open an existing collection without rebuilding it."""

    return get_image_client().get_collection(
        name=collection_name,
        embedding_function=None
    )


# ------------------------------------------------------------
# 2. Validate Input Article and Top-k
# ------------------------------------------------------------

def validate_article_id(article_id):
    """Preserve leading zeros in H&M article IDs."""

    article_id = str(article_id).strip().zfill(10)

    if len(article_id) != 10 or not article_id.isdigit():
        raise ValueError("Article ID must contain 10 digits.")

    return article_id


# ------------------------------------------------------------
# 3. Shared Live Similarity Search
#
# Same retrieval rules as Notebook 10:
# - Get the query vector from ChromaDB.
# - Search the same collection.
# - Exclude the query article.
# - Return Top-k using cosine similarity.
# ------------------------------------------------------------

def retrieve_recommendations(
    article_id,
    collection_name,
    method,
    top_k=config.DEFAULT_TOP_K
):

    article_id = validate_article_id(article_id)

    if (
        not isinstance(top_k, int)
        or isinstance(top_k, bool)
        or top_k < 1
    ):
        raise ValueError("top_k must be a positive integer.")

    collection = get_collection(collection_name)

    count = collection.count()

    if top_k >= count:
        raise ValueError(
            f"top_k must be smaller than {count}."
        )

    # Retrieve the product's stored embedding.
    query = collection.get(
        ids=[article_id],
        include=["embeddings"]
    )

    if not query["ids"]:
        raise ValueError(
            f"Article {article_id} is not available "
            "in this image/multimodal collection."
        )

    embeddings = query["embeddings"]

    if embeddings is None or len(embeddings) == 0:
        raise RuntimeError(
            f"No stored embedding found for {article_id}."
        )

    query_vector = embeddings[0].tolist()

    # Live nearest-neighbor search against ChromaDB.
    search = collection.query(
        query_embeddings=[query_vector],
        n_results=min(count, top_k + 5),
        include=["metadatas", "distances"]
    )

    recommendations = []

    for candidate_id, metadata, distance in zip(
        search["ids"][0],
        search["metadatas"][0],
        search["distances"][0]
    ):

        # Do not recommend the original article.
        if candidate_id == article_id:
            continue

        metadata = metadata or {}

        recommendations.append({
            "query_article_id": article_id,
            "article_id": candidate_id,
            "rank": len(recommendations) + 1,
            "method": method,
            "collection": collection_name,

            # Product information already in ChromaDB.
            "prod_name": metadata.get("prod_name"),
            "product_type_name": metadata.get(
                "product_type_name"
            ),
            "colour_group_name": metadata.get(
                "colour_group_name"
            ),
            "graphical_appearance_name": metadata.get(
                "graphical_appearance_name"
            ),

            # Similarity score from cosine distance.
            "cosine_similarity": round(
                1 - float(distance), 4
            ),

            "same_product_family": (
                candidate_id[:7] == article_id[:7]
            )
        })

        if len(recommendations) == top_k:
            break

    if len(recommendations) != top_k:
        raise RuntimeError(
            f"Only {len(recommendations)} results found; "
            f"expected {top_k}."
        )

    return recommendations


# ============================================================
# 4. Image-Only Recommendations
#
# Available models:
#   CLIP
#   FashionCLIP
#   SigLIP2
# ============================================================

def get_image_recommendations(
    article_id,
    top_k=config.DEFAULT_TOP_K,
    model=None
):
    """Find visually similar products using image vectors."""

    if model is None:
        collection_name = config.DEFAULT_IMAGE_COLLECTION

    elif model in config.IMAGE_COLLECTIONS:
        collection_name = config.IMAGE_COLLECTIONS[model]

    else:
        raise ValueError(
            "Invalid image model. Choose CLIP, "
            "FashionCLIP, or SigLIP2."
        )

    return retrieve_recommendations(
        article_id=article_id,
        collection_name=collection_name,
        method="image_similarity",
        top_k=top_k
    )


# ============================================================
# 5. Image + Text Recommendations
#
# Available FashionCLIP fusion configurations:
#   image_25_text_75
#   image_50_text_50 (default)
#   image_75_text_25
# ============================================================

def get_multimodal_recommendations(
    article_id,
    top_k=config.DEFAULT_TOP_K,
    fusion=None
):
    """Find similar products using fused image/text vectors."""

    if fusion is None:
        collection_name = (
            config.DEFAULT_MULTIMODAL_COLLECTION
        )

    elif fusion in config.MULTIMODAL_COLLECTIONS:
        collection_name = (
            config.MULTIMODAL_COLLECTIONS[fusion]
        )

    else:
        raise ValueError(
            "Invalid fusion option. Choose "
            "image_25_text_75, image_50_text_50, "
            "or image_75_text_25."
        )

    return retrieve_recommendations(
        article_id=article_id,
        collection_name=collection_name,
        method="multimodal_similarity",
        top_k=top_k
    )


# ============================================================
# 6. Validate the Six Collections
#
# Runs only when executing this script directly.
# Does not run when Streamlit imports the functions.
# ============================================================

if __name__ == "__main__":

    test_articles = [
        "0108775015",  # Black strap top
        "0577396001",  # White embroidered dress
        "0783707004"   # Patterned socks
    ]

    print("\n===== IMAGE + MULTIMODAL TESTS =====")

    for article_id in test_articles:

        print(f"\nQuery article: {article_id}")

        # Check all three image models.
        for model in config.IMAGE_COLLECTIONS:

            results = get_image_recommendations(
                article_id,
                top_k=5,
                model=model
            )

            assert len(results) == 5

            print(f"Image {model}: PASS")

        # Check all three multimodal configurations.
        for fusion in config.MULTIMODAL_COLLECTIONS:

            results = get_multimodal_recommendations(
                article_id,
                top_k=5,
                fusion=fusion
            )

            assert len(results) == 5

            print(f"Multimodal {fusion}: PASS")

    # Show actual default recommendation outputs.
    test_id = "0783707004"

    image_results = get_image_recommendations(test_id)

    multimodal_results = (
        get_multimodal_recommendations(test_id)
    )

    print("\n===== DEFAULT IMAGE TOP-5 =====")

    for item in image_results:
        print(
            item["rank"],
            item["article_id"],
            item["cosine_similarity"]
        )

    print("\n===== DEFAULT MULTIMODAL TOP-5 =====")

    for item in multimodal_results:
        print(
            item["rank"],
            item["article_id"],
            item["cosine_similarity"]
        )

    print(
        "\nSUCCESS — All six image and multimodal "
        "recommendation approaches passed."
    )
