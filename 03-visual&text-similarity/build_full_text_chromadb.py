
"""
H&M Recommendation Engine
Full-Catalog MiniLM Experiment B ChromaDB Construction

Based on Notebooks 06, 07 and 08.

Purpose:
1. Validate saved full-catalog embeddings and metadata.
2. Build a persistent ChromaDB collection using cosine distance.
3. Preserve metadata required by recommendation functions.
4. Verify stored products, vectors and similarity retrieval.
5. Save a database construction manifest.

Execution environment: AWS EC2

Important:
- No new embeddings are generated.
- Existing prototype collections are preserved.
- Streamlit configuration is not changed automatically.
"""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import chromadb
import numpy as np


# ============================================================
# 1. Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = (
    PROJECT_ROOT / "embeddings" / "minilm" / "full"
)

CHROMA_DIR = (
    PROJECT_ROOT / "databases" / "text_chromadb"
)

COLLECTION_NAME = "hm_similarity_b_full_v1"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

EXPECTED_ROWS = 105_542
EMBEDDING_DIM = 384

# Same insertion batch size used in Notebook 08.
INSERT_BATCH_SIZE = 200

# Original evaluation products from Notebook 08.
TEST_ARTICLES = {
    "Black strap top": "0108775015",
    "White embroidered dress": "0577396001",
    "Rainbow-patterned socks": "0783707004"
}


# ============================================================
# 2. Metadata Configuration
# ============================================================

# Preserve Notebook 08 metadata fields and include additional
# attributes required by the recommendation backend.

METADATA_FIELDS = [
    "article_id",
    "product_code",
    "prod_name",
    "product_type_name",
    "product_group_name",
    "colour_group_name",
    "graphical_appearance_name",
    "section_name",
    "garment_group_name",
    "index_group_name",
    "detail_desc"
]

REQUIRED_FIELDS = set(METADATA_FIELDS) | {
    "embedding_text_b"
}

# Missing-value rules from Notebook 08, Section 3B.
INVALID_VALUES = {
    "",
    "unknown",
    "none",
    "null",
    "nan",
    "n/a",
    "na",
    "missing",
    "not available"
}


def clean_metadata_value(field, value):
    """
    Return an informative metadata value as a string.

    Missing or uninformative attributes are omitted.
    The product itself is not removed.
    """

    if value is None:
        return None

    cleaned = str(value).strip()

    if cleaned.lower() in INVALID_VALUES:
        return None

    # Follow Notebook 08's garment-group cleaning rule.
    if (
        field == "garment_group_name"
        and cleaned.lower() == "special offers"
    ):
        return None

    return cleaned


def prepare_metadata(product):
    """
    Prepare a product metadata dictionary for ChromaDB.
    """

    item = {}

    for field in METADATA_FIELDS:

        value = clean_metadata_value(
            field,
            product.get(field)
        )

        if value is not None:
            item[field] = value

    return item


# ============================================================
# 3. Validate the Completed Embedding Run
# ============================================================

def validate_manifest(input_dir):
    """
    Confirm that full-catalog embedding generation
    completed successfully.
    """

    manifest_path = input_dir / "manifest.json"
    settings_path = input_dir / "run_settings.json"

    if not manifest_path.exists():
        raise FileNotFoundError(
            "Completion manifest not found. "
            "Finish embedding generation first."
        )

    if not settings_path.exists():
        raise FileNotFoundError(
            "run_settings.json is missing."
        )

    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    settings = json.loads(
        settings_path.read_text(encoding="utf-8")
    )

    expected_settings = {
        "mode": "full",
        "model": MODEL_NAME,
        "experiment": "B",
        "text_column": "embedding_text_b",
        "normalized_embeddings": True,
        "embedding_dimensions": EMBEDDING_DIM,
        "article_count": EXPECTED_ROWS
    }

    # Verify the model and experiment configuration.
    for key, expected in expected_settings.items():

        actual = manifest.get(key)

        if actual != expected:
            raise ValueError(
                f"Unexpected manifest setting: {key}. "
                f"Expected {expected}, found {actual}."
            )

        if settings.get(key) != expected:
            raise ValueError(
                f"Unexpected run setting: {key}."
            )

    # Confirm manifest and run settings agree.
    for key, value in settings.items():

        if manifest.get(key) != value:
            raise ValueError(
                f"Manifest/settings mismatch: {key}"
            )

    if manifest.get("status") != "complete":
        raise ValueError(
            "Embedding generation is not marked complete."
        )

    chunk_size = manifest.get("chunk_size")

    if not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("Invalid checkpoint size.")

    expected_batches = (
        EXPECTED_ROWS + chunk_size - 1
    ) // chunk_size

    if manifest.get("saved_batches") != expected_batches:
        raise ValueError(
            "Unexpected number of saved checkpoints."
        )

    print("\n===== EMBEDDING MANIFEST VALIDATION =====")
    print("Model:", manifest["model"])
    print("Experiment:", manifest["experiment"])
    print("Total articles:", manifest["article_count"])
    print(
        "Embedding dimensions:",
        manifest["embedding_dimensions"]
    )
    print("Saved checkpoints:", expected_batches)
    print("Embedding status:", manifest["status"])

    return manifest


# ============================================================
# 4. Identify Expected Checkpoint Files
# ============================================================

def get_batch_files(input_dir, manifest):
    """
    Identify the expected NPZ and JSONL checkpoint pairs.

    Use the same naming convention as
    generate_full_minilm_embeddings.py.
    """

    chunk_size = manifest["chunk_size"]

    batches = []

    for start in range(0, EXPECTED_ROWS, chunk_size):

        end = min(
            start + chunk_size,
            EXPECTED_ROWS
        )

        stem = f"batch_{start:06d}_{end - 1:06d}"

        vectors_path = input_dir / f"{stem}.npz"

        metadata_path = (
            input_dir / f"{stem}_metadata.jsonl"
        )

        if not vectors_path.exists():
            raise FileNotFoundError(vectors_path)

        if not metadata_path.exists():
            raise FileNotFoundError(metadata_path)

        batches.append(
            (
                vectors_path,
                metadata_path,
                end - start
            )
        )

    # Check for missing or unexpected checkpoint files.
    expected_vector_names = {
        batch[0].name for batch in batches
    }

    expected_metadata_names = {
        batch[1].name for batch in batches
    }

    actual_vector_names = {
        path.name
        for path in input_dir.glob("batch_*.npz")
    }

    actual_metadata_names = {
        path.name
        for path in input_dir.glob(
            "batch_*_metadata.jsonl"
        )
    }

    if actual_vector_names != expected_vector_names:
        raise ValueError(
            "Unexpected embedding checkpoint files."
        )

    if actual_metadata_names != expected_metadata_names:
        raise ValueError(
            "Unexpected metadata checkpoint files."
        )

    print("\n===== CHECKPOINT FILE VALIDATION =====")
    print("Embedding files:", len(batches))
    print("Metadata files:", len(batches))

    return batches


# ============================================================
# 5. Load and Validate One Checkpoint
# ============================================================

def load_batch(
    vectors_path,
    metadata_path,
    expected_count
):
    """
    Load a checkpoint and validate its embeddings,
    article IDs and corresponding product metadata.
    """

    with np.load(
        vectors_path,
        allow_pickle=False
    ) as saved:

        article_ids = saved["article_ids"].tolist()

        vectors = np.asarray(
            saved["embeddings_b"],
            dtype=np.float32
        )

    with metadata_path.open(
        "r",
        encoding="utf-8"
    ) as file:

        products = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    # Verify checkpoint sizes.
    if len(article_ids) != expected_count:
        raise ValueError(
            f"Incorrect article count: {vectors_path.name}"
        )

    if len(products) != expected_count:
        raise ValueError(
            f"Incorrect metadata count: "
            f"{metadata_path.name}"
        )

    # Verify embedding dimensions.
    if vectors.shape != (
        expected_count,
        EMBEDDING_DIM
    ):
        raise ValueError(
            f"Incorrect vector shape: {vectors.shape}"
        )

    # Check for NaN or infinite vector values.
    if not np.isfinite(vectors).all():
        raise ValueError(
            f"Invalid vectors: {vectors_path.name}"
        )

    # Verify that the embeddings are normalized.
    norms = np.linalg.norm(
        vectors,
        axis=1
    )

    if not np.allclose(
        norms,
        1.0,
        atol=0.005
    ):
        raise ValueError(
            f"Non-normalized vectors: {vectors_path.name}"
        )

    metadata_ids = [
        product["article_id"]
        for product in products
    ]

    # Ensure vector order and metadata order match.
    if article_ids != metadata_ids:
        raise ValueError(
            f"Article ID alignment failed: "
            f"{vectors_path.name}"
        )

    if len(set(article_ids)) != len(article_ids):
        raise ValueError(
            f"Duplicate article IDs: {vectors_path.name}"
        )

    # Preserve article IDs as 10-digit strings.
    for article_id in article_ids:

        if (
            not isinstance(article_id, str)
            or len(article_id) != 10
            or not article_id.isdigit()
        ):
            raise ValueError(
                f"Invalid article ID: {article_id}"
            )

    # Validate the required metadata fields.
    for product in products:

        missing_fields = (
            REQUIRED_FIELDS - set(product)
        )

        if missing_fields:
            raise ValueError(
                f"Article {product['article_id']} "
                f"missing columns: {missing_fields}"
            )

        text = product["embedding_text_b"]

        if (
            not isinstance(text, str)
            or not text.strip()
        ):
            raise ValueError(
                f"Missing Experiment B text: "
                f"{product['article_id']}"
            )

        # Product code is essential for family filtering.
        if clean_metadata_value(
            "product_code",
            product["product_code"]
        ) is None:

            raise ValueError(
                f"Missing product code: "
                f"{product['article_id']}"
            )

    return article_ids, vectors, products


# ============================================================
# 6. Validate the Entire Saved Catalog
# ============================================================

def validate_all_batches(batches):
    """
    Validate all checkpoints before writing to ChromaDB.

    Process one checkpoint at a time to limit memory usage.
    """

    print("\n===== FULL-CATALOG VALIDATION =====")

    all_ids = set()
    total_vectors = 0

    # Identify the exact saved embedding dataset.
    digest = hashlib.sha256()

    for batch_number, batch in enumerate(
        batches,
        start=1
    ):

        vectors_path, metadata_path, expected_count = batch

        ids, vectors, products = load_batch(
            vectors_path,
            metadata_path,
            expected_count
        )

        # Check for duplicate IDs across checkpoints.
        duplicate_ids = all_ids.intersection(ids)

        if duplicate_ids:
            raise ValueError(
                "Duplicate article IDs across checkpoints: "
                f"{list(duplicate_ids)[:5]}"
            )

        all_ids.update(ids)

        total_vectors += len(vectors)

        # Fingerprint the embedding and metadata files.
        for path in (vectors_path, metadata_path):

            digest.update(
                path.name.encode("utf-8")
            )

            with path.open("rb") as file:

                for block in iter(
                    lambda: file.read(1024 * 1024),
                    b""
                ):

                    digest.update(block)

        if (
            batch_number % 10 == 0
            or batch_number == len(batches)
        ):

            print(
                f"[{batch_number}/{len(batches)}] "
                f"Validated {total_vectors:,} articles",
                flush=True
            )

    if total_vectors != EXPECTED_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_ROWS:,} vectors; "
            f"found {total_vectors:,}."
        )

    if len(all_ids) != EXPECTED_ROWS:
        raise ValueError(
            "Incorrect unique article count."
        )

    if not set(TEST_ARTICLES.values()).issubset(all_ids):
        raise ValueError(
            "One or more original evaluation articles "
            "are missing."
        )

    print("\nTotal embeddings:", total_vectors)
    print("Unique article IDs:", len(all_ids))
    print("Duplicate article IDs: 0")
    print("Embedding dimensions:", EMBEDDING_DIM)
    print("Vector/metadata alignment: Passed")
    print("Vector normalization: Passed")
    print("Original evaluation articles: Verified")

    return digest.hexdigest()


# ============================================================
# 7. Create or Open the Full-Catalog Collection
# ============================================================

def open_collection(chroma_dir, source_hash):
    """
    Create a persistent ChromaDB collection.

    Preserve the existing Experiment A and B prototype
    collections.
    """

    chroma_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    client = chromadb.PersistentClient(
        path=str(chroma_dir)
    )

    collection_metadata = {
        "model": MODEL_NAME,
        "experiment": "B",
        "catalog": "full",
        "embedding_dimensions": EMBEDDING_DIM,
        "expected_articles": EXPECTED_ROWS,
        "source_sha256": source_hash,
        "metadata_schema_version": "1"
    }

    existing_names = {
        item.name if hasattr(item, "name") else str(item)
        for item in client.list_collections()
    }

    if COLLECTION_NAME in existing_names:

        # Open an existing interrupted build.
        collection = client.get_collection(
            name=COLLECTION_NAME,
            embedding_function=None
        )

    else:

        # Create a new collection using Notebook 08's
        # cosine-distance configuration.
        collection = client.create_collection(
            name=COLLECTION_NAME,

            # Supply existing MiniLM embeddings ourselves.
            embedding_function=None,

            configuration={
                "hnsw": {
                    "space": "cosine"
                }
            },

            metadata=collection_metadata
        )

    # Prevent mixing different embedding datasets.
    stored_metadata = collection.metadata or {}

    for key, value in collection_metadata.items():

        if stored_metadata.get(key) != value:
            raise RuntimeError(
                f"Existing collection setting differs: {key}. "
                "Review the existing collection before continuing."
            )

    # Verify that the existing collection uses cosine distance.
    distance_metric = (
        collection.configuration
        .get("hnsw", {})
        .get("space")
    )

    if distance_metric != "cosine":
        raise RuntimeError(
            f"Expected cosine distance; "
            f"found {distance_metric}."
        )

    print("\n===== CHROMADB INITIALIZATION =====")
    print("Database location:", chroma_dir)
    print("Collection:", collection.name)
    print("Distance metric:", distance_metric)
    print("Existing records:", collection.count())

    return client, collection


# ============================================================
# 8. Insert Saved Embeddings into ChromaDB
# ============================================================


# ============================================================
# 8. Insert Saved Embeddings into ChromaDB
# ============================================================

def populate_collection(collection, batches):
    """
    Insert saved embeddings and product metadata.

    Resume an interrupted build by skipping article IDs
    that already exist in ChromaDB.

    Process one checkpoint at a time to limit memory usage.
    """

    print("\n===== BUILDING FULL-CATALOG CHROMADB =====")

    processed = 0
    inserted = 0
    skipped = 0

    for batch_number, batch in enumerate(batches, start=1):

        vectors_path, metadata_path, expected_count = batch

        # Load and validate the saved checkpoint.
        ids, vectors, products = load_batch(
            vectors_path,
            metadata_path,
            expected_count
        )

        # Check which article IDs are already stored.
        existing = collection.get(
            ids=ids,
            include=[]
        )

        existing_ids = set(existing["ids"])

        # Keep only products not yet stored in ChromaDB.
        new_indices = [
            i for i, article_id in enumerate(ids)
            if article_id not in existing_ids
        ]

        skipped += len(ids) - len(new_indices)

        # Insert missing products only.
        for start in range(0, len(new_indices), INSERT_BATCH_SIZE):

            batch_indices = new_indices[
                start:start + INSERT_BATCH_SIZE
            ]

            new_ids = [ids[i] for i in batch_indices]

            new_vectors = [
                vectors[i].tolist()
                for i in batch_indices
            ]

            new_documents = [
                products[i]["embedding_text_b"]
                for i in batch_indices
            ]

            new_metadata = [
                prepare_metadata(products[i])
                for i in batch_indices
            ]

            collection.upsert(
                ids=new_ids,
                embeddings=new_vectors,
                documents=new_documents,
                metadatas=new_metadata
            )

            inserted += len(new_ids)

        processed += len(ids)

        print(
            f"[{batch_number}/{len(batches)}] "
            f"Processed: {processed:,}/{EXPECTED_ROWS:,} | "
            f"New: {inserted:,} | "
            f"Skipped: {skipped:,} | "
            f"Stored: {collection.count():,}",
            flush=True
        )

    print("\n===== INSERTION SUMMARY =====")
    print("New products inserted:", f"{inserted:,}")
    print("Existing products skipped:", f"{skipped:,}")
    print("Total products stored:", f"{collection.count():,}")



# ============================================================
# 9. Verify the Final ChromaDB Collection
# ============================================================

def verify_collection(collection, batches):
    """
    Verify stored article IDs, embeddings, documents
    and metadata against the original saved files.
    """

    print("\n===== CHROMADB VALIDATION =====")

    actual_count = collection.count()

    if actual_count != EXPECTED_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_ROWS:,} records; "
            f"found {actual_count:,}."
        )

    verified_count = 0

    for batch_number, batch in enumerate(
        batches,
        start=1
    ):

        vectors_path, metadata_path, expected_count = batch

        ids, vectors, products = load_batch(
            vectors_path,
            metadata_path,
            expected_count
        )

        expected_metadata = {
            product["article_id"]:
                prepare_metadata(product)
            for product in products
        }

        expected_documents = {
            product["article_id"]:
                product["embedding_text_b"]
            for product in products
        }

        vector_index = {
            article_id: i
            for i, article_id in enumerate(ids)
        }

        # Read records back from ChromaDB.
        saved = collection.get(
            ids=ids,
            include=[
                "metadatas",
                "documents",
                "embeddings"
            ]
        )

        if set(saved["ids"]) != set(ids):
            raise ValueError(
                f"Missing database records: "
                f"{vectors_path.name}"
            )

        for i, article_id in enumerate(saved["ids"]):

            # Verify stored metadata.
            actual_metadata = saved["metadatas"][i]

            if actual_metadata != expected_metadata[
                article_id
            ]:

                raise ValueError(
                    f"Stored metadata mismatch: {article_id}"
                )

            # Verify stored product descriptions.
            if saved["documents"][i] != expected_documents[
                article_id
            ]:

                raise ValueError(
                    f"Stored document mismatch: {article_id}"
                )

            # Verify that each stored vector matches its
            # original MiniLM embedding.
            actual_vector = saved["embeddings"][i]

            expected_vector = vectors[
                vector_index[article_id]
            ]

            if not np.allclose(
                actual_vector,
                expected_vector,
                rtol=1e-5,
                atol=1e-6
            ):

                raise ValueError(
                    f"Stored vector mismatch: {article_id}"
                )

        verified_count += len(ids)

        if (
            batch_number % 10 == 0
            or batch_number == len(batches)
        ):

            print(
                f"Verified {verified_count:,} "
                "stored articles",
                flush=True
            )

    print("\nCollection count:", actual_count)
    print("All article IDs: Verified")
    print("All saved vectors: Verified")
    print("All product documents: Verified")
    print("All product metadata: Verified")


# ============================================================
# 10. Test Recommendation Retrieval
# ============================================================

def test_similarity_retrieval(collection):
    """
    Perform basic retrieval tests using the three original
    Notebook 08 evaluation products.

    These are database smoke tests, not a complete
    recommendation-quality evaluation.
    """

    print("\n===== RECOMMENDATION RETRIEVAL TEST =====")

    for product_name, article_id in TEST_ARTICLES.items():

        query = collection.get(
            ids=[article_id],
            include=[
                "embeddings",
                "metadatas"
            ]
        )

        if len(query["ids"]) != 1:
            raise ValueError(
                f"Query article not found: {article_id}"
            )

        query_vector = np.asarray(
            query["embeddings"][0],
            dtype=np.float32
        )

        query_metadata = query["metadatas"][0]

        if query_vector.shape != (EMBEDDING_DIM,):
            raise ValueError(
                "Unexpected query-vector dimensions."
            )

        required_query_fields = [
            "product_code",
            "product_type_name",
            "index_group_name",
            "section_name",
            "graphical_appearance_name"
        ]

        missing_fields = [
            field
            for field in required_query_fields
            if field not in query_metadata
        ]

        if missing_fields:
            raise ValueError(
                f"Query metadata missing: {missing_fields}"
            )

        print("\n" + "=" * 70)
        print("QUERY:", product_name)
        print("Article ID:", article_id)
        print(
            "Product type:",
            query_metadata.get("product_type_name")
        )
        print(
            "Customer group:",
            query_metadata.get("index_group_name")
        )
        print("=" * 70)

        # ----------------------------------------------------
        # TEST 1: Existing Variants
        # ----------------------------------------------------

        family = query_metadata["product_code"]

        variants = collection.get(
            where={
                "product_code": family
            },
            include=["metadatas"]
        )

        variant_ids = [
            candidate_id
            for candidate_id in variants["ids"]
            if candidate_id != article_id
        ]

        if article_id not in variants["ids"]:
            raise ValueError(
                "Query article missing from its own family."
            )

        for metadata in variants["metadatas"]:

            if metadata.get("product_code") != family:
                raise ValueError(
                    "Product-family filter failed."
                )

        print("\n--- TEST 1: EXISTING VARIANTS ---")
        print("Other variants found:", len(variant_ids))
        print("Product-family retrieval: Passed")

        # Zero variants is a valid result.

        # ----------------------------------------------------
        # TEST 2: Standard Product Similarity
        # ----------------------------------------------------

        print("\n--- TEST 2: STANDARD SIMILARITY ---")

        # Fetch one additional result to allow the
        # original article to be removed.
        results = collection.query(
            query_embeddings=[
                query_vector.tolist()
            ],

            n_results=6,

            include=[
                "metadatas",
                "distances"
            ]
        )

        rank = 0

        for candidate_id, metadata, distance in zip(
            results["ids"][0],
            results["metadatas"][0],
            results["distances"][0]
        ):

            # Do not recommend the original article.
            if candidate_id == article_id:
                continue

            rank += 1

            # Convert cosine distance to cosine similarity.
            similarity = 1 - float(distance)

            print(
                f"{rank}. "
                f"{candidate_id} | "
                f"{metadata.get('prod_name', 'Unavailable')} | "
                f"Similarity: {similarity:.4f}"
            )

            if rank == 5:
                break

        if rank != 5:
            raise ValueError(
                f"Expected five recommendations for "
                f"{article_id}; found {rank}."
            )

        print("Standard similarity: Passed")

        # ----------------------------------------------------
        # TEST 3: Filtered Similarity
        # ----------------------------------------------------

        print("\n--- TEST 3: FILTERED SIMILARITY ---")

        # Verify the metadata filters needed by the
        # Discover Similar Designs recommendation method.
        where_filter = {
            "$and": [
                {
                    "index_group_name":
                        query_metadata["index_group_name"]
                },
                {
                    "product_type_name":
                        query_metadata["product_type_name"]
                },
                {
                    "product_code": {
                        "$ne":
                            query_metadata["product_code"]
                    }
                }
            ]
        }

        filtered = collection.query(
            query_embeddings=[
                query_vector.tolist()
            ],

            n_results=25,

            where=where_filter,

            include=[
                "metadatas",
                "distances"
            ]
        )

        if not filtered["ids"][0]:
            raise ValueError(
                f"No eligible filtered products "
                f"for {article_id}."
            )

        # Verify that every returned product satisfies
        # the selected metadata filters.
        for metadata in filtered["metadatas"][0]:

            if metadata.get("index_group_name") != (
                query_metadata["index_group_name"]
            ):
                raise ValueError(
                    "Customer-group filter failed."
                )

            if metadata.get("product_type_name") != (
                query_metadata["product_type_name"]
            ):
                raise ValueError(
                    "Product-type filter failed."
                )

            if (
                not metadata.get("product_code")
                or metadata["product_code"]
                == query_metadata["product_code"]
            ):
                raise ValueError(
                    "Product-family exclusion failed."
                )

        # Display five distinct product families.
        seen_families = set()
        filtered_rank = 0

        for candidate_id, metadata, distance in zip(
            filtered["ids"][0],
            filtered["metadatas"][0],
            filtered["distances"][0]
        ):

            candidate_family = metadata["product_code"]

            if candidate_family in seen_families:
                continue

            seen_families.add(candidate_family)

            filtered_rank += 1

            similarity = 1 - float(distance)

            print(
                f"{filtered_rank}. "
                f"{candidate_id} | "
                f"{metadata.get('prod_name', 'Unavailable')} | "
                f"Similarity: {similarity:.4f}"
            )

            if filtered_rank == 5:
                break

        print(
            "Eligible candidates retrieved:",
            len(filtered["ids"][0])
        )

        print(
            "Distinct-family recommendations displayed:",
            filtered_rank
        )

        print("Metadata filtering: Passed")

    print("\nOriginal evaluation articles: Passed")
    print("Existing-variant retrieval: Passed")
    print("Standard similarity: Passed")
    print("Metadata filtering: Passed")


# ============================================================
# 11. Save the ChromaDB Build Manifest
# ============================================================

def save_build_manifest(
    chroma_dir,
    collection,
    source_manifest,
    source_hash
):
    """
    Record the configuration and validation results
    of the completed ChromaDB build.
    """

    build_manifest = {
        "status": "complete",
        "collection_name": collection.name,
        "database_path": str(chroma_dir),
        "model": MODEL_NAME,
        "experiment": "B",
        "article_count": collection.count(),
        "embedding_dimensions": EMBEDDING_DIM,
        "distance_metric": "cosine",
        "normalized_embeddings": True,
        "insertion_batch_size": INSERT_BATCH_SIZE,
        "metadata_fields": METADATA_FIELDS,
        "chromadb_version": chromadb.__version__,
        "numpy_version": np.__version__,
        "embedding_checkpoints":
            source_manifest["saved_batches"],
        "original_source_sha256":
            source_manifest["source_sha256"],
        "source_sha256": source_hash,
        "test_article_ids": TEST_ARTICLES,

        "validation": {
            "article_ids": "passed",
            "embedding_vectors": "passed",
            "documents": "passed",
            "metadata": "passed",
            "existing_variant_retrieval": "passed",
            "similarity_retrieval": "passed",
            "metadata_filtering": "passed"
        },

        "completed_utc": (
            datetime.now(timezone.utc).isoformat()
        )
    }

    manifest_path = (
        chroma_dir
        / f"{COLLECTION_NAME}_manifest.json"
    )

    # Write to a temporary file first.
    temp_path = manifest_path.with_suffix(".json.tmp")

    temp_path.write_text(
        json.dumps(
            build_manifest,
            indent=2
        ),
        encoding="utf-8"
    )

    temp_path.replace(manifest_path)

    print("\nBuild manifest saved to:", manifest_path)


# ============================================================
# 12. Main Pipeline
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Build full-catalog MiniLM "
            "Experiment B ChromaDB."
        )
    )

    parser.add_argument(
        "--input-dir",
        type=Path,
        default=INPUT_DIR
    )

    parser.add_argument(
        "--chroma-dir",
        type=Path,
        default=CHROMA_DIR
    )

    parser.add_argument(
        "--validate-only",
        action="store_true",
        help=(
            "Validate saved embeddings without "
            "creating or modifying ChromaDB."
        )
    )

    args = parser.parse_args()

    input_dir = args.input_dir.resolve()
    chroma_dir = args.chroma_dir.resolve()

    print("\n===== FULL-CATALOG MINILM CHROMADB =====")
    print("Input directory:", input_dir)
    print("Database directory:", chroma_dir)
    print("Target collection:", COLLECTION_NAME)

    # STEP 1: Verify completed embedding generation.
    manifest = validate_manifest(input_dir)

    # STEP 2: Locate all saved checkpoint pairs.
    batches = get_batch_files(
        input_dir,
        manifest
    )

    # STEP 3: Validate all saved embeddings and metadata.
    source_hash = validate_all_batches(batches)

    # Stop here if only input validation is requested.
    if args.validate_only:

        print(
            "\nSUCCESS — Full-catalog embeddings "
            "validated successfully!"
        )

        print("ChromaDB was not modified.")

        return

    # STEP 4: Create or open the full-catalog collection.
    client, collection = open_collection(
        chroma_dir,
        source_hash
    )

    # Remove an old completion marker before modifying
    # the target collection.
    build_manifest_path = (
        chroma_dir
        / f"{COLLECTION_NAME}_manifest.json"
    )

    build_manifest_path.unlink(missing_ok=True)

    # STEP 5: Insert the existing MiniLM embeddings.
    populate_collection(
        collection,
        batches
    )

    # STEP 6: Verify stored vectors, IDs and metadata.
    verify_collection(
        collection,
        batches
    )

    # STEP 7: Test database retrieval.
    test_similarity_retrieval(
        collection
    )

    # STEP 8: Save the successful build manifest.
    save_build_manifest(
        chroma_dir,
        collection,
        manifest,
        source_hash
    )

    # STEP 9: Display the final results.
    print("\n===== FINAL CHROMADB RESULTS =====")
    print("Experiment: B")
    print("Model:", MODEL_NAME)
    print("Collection:", collection.name)
    print("Total products:", collection.count())
    print("Embedding dimensions:", EMBEDDING_DIM)
    print("Distance metric: cosine")
    print("Database location:", chroma_dir)

    print("\nAvailable ChromaDB collections:")

    for item in client.list_collections():

        name = (
            item.name
            if hasattr(item, "name")
            else str(item)
        )

        print(" -", name)

    print(
        "\nSUCCESS — Full-catalog ChromaDB "
        "construction complete!"
    )

    print("Existing prototype collections preserved.")
    print("Streamlit configuration has not been changed.")


# ============================================================
# 13. Execute the Script
# ============================================================

if __name__ == "__main__":
    main()
