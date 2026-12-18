
# ============================================================
# H&M Recommendation Engine
# Build MiniLM Text ChromaDB — Notebook 08
#
# Purpose:
#   Create persistent ChromaDB collections on EC2 using
#   the existing MiniLM embeddings from Notebook 07.
#
# Collections:
#   hm_similarity_a_v1 — Experiment A (baseline)
#   hm_similarity_b_v1 — Experiment B (selected)
#
# Important:
#   - Does NOT regenerate embeddings.
#   - Does NOT modify Streamlit dashboard.
#   - Stores both collections in the shared EC2 project.
#   - Can be rerun safely for the same 1,076 products.
# ============================================================

import csv
import json
from pathlib import Path

import chromadb
import numpy as np


# ------------------------------------------------------------
# 1. Project Directories
# ------------------------------------------------------------

PROJECT_ROOT = Path.home() / "hm_recommendation_engine"

EMBEDDINGS_DIR = (
    PROJECT_ROOT / "embeddings" / "minilm"
)

CATALOG_PATH = (
    PROJECT_ROOT
    / "data"
    / "product_catalog"
    / "hm_product_catalog_1076_full.csv"
)

CHROMA_PATH = (
    PROJECT_ROOT / "databases" / "text_chromadb"
)

BATCH_SIZE = 200


# ------------------------------------------------------------
# 2. Collection Settings
# ------------------------------------------------------------

# These are the original prototype collection names.
# The Streamlit backend selects the active collection
# through streamlitbackend/config.py.

COLLECTION_A = "hm_similarity_a_v1"
COLLECTION_B = "hm_similarity_b_v1"

EXPECTED_PRODUCTS = 1076
EXPECTED_DIMENSIONS = 384

TEST_ARTICLE_IDS = [
    "0108775015",  # Black strap top
    "0577396001",  # White embroidered dress
    "0783707004"   # Dark blue patterned socks
]


# ------------------------------------------------------------
# 3. Metadata Cleaning Rules from Notebook 08
# ------------------------------------------------------------

METADATA_FIELDS = [
    "product_code",
    "prod_name",
    "product_type_name",
    "colour_group_name",
    "section_name",
    "garment_group_name"
]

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
    """Remove missing or uninformative metadata values."""

    if value is None:
        return None

    cleaned = str(value).strip()

    if cleaned.lower() in INVALID_VALUES:
        return None

    if (
        field == "garment_group_name"
        and cleaned.lower() == "special offers"
    ):
        return None

    return cleaned


# ------------------------------------------------------------
# 4. Load Saved MiniLM Embeddings
# ------------------------------------------------------------

print("\n===== LOADING SAVED MINILM EMBEDDINGS =====")

embeddings_path = (
    EMBEDDINGS_DIR / "prototype_embeddings_ab.npz"
)

metadata_path = (
    EMBEDDINGS_DIR / "prototype_metadata.jsonl"
)

manifest_path = (
    EMBEDDINGS_DIR / "prototype_manifest.json"
)

# Confirm all required inputs exist.
for path in [
    embeddings_path,
    metadata_path,
    manifest_path,
    CATALOG_PATH
]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Required file not found: {path}"
        )

# Open saved vectors from Notebook 07.
with np.load(
    embeddings_path,
    allow_pickle=False
) as saved:

    article_ids = [
        str(article_id).zfill(10)
        for article_id in saved["article_ids"].tolist()
    ]

    embeddings_a = saved[
        "embeddings_a"
    ].astype(np.float32)

    embeddings_b = saved[
        "embeddings_b"
    ].astype(np.float32)


# Load saved product metadata.
with open(
    metadata_path,
    encoding="utf-8"
) as file:

    metadata = [
        json.loads(line)
        for line in file
        if line.strip()
    ]


# Load model documentation.
with open(
    manifest_path,
    encoding="utf-8"
) as file:

    manifest = json.load(file)


# Verify alignment.
assert len(article_ids) == EXPECTED_PRODUCTS
assert len(set(article_ids)) == EXPECTED_PRODUCTS

assert embeddings_a.shape == (
    EXPECTED_PRODUCTS,
    EXPECTED_DIMENSIONS
)

assert embeddings_b.shape == (
    EXPECTED_PRODUCTS,
    EXPECTED_DIMENSIONS
)

assert len(metadata) == EXPECTED_PRODUCTS

assert all(
    str(row["article_id"]).zfill(10) == article_id
    for row, article_id in zip(metadata, article_ids)
)

assert np.isfinite(embeddings_a).all()
assert np.isfinite(embeddings_b).all()

assert manifest.get("product_count") == EXPECTED_PRODUCTS

print("Embedding model:", manifest.get("model"))
print("Total products:", len(article_ids))
print("Experiment A shape:", embeddings_a.shape)
print("Experiment B shape:", embeddings_b.shape)
print("Validation: PASSED")


# ------------------------------------------------------------
# 5. Load Shared Product Catalog
#
# Needed for index_group_name, used by the
# Discover Similar Designs business case.
# ------------------------------------------------------------

print("\n===== LOADING PRODUCT CATALOG =====")

with open(
    CATALOG_PATH,
    encoding="utf-8-sig",
    newline=""
) as file:

    reader = csv.DictReader(file)

    required_columns = {
        "article_id",
        "index_group_name"
    }

    assert required_columns.issubset(
        set(reader.fieldnames or [])
    )

    catalog_by_id = {}

    for row in reader:

        article_id = (
            str(row["article_id"])
            .strip()
            .zfill(10)
        )

        if article_id in catalog_by_id:
            raise ValueError(
                f"Duplicate article ID: {article_id}"
            )

        catalog_by_id[article_id] = row


assert set(article_ids).issubset(
    set(catalog_by_id)
)

print("Catalog products:", len(catalog_by_id))
print("Product catalog validation: PASSED")


# ------------------------------------------------------------
# 6. Prepare Clean ChromaDB Metadata
# ------------------------------------------------------------

chroma_metadata = []

for article_id, product in zip(
    article_ids,
    metadata
):

    item = {}

    for field in METADATA_FIELDS:

        cleaned = clean_metadata_value(
            field,
            product.get(field)
        )

        if cleaned is not None:
            item[field] = cleaned

    # Add customer group from shared catalog.
    index_group = clean_metadata_value(
        "index_group_name",
        catalog_by_id[article_id].get(
            "index_group_name"
        )
    )

    if index_group is None:
        raise ValueError(
            f"Missing customer group: {article_id}"
        )

    # Store the broad customer group for Discover Similar Designs.
    item["index_group_name"] = index_group

    # Store graphical appearance for variant comparisons.
    pattern = clean_metadata_value(
        "graphical_appearance_name",
        catalog_by_id[article_id].get("graphical_appearance_name")
    )

    if pattern is not None:
        item["graphical_appearance_name"] = pattern

    # Store the H&M article identifier.
    item["article_id"] = article_id

    chroma_metadata.append(item)


# Keep original prepared text from Notebook 07.
texts_a = [
    str(product["embedding_text_a"])
    for product in metadata
]

texts_b = [
    str(product["embedding_text_b"])
    for product in metadata
]


# ------------------------------------------------------------
# 7. Initialize ChromaDB on EC2
# ------------------------------------------------------------

print("\n===== INITIALIZING CHROMADB =====")

CHROMA_PATH.mkdir(
    parents=True,
    exist_ok=True
)

client = chromadb.PersistentClient(
    path=str(CHROMA_PATH)
)

print("Database location:", CHROMA_PATH)


# ------------------------------------------------------------
# 8. Build or Update Each Collection
# ------------------------------------------------------------

def build_collection(name, embeddings, texts):
    """Store existing MiniLM vectors in ChromaDB."""

    print(f"\nBuilding collection: {name}")

    collection = client.get_or_create_collection(
        name=name,
        embedding_function=None,
        configuration={
            "hnsw": {"space": "cosine"}
        }
    )

    # Do not overwrite an unexpected existing collection.
    existing_count = collection.count()

    if existing_count > 0:
        existing_ids = set(
            collection.get(include=[])["ids"]
        )

        if existing_ids != set(article_ids):
            raise ValueError(
                f"{name} already contains unexpected "
                "article IDs. No changes were made."
            )

    # Insert existing vectors in batches.
    for start in range(
        0,
        EXPECTED_PRODUCTS,
        BATCH_SIZE
    ):

        stop = min(
            start + BATCH_SIZE,
            EXPECTED_PRODUCTS
        )

        collection.upsert(
            ids=article_ids[start:stop],
            embeddings=embeddings[
                start:stop
            ].tolist(),
            documents=texts[start:stop],
            metadatas=chroma_metadata[
                start:stop
            ]
        )

    # Verify final collection size.
    count = collection.count()

    assert count == EXPECTED_PRODUCTS

    # Verify required test products and metadata.
    for article_id in TEST_ARTICLE_IDS:

        result = collection.get(
            ids=[article_id],
            include=["metadatas"]
        )

        assert result["ids"] == [article_id]
        assert result["metadatas"][0].get(
            "index_group_name"
        )

    print("Stored articles:", count)
    print("Collection validation: PASSED")

    return collection


collection_a = build_collection(
    COLLECTION_A,
    embeddings_a,
    texts_a
)

collection_b = build_collection(
    COLLECTION_B,
    embeddings_b,
    texts_b
)


# ------------------------------------------------------------
# 9. Test Live Similarity Search
# ------------------------------------------------------------

print("\n===== TESTING LIVE SIMILARITY SEARCH =====")

query_id = "0108775015"

query_index = article_ids.index(query_id)

query_embedding = embeddings_b[
    query_index
].tolist()

# Retrieve stored nearest neighbors from ChromaDB.
results = collection_b.query(
    query_embeddings=[query_embedding],
    n_results=6,
    include=[
        "metadatas",
        "distances"
    ]
)

# Exclude original query article.
recommended_ids = [
    article_id
    for article_id in results["ids"][0]
    if article_id != query_id
][:5]

print("Query article:", query_id)
print("Top-5 similar article IDs:")

for rank, article_id in enumerate(
    recommended_ids,
    start=1
):
    print(f"{rank}. {article_id}")

assert len(recommended_ids) == 5


# ------------------------------------------------------------
# 10. Final Summary
# ------------------------------------------------------------

print("\n===== FINAL DATABASE SUMMARY =====")

print(
    COLLECTION_A,
    ":",
    collection_a.count(),
    "products"
)

print(
    COLLECTION_B,
    ":",
    collection_b.count(),
    "products"
)

print("ChromaDB location:", CHROMA_PATH)

print(
    "\nSUCCESS: Both MiniLM collections are "
    "ready for live recommendation searches."
)
