"""
H&M Recommendation Engine
Build Image + Multimodal ChromaDB — Notebook 10

Uses previously generated embeddings to build six
persistent ChromaDB collections on EC2.

Does not rerun CLIP, FashionCLIP, or SigLIP2.
"""

import csv
from pathlib import Path

import chromadb
import numpy as np


# ============================================================
# 1. Project Paths and Settings
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CATALOG_PATH = (
    PROJECT_ROOT
    / "data"
    / "product_catalog"
    / "10A_image_ready_catalog.csv"
)

IMAGE_DIR = PROJECT_ROOT / "embeddings" / "image"

MULTIMODAL_DIR = (
    PROJECT_ROOT / "embeddings" / "multimodal"
)

CHROMA_PATH = (
    PROJECT_ROOT / "databases" / "image_chromadb"
)

EXPECTED_PRODUCTS = 1071
BATCH_SIZE = 100

TEST_ARTICLE_ID = "0783707004"


# ============================================================
# 2. Define Original Notebook 10 Collections
# ============================================================

IMAGE_MODELS = {
    "hm_image_clip_b16": (
        "10D_CLIP_B16_embeddings.npz",
        512,
        "openai/clip-vit-base-patch16"
    ),
    "hm_image_fashionclip": (
        "10D_FashionCLIP_embeddings.npz",
        512,
        "patrickjohncyh/fashion-clip"
    ),
    "hm_image_siglip2": (
        "10D_SigLIP2_Base_embeddings.npz",
        768,
        "google/siglip2-base-patch16-224"
    )
}

FUSION_MODELS = {
    "hm_multimodal_fashionclip_025": (
        "10H3_FashionCLIP_fusion_image025_v2.npz",
        0.25
    ),
    "hm_multimodal_fashionclip_050": (
        "10H3_FashionCLIP_fusion_image050_v2.npz",
        0.50
    ),
    "hm_multimodal_fashionclip_075": (
        "10H3_FashionCLIP_fusion_image075_v2.npz",
        0.75
    )
}


# ============================================================
# 3. Load Shared Image-Ready Product Catalog
# ============================================================

def clean(value):
    """Convert missing metadata to empty strings."""
    return str(value).strip() if value is not None else ""


def load_catalog():

    with open(
        CATALOG_PATH,
        encoding="utf-8-sig",
        newline=""
    ) as file:

        rows = list(csv.DictReader(file))

    assert len(rows) == EXPECTED_PRODUCTS

    catalog = {}

    for row in rows:

        article_id = (
            clean(row["article_id"]).zfill(10)
        )

        if article_id in catalog:
            raise ValueError(
                f"Duplicate article ID: {article_id}"
            )

        catalog[article_id] = row

    assert len(catalog) == EXPECTED_PRODUCTS
    assert TEST_ARTICLE_ID in catalog

    return catalog


def prepare_metadata(article_id, product):
    """Prepare searchable metadata from the shared catalog."""

    metadata = {
        "article_id": article_id,
        "product_code": article_id[:7]
    }

    fields = [
        "prod_name",
        "product_type_name",
        "colour_group_name",
        "graphical_appearance_name",
        "section_name",
        "product_group_name",
        "garment_group_name",
        "index_group_name"
    ]

    for field in fields:
        if field in product:
            metadata[field] = clean(product[field])

    return metadata


# ============================================================
# 4. Load and Validate Saved Embeddings
# ============================================================

def load_saved_embeddings(path, dimensions, catalog):

    if not path.is_file():
        raise FileNotFoundError(path)

    with np.load(path, allow_pickle=False) as saved:

        article_ids = [
            clean(article_id).zfill(10)
            for article_id in saved["article_ids"].tolist()
        ]

        embeddings = saved[
            "embeddings"
        ].astype(np.float32)

        saved_settings = {}

        for field in [
            "model_checkpoint",
            "image_weight"
        ]:
            if field in saved.files:
                saved_settings[field] = (
                    saved[field].item()
                )

    # Check coverage, alignment, and data quality.
    assert len(article_ids) == EXPECTED_PRODUCTS
    assert len(set(article_ids)) == EXPECTED_PRODUCTS
    assert set(article_ids) == set(catalog)

    assert embeddings.shape == (
        EXPECTED_PRODUCTS,
        dimensions
    )

    assert np.isfinite(embeddings).all()

    return article_ids, embeddings, saved_settings


# ============================================================
# 5. Create or Update a ChromaDB Collection
# ============================================================

def build_collection(
    client,
    name,
    embedding_path,
    dimensions,
    catalog,
    expected_checkpoint=None,
    expected_image_weight=None
):

    print(f"\n===== {name} =====")

    article_ids, embeddings, settings = (
        load_saved_embeddings(
            embedding_path,
            dimensions,
            catalog
        )
    )

    # Verify original model settings.
    if expected_checkpoint is not None:

        if (
            settings.get("model_checkpoint")
            != expected_checkpoint
        ):
            raise ValueError(
                f"Unexpected model checkpoint: "
                f"{embedding_path.name}"
            )

    if expected_image_weight is not None:

        saved_weight = settings.get(
            "image_weight", -1
        )

        if not np.isclose(
            float(saved_weight),
            expected_image_weight
        ):
            raise ValueError(
                f"Unexpected fusion weight: "
                f"{embedding_path.name}"
            )

    # Build persistent cosine-distance collection.
    collection = client.get_or_create_collection(
        name=name,
        embedding_function=None,
        configuration={
            "hnsw": {"space": "cosine"}
        }
    )

    distance_metric = (
        collection.configuration
        .get("hnsw", {})
        .get("space", "l2")
    )

    if distance_metric != "cosine":
        raise ValueError(
            f"Collection {name} is not configured "
            "for cosine similarity."
        )

    # Make sure an existing collection contains
    # only expected products before updating it.
    existing_ids = set(
        collection.get(include=[])["ids"]
    )

    if not existing_ids.issubset(set(article_ids)):
        raise ValueError(
            f"{name} contains unexpected article IDs."
        )

    # Store vectors and metadata in batches.
    for start in range(
        0, EXPECTED_PRODUCTS, BATCH_SIZE
    ):

        end = min(
            start + BATCH_SIZE,
            EXPECTED_PRODUCTS
        )

        batch_ids = article_ids[start:end]

        collection.upsert(
            ids=batch_ids,
            embeddings=embeddings[
                start:end
            ].tolist(),
            metadatas=[
                prepare_metadata(article_id, catalog[article_id])
                for article_id in batch_ids
            ]
        )

    assert collection.count() == EXPECTED_PRODUCTS

    print("Products stored:", collection.count())
    print("Embedding dimensions:", dimensions)
    print("Distance metric: cosine")

    # ========================================================
    # 6. Test Live Similarity Search
    # ========================================================

    query_index = article_ids.index(
        TEST_ARTICLE_ID
    )

    query_vector = embeddings[
        query_index
    ].tolist()

    results = collection.query(
        query_embeddings=[query_vector],
        n_results=6,
        include=["distances"]
    )

    top5 = [
        article_id
        for article_id in results["ids"][0]
        if article_id != TEST_ARTICLE_ID
    ][:5]

    assert len(top5) == 5

    print("Test query:", TEST_ARTICLE_ID)
    print("Live Top-5:", top5)
    print("Collection validation: PASSED")


# ============================================================
# 7. Build All Six Collections
# ============================================================

def main():

    print(
        "\n===== IMAGE + MULTIMODAL CHROMADB BUILD ====="
    )

    print("ChromaDB version:", chromadb.__version__)

    catalog = load_catalog()

    print("Image-ready catalog:", len(catalog))

    CHROMA_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    client = chromadb.PersistentClient(
        path=str(CHROMA_PATH)
    )

    # Build the three image-model collections.
    for name, (
        filename,
        dimensions,
        checkpoint
    ) in IMAGE_MODELS.items():

        build_collection(
            client=client,
            name=name,
            embedding_path=IMAGE_DIR / filename,
            dimensions=dimensions,
            catalog=catalog,
            expected_checkpoint=checkpoint
        )

    # Build the three FashionCLIP fusion collections.
    for name, (
        filename,
        image_weight
    ) in FUSION_MODELS.items():

        build_collection(
            client=client,
            name=name,
            embedding_path=MULTIMODAL_DIR / filename,
            dimensions=512,
            catalog=catalog,
            expected_image_weight=image_weight
        )

    print("\n===== FINAL SUMMARY =====")
    print("Database:", CHROMA_PATH)
    print("Expected collections:", 6)
    print("Products per collection:", EXPECTED_PRODUCTS)
    print(
        "\nSUCCESS — All image and multimodal "
        "collections were built and tested."
    )


if __name__ == "__main__":
    main()
