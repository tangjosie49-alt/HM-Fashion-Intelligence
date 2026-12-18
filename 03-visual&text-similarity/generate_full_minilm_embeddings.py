
"""
H&M Recommendation Engine
Full-Catalog MiniLM Experiment B Embedding Generation

Based on Notebooks 06 and 07.

Purpose:
1. Read the eight prepared Parquet files.
2. Validate the complete H&M product catalog.
3. Generate normalized MiniLM Experiment B embeddings.
4. Save embeddings and metadata in resumable batches.
5. Preserve all original product attributes.

This script runs LOCALLY, not on the dashboard EC2.
It does not build or modify ChromaDB.
"""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = (
    PROJECT_ROOT / "data" / "product_embedding_text"
)

OUTPUT_ROOT = (
    PROJECT_ROOT / "outputs" / "minilm_experiment_b"
)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

EXPECTED_ROWS = 105_542
EMBEDDING_DIM = 384
TEST_ROWS = 1_000


# ============================================================
# 2. Verify the Source Dataset
# ============================================================

def source_fingerprint(files):
    """
    Identify the input files so an interrupted run cannot
    accidentally resume using a different dataset.
    """

    digest = hashlib.sha256()

    for path in files:
        digest.update(path.name.encode("utf-8"))

        with path.open("rb") as file:
            for block in iter(
                lambda: file.read(1024 * 1024), b""
            ):
                digest.update(block)

    return digest.hexdigest()


def load_catalog(files):
    """
    Read all Parquet files and verify the product catalog.
    """

    df = pd.concat(
        [
            pd.read_parquet(path, engine="pyarrow")
            for path in files
        ],
        ignore_index=True
    )

    # Verify the columns required for Experiment B.
    required = {"article_id", "embedding_text_b"}

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    # Check the full catalog size.
    if len(df) != EXPECTED_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_ROWS:,} rows; "
            f"found {len(df):,}."
        )

    if len(df.columns) != 27:
        raise ValueError(
            f"Expected 27 columns; found {len(df.columns)}."
        )

    # Preserve leading zeros in article IDs.
    if df["article_id"].isna().any():
        raise ValueError("Some article IDs are missing.")

    df["article_id"] = (
        df["article_id"]
        .astype("string")
        .str.strip()
        .str.zfill(10)
    )

    if not df["article_id"].str.fullmatch(r"\d{10}").all():
        raise ValueError(
            "Some article IDs are not 10-digit identifiers."
        )

    # Verify article IDs are unique.
    if df["article_id"].duplicated().any():
        raise ValueError("Duplicate article IDs found.")

    # Check the text used to generate embeddings.
    text = df["embedding_text_b"].astype("string")

    if text.isna().any() or text.str.strip().eq("").any():
        raise ValueError(
            "Some products have missing or empty "
            "embedding_text_b values."
        )

    # Sort for reproducible article/vector alignment.
    df = (
        df.sort_values("article_id", kind="stable")
        .reset_index(drop=True)
    )

    print("\n===== DATASET VALIDATION =====")
    print("Total rows:", len(df))
    print("Total columns:", len(df.columns))
    print("Unique article IDs:", df["article_id"].nunique())
    print("Missing Experiment B text: 0")
    print("\nFirst Experiment B text:")
    print(df.loc[0, "embedding_text_b"][:300])

    return df


# ============================================================
# 3. Validate Previously Saved Batches
# ============================================================

def verify_batch(npz_path, metadata_path, expected_ids):
    """
    Verify a saved batch before skipping it during resume.
    """

    with np.load(npz_path, allow_pickle=False) as saved:

        ids = saved["article_ids"].tolist()
        vectors = saved["embeddings_b"]

        if ids != expected_ids:
            raise ValueError(
                f"Article IDs mismatch: {npz_path.name}"
            )

        if vectors.shape != (
            len(expected_ids), EMBEDDING_DIM
        ):
            raise ValueError(
                f"Unexpected embedding shape: {npz_path.name}"
            )

        if not np.isfinite(vectors).all():
            raise ValueError(
                f"Invalid embeddings: {npz_path.name}"
            )

    with metadata_path.open("r", encoding="utf-8") as file:
        metadata_ids = [
            json.loads(line)["article_id"]
            for line in file
        ]

    if metadata_ids != expected_ids:
        raise ValueError(
            f"Metadata IDs mismatch: {metadata_path.name}"
        )


# ============================================================
# 4. Main Embedding Pipeline
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Generate full-catalog MiniLM embeddings."
    )

    parser.add_argument(
        "--mode",
        choices=["test", "full"],
        default="test"
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32
    )

    parser.add_argument(
        "--chunk-size",
        type=int,
        default=1000
    )

    args = parser.parse_args()

    if args.batch_size < 1 or args.chunk_size < 1:
        parser.error(
            "Batch size and chunk size must be positive."
        )

    # STEP 1: Find the eight Parquet files.
    files = sorted(INPUT_DIR.glob("part-*.parquet"))

    if len(files) != 8:
        raise FileNotFoundError(
            f"Expected 8 Parquet files in {INPUT_DIR}; "
            f"found {len(files)}."
        )

    # STEP 2: Load and validate the catalog.
    catalog = load_catalog(files)

    # STEP 3: Select the test or full dataset.
    if args.mode == "test":
        catalog = catalog.head(TEST_ROWS).copy()

    total = len(catalog)

    print("\n===== EMBEDDING JOB =====")
    print("Mode:", args.mode)
    print("Products:", total)
    print("Model:", MODEL_NAME)
    print("Experiment: B")
    print("Encoding batch size:", args.batch_size)
    print("Checkpoint size:", args.chunk_size)

    # STEP 4: Create an output directory.
    # Test and full outputs are kept separate.
    output_dir = OUTPUT_ROOT / args.mode
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save run settings to protect against resuming
    # with a different source dataset or configuration.
    settings = {
        "mode": args.mode,
        "model": MODEL_NAME,
        "experiment": "B",
        "text_column": "embedding_text_b",
        "normalized_embeddings": True,
        "embedding_dimensions": EMBEDDING_DIM,
        "article_count": total,
        "batch_size": args.batch_size,
        "chunk_size": args.chunk_size,
        "source_sha256": source_fingerprint(files)
    }

    settings_path = output_dir / "run_settings.json"

    if settings_path.exists():

        existing = json.loads(
            settings_path.read_text(encoding="utf-8")
        )

        if existing != settings:
            raise RuntimeError(
                "Saved run settings differ from the "
                "current dataset or configuration. "
                "Review the existing output before continuing."
            )

    else:
        settings_path.write_text(
            json.dumps(settings, indent=2),
            encoding="utf-8"
        )

    # STEP 5: Generate embeddings in checkpointed chunks.
    model = None

    total_batches = (
        total + args.chunk_size - 1
    ) // args.chunk_size

    for batch_index, start in enumerate(
        range(0, total, args.chunk_size),
        start=1
    ):

        end = min(start + args.chunk_size, total)

        part = catalog.iloc[start:end]
        article_ids = part["article_id"].tolist()

        stem = f"batch_{start:06d}_{end - 1:06d}"

        vectors_path = output_dir / f"{stem}.npz"

        metadata_path = (
            output_dir / f"{stem}_metadata.jsonl"
        )

        # Skip batches that were successfully saved.
        if vectors_path.exists() and metadata_path.exists():

            verify_batch(
                vectors_path,
                metadata_path,
                article_ids
            )

            print(
                f"[{batch_index}/{total_batches}] "
                f"Already complete: {stem}",
                flush=True
            )

            continue

        # Recover an incomplete batch if the script stopped
        # between saving its vector and metadata files.
        if vectors_path.exists() or metadata_path.exists():

            print(f"Recovering incomplete batch: {stem}")

            vectors_path.unlink(missing_ok=True)
            metadata_path.unlink(missing_ok=True)

        # Load the model once, only when needed.
        if model is None:

            from sentence_transformers import (
                SentenceTransformer
            )

            print("\nLoading MiniLM on CPU...", flush=True)

            model = SentenceTransformer(
                MODEL_NAME,
                device="cpu"
            )

            if (
                model.get_sentence_embedding_dimension()
                != EMBEDDING_DIM
            ):
                raise ValueError(
                    "Unexpected MiniLM embedding dimensions."
                )

        # Generate Experiment B embeddings.
        vectors = model.encode(
            part["embedding_text_b"].tolist(),
            batch_size=args.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False
        )

        vectors = np.asarray(
            vectors,
            dtype=np.float32
        )

        # Validate generated vectors.
        if (
            vectors.shape
            != (len(article_ids), EMBEDDING_DIM)
            or not np.isfinite(vectors).all()
        ):
            raise ValueError(
                f"Invalid embeddings generated for {stem}."
            )

        norms = np.linalg.norm(vectors, axis=1)

        if not np.allclose(
            norms, 1.0, atol=0.005
        ):
            raise ValueError(
                f"Embeddings were not normalized: {stem}"
            )

        # Save the article IDs and embeddings.
        # Temporary files reduce incomplete-save risks.
        temp_vectors = vectors_path.with_suffix(
            ".npz.tmp"
        )

        with temp_vectors.open("wb") as file:
            np.savez_compressed(
                file,
                article_ids=np.asarray(
                    article_ids, dtype=str
                ),
                embeddings_b=vectors
            )

        temp_vectors.replace(vectors_path)

        # Save all original columns and prepared text.
        # Metadata remains aligned with vector order.
        temp_metadata = metadata_path.with_suffix(
            ".jsonl.tmp"
        )

        part.to_json(
            temp_metadata,
            orient="records",
            lines=True,
            force_ascii=False
        )

        temp_metadata.replace(metadata_path)

        print(
            f"[{batch_index}/{total_batches}] "
            f"Saved {len(article_ids):,} articles: {stem}",
            flush=True
        )

    # STEP 6: Record successful completion.
    manifest = {
        **settings,
        "status": "complete",
        "saved_batches": total_batches,
        "completed_utc": (
            datetime.now(timezone.utc).isoformat()
        )
    }

    manifest_path = output_dir / "manifest.json"

    manifest_path.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8"
    )

    print("\n===== EMBEDDING RESULTS =====")
    print("Experiment: B")
    print("Total products:", total)
    print("Embedding dimensions:", EMBEDDING_DIM)
    print("Output directory:", output_dir)
    print("Saved batches:", total_batches)
    print("\nSUCCESS — Embedding generation complete!")


if __name__ == "__main__":
    main()
