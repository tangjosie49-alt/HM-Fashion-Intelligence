# H&M Recommendation Engine

**ISOM 671 — Managing Big Data | Group Project**  
**Platform:** AWS EC2 · ChromaDB · Python · Amazon RDS (co-purchase data)  
**Implementation snapshot:** December 4, 2026

## 1. Overview

This project implements a fashion-product recommendation system using the **H&M Personalized Fashion Recommendations** dataset. It brings together product content, visual appearance, and purchasing behavior to support multiple ways to discover relevant merchandise.

The recommendation work comprises four complementary components:

| Component | Method | Output |
|---|---|---|
| Text similarity | MiniLM embeddings of product descriptions and merchandising attributes | Existing variants, semantically similar products, and similar designs |
| Image similarity | CLIP, FashionCLIP, and SigLIP2 image embeddings | Visually similar products |
| Multimodal similarity | FashionCLIP fusion of text and image representations | Products similar across visual and textual features |
| Team hybrid recommendations | Co-purchase, similarity, and trend signals | A combined product-level recommendation matrix |

**Key result:** MiniLM Experiment B was expanded from a 1,076-product research prototype to the **full 105,542-article catalog**. The full ChromaDB collection was built on EC2, its stored count was independently checked, and its construction manifest records successful data-integrity and retrieval tests. Image and multimodal experiments retain a **1,071-article image-eligible subset**.

The system separates **offline preparation** (creating and indexing embeddings) from **online retrieval** (loading stored vectors, filtering candidates, and ranking recommendations). Unchanged products do not require re-embedding for each query.

## 2. System design

```text
H&M product data
    |
    +-- Descriptions + product attributes
    |       -> MiniLM Experiment B -> saved embeddings
    |       -> ChromaDB text collections -> text recommendation functions
    |
    +-- Product images + text
    |       -> CLIP / FashionCLIP / SigLIP2
    |       -> ChromaDB image + multimodal collections
    |       -> image / multimodal recommendation functions
    |
    +-- Co-purchase evidence + similarity + trends
            -> team hybrid ranking / aggregation
            -> product-level recommendation matrix
```

**Storage and responsibilities**

- **ChromaDB:** Persistent vector storage, cosine-similarity search, and product metadata filtering.
- **AWS EC2:** Hosts the recommendation project, stored indexes, and reusable Python functions.
- **Amazon RDS:** Team data source for co-purchase relationships; the hybrid model is described separately below.
- **Amazon S3:** Shared source-data and artifact storage as used by the group. Embedding generation and ChromaDB indexing are separate from request-time lookup.

The recommendation code under `hm_recommendation_engine` is independent of the presentation/dashboard code. This repository documents the recommendation and data-processing components, not the dashboard implementation.

## 3. Project layout

The verified EC2 project root is:

```text
/home/ec2-user/hm_recommendation_engine/
├── .venv/                         # Runtime Python environment (not archived)
├── data/
│   └── product_catalog/          # Product metadata and prototype catalogs
├── embeddings/
│   ├── minilm/
│   │   ├── full/                 # 106 full-catalog .npz + .jsonl checkpoint pairs
│   │   └── prototype_*           # Prototype vectors, metadata, and manifest
│   ├── image/                    # CLIP / FashionCLIP / SigLIP2 artifacts
│   └── multimodal/               # FashionCLIP text and fusion artifacts
├── databases/
│   ├── text_chromadb/            # A/B prototype and full-catalog text collections
│   └── image_chromadb/           # Image and multimodal collections
├── scripts/
│   ├── build_text_chromadb.py
│   ├── build_full_text_chromadb.py
│   └── build_image_chromadb.py
├── streamlitbackend/
│   ├── config.py
│   ├── text_recommendations.py
│   └── image_recommendations.py
├── developmentwork/             # Research notebooks and evaluations
└── README.md
```

The full-catalog embedding-generation script was also run from the local Windows project during preparation; retain that source alongside the archive of EC2 code. Folder contents can vary by distribution, so refer to the supplied files when restoring the project.

### Source notebooks

| Notebook | Work documented |
|---|---|
| 06 | Prepare product descriptions and embedding text |
| 07 | Generate MiniLM Experiment A and B vectors |
| 08 | Construct and evaluate text similarity and business-case retrieval |
| 10C | Image-embedding model pilot studies |
| 10 | Image similarity, FashionCLIP multimodal fusion, and evaluation |
| 11 | Person 3's co-purchase transfer and hybrid-ranking experiments |

## 4. Datasets, embeddings, and collections

### 4.1 MiniLM text embeddings

| Property | Value |
|---|---|
| Model | `sentence-transformers/all-MiniLM-L6-v2` |
| Embedding size | 384 dimensions |
| Metric | Cosine distance / similarity |
| Selected text representation | Experiment B (`embedding_text_b`) |
| Full-catalog products | **105,542** |
| Full-catalog checkpoint files | **106 `.npz` files + 106 `.jsonl` files** |
| Normalized vectors | Yes |

Experiment A was retained as a baseline. Experiment B was selected after prototype comparisons showed a modest overall advantage in metadata matching, although it was not superior on every attribute. The A/B comparison informed model selection; the selected Experiment B representation was used for full-catalog scaling.

| ChromaDB collection | Purpose | Article coverage |
|---|---|---:|
| `hm_similarity_a_v1` | Experiment A baseline | 1,076 |
| `hm_similarity_b_v1` | Experiment B prototype | 1,076 |
| **`hm_similarity_b_full_v1`** | **Default Experiment B full catalog** | **105,542** |

The full-catalog collection resides in `databases/text_chromadb/`. Its build manifest is `hm_similarity_b_full_v1_manifest.json`.

### 4.2 Image similarity

| Model | Collection | Vector dimensions | Articles |
|---|---|---:|---:|
| CLIP ViT-B/16 | `hm_image_clip_b16` | 512 | 1,071 |
| **FashionCLIP** | **`hm_image_fashionclip`** | **512** | **1,071** |
| SigLIP2 Base | `hm_image_siglip2` | 768 | 1,071 |

FashionCLIP is the configured image-model default. Each collection supports similarity search over the image-eligible subset.

### 4.3 Multimodal similarity

The multimodal experiments combine FashionCLIP text and image vectors at three fusion weights:

| Image weight | Text weight | Collection |
|---:|---:|---|
| 25% | 75% | `hm_multimodal_fashionclip_025` |
| **50%** | **50%** | **`hm_multimodal_fashionclip_050` (default)** |
| 75% | 25% | `hm_multimodal_fashionclip_075` |

Each fusion collection contains 1,071 articles represented by 512-dimensional embeddings. The image and multimodal indexes are stored in `databases/image_chromadb/` and are **not** expanded to the 105,542-article text catalog.

## 5. Product recommendation methods

### 5.1 Explore Existing Variants

Find other articles with the same seven-digit `product_code`, excluding the query article. This is a product-family lookup, **not a cosine-similarity search**. Color and graphical appearance can distinguish available variants.

### 5.2 Standard Text Similarity

Use MiniLM nearest-neighbor retrieval from ChromaDB, exclude the query article, and rank by cosine similarity. Products from the same family may appear. The default is Top-5 with no minimum similarity cutoff.

`Cosine similarity = 1 - ChromaDB cosine distance`

### 5.3 Discover Similar Designs

Identify alternatives beyond the query product's own family. The default retrieval rules are:

1. Match `index_group_name` (broad customer group).
2. Match `product_type_name`.
3. Exclude the query's `product_code` family.
4. Return at most one article per alternative product family.
5. Rank eligible candidates by cosine similarity; return Top-5.

### 5.4 Image and Multimodal Search

For an image-eligible query product, the backend retrieves its stored vector from the selected image or fusion collection, searches for nearest neighbors, excludes the query article, and returns the ranked candidates and available metadata. Precomputed demonstration CSVs are retained for evaluation but are not the source of live ChromaDB similarity results.

## 6. Team hybrid recommendation model

The group also developed a **hybrid product matrix** combining **co-purchase information, product similarity, and trend signals**. This complements the content-based and visual retrieval methods by incorporating behavioral and popularity evidence. The final team matrix is a separate group deliverable; its precise column definitions and combination weights should be taken from the final team artifact rather than inferred from Person 3's vector database configuration.

**Person 3's Notebook 11 contribution** explored transferring co-purchase evidence through similar source products. Its experimental score was:

```text
Hybrid score = Direct co-purchase confidence
             + 0.5 * SUM(similar-source cosine similarity
                         * transferred co-purchase confidence)
```

The `0.5` transfer coefficient was an experimental setting, not a calibrated probability. This Notebook 11 formulation documents the Person 3 experiment; it should not be interpreted as the final team's trend-aware matrix formula without comparison to the team implementation.

Notebook 11's three example queries returned:

| Query product | Direct co-purchase recommendations | Experimental hybrid Top-5 |
|---|---:|---:|
| Black strap top | 5 | 5 |
| White embroidered dress | 0 | 5 |
| Patterned socks | 4 | 5 |

These examples demonstrate increased *candidate coverage* in the evaluated cases; they do not establish improvements in customer conversion, offline ranking precision, or business outcomes.

## 7. Central configuration

Model selection and default settings are consolidated in `streamlitbackend/config.py`:

| Setting | Value |
|---|---|
| Text ChromaDB path | `databases/text_chromadb/` |
| **Default text collection** | **`hm_similarity_b_full_v1`** |
| Prototype B collection | `hm_similarity_b_v1` |
| Baseline A collection | `hm_similarity_a_v1` |
| Text collection for prototype-aligned workflows | `hm_similarity_b_v1` (`IMAGE_TEXT_COLLECTION`) |
| Image ChromaDB path | `databases/image_chromadb/` |
| Default image collection | `hm_image_fashionclip` |
| Default multimodal collection | `hm_multimodal_fashionclip_050` |
| Default Top-k | 5 |
| Default minimum cosine similarity | `None` |
| Notebook 11 transfer coefficient | 0.5 |

`HM_TEXT_COLLECTION` can override the default text collection; `HM_IMAGE_TEXT_COLLECTION` is a separately defined configuration for workflows requiring prototype-aligned MiniLM text. **Image-only** and the documented FashionCLIP fusion retrieval methods query their own image ChromaDB collections; they do not automatically switch to MiniLM's prototype collection just because `IMAGE_TEXT_COLLECTION` is defined.

Article IDs and product codes must remain **strings** so leading zeros are preserved.

## 8. Running the vector-retrieval components

Run the following commands on the EC2 instance from the project root. Use the **virtual environment's Python executable** directly; the system `python3` on this instance does not resolve to the project's installed ChromaDB environment.

```bash
cd ~/hm_recommendation_engine
.venv/bin/python -c "import chromadb, numpy; print(chromadb.__version__, numpy.__version__)"
```

### 8.1 Text business cases

```python
from streamlitbackend.text_recommendations import (
    explore_existing_variants,
    find_similar_products,
    discover_similar_designs,
)

article_id = "0108775015"
variants = explore_existing_variants(article_id)
similar = find_similar_products(article_id, top_k=5)
designs = discover_similar_designs(article_id, top_k=5)
```

A module-level verification entry point is also provided:

```bash
.venv/bin/python -m streamlitbackend.text_recommendations
```

### 8.2 Image and multimodal methods

```python
from streamlitbackend.image_recommendations import (
    get_image_recommendations,
    get_multimodal_recommendations,
)

article_id = "0783707004"
image_results = get_image_recommendations(article_id, top_k=5)
clip_results = get_image_recommendations(article_id, top_k=5, model="CLIP")
siglip_results = get_image_recommendations(article_id, top_k=5, model="SigLIP2")

multimodal_results = get_multimodal_recommendations(article_id, top_k=5)
fusion_25 = get_multimodal_recommendations(
    article_id, top_k=5, fusion="image_25_text_75"
)
fusion_75 = get_multimodal_recommendations(
    article_id, top_k=5, fusion="image_75_text_25"
)
```

The image/multimodal module includes a test entry point:

```bash
.venv/bin/python -m streamlitbackend.image_recommendations
```

### 8.3 Database construction and recovery

These scripts construct indexes from stored inputs; **they are not required for routine recommendation queries**:

```bash
# Build or inspect the A/B prototype text database
.venv/bin/python scripts/build_text_chromadb.py

# Validate full-catalog Experiment B inputs without modifying ChromaDB
.venv/bin/python scripts/build_full_text_chromadb.py --validate-only

# Build or resume the full-catalog collection when intentionally required
.venv/bin/python scripts/build_full_text_chromadb.py

# Build image and multimodal collections when intentionally required
.venv/bin/python scripts/build_image_chromadb.py
```

Avoid rebuilding verified collections without a backup. Use a detached session such as `tmux` for long operations; it survives a terminal/SSH disconnect, but not EC2 instance termination. Keep source `.npz` files and checkpoint metadata for reproducibility.

## 9. Validation results

### 9.1 Full-catalog MiniLM Experiment B — independently verified on EC2

| Test | Observed result |
|---|---|
| Input status | `complete` |
| Embedding checkpoints | 106/106 |
| Metadata checkpoint files | 106/106 |
| Total embeddings | **105,542** |
| Unique article IDs | **105,542** |
| Duplicate article IDs | **0** |
| Dimensions | 384 |
| Vector and metadata alignment | Passed |
| Normalization | Passed |
| Original evaluation articles | Verified |
| ChromaDB collection | `hm_similarity_b_full_v1` |
| Independently queried stored records | **105,542** |
| Missing records | **0** |
| Build manifest | `status: complete` |
| Stored IDs, vectors, documents, metadata | Passed |
| Variant retrieval, similarity, filters | Passed |

**Completion evidence:** `databases/text_chromadb/hm_similarity_b_full_v1_manifest.json` records a completion timestamp of **2026-12-04 13:41:12 UTC** and ChromaDB **1.5.9**, NumPy **1.26.4**. The live collection count was separately queried and returned 105,542.

The full-catalog test set included:

| Article ID | Example query |
|---|---|
| `0108775015` | Black strap top |
| `0577396001` | White embroidered dress |
| `0783707004` | Patterned socks |

### 9.2 Prototype text business-case checks

| Query | Existing other variants | Standard similarity | Similar designs |
|---|---:|---:|---:|
| Black strap top | 2 | 5 | 5 |
| White embroidered dress | 0 | 5 | 5 |
| Patterned socks | 74 | 5 | 5 |

These counts are from the documented prototype validation; they should not be presented as fixed counts for the expanded full catalog.

### 9.3 Image and multimodal checks

The six image/multimodal collections were tested against three selected article IDs (**18 model–article checks**). In the documented validation, each returned five recommendations. The image-only and multimodal collections retain the 1,071-product subset.

## 10. Evaluation notes and limitations

- **Coverage differs by model:** MiniLM Experiment B covers 105,542 articles; image and multimodal models cover only 1,071 image-eligible articles. Model comparison must account for this difference.
- **Query eligibility:** An article absent from an image collection cannot be used for stored-vector image similarity without first preparing its image embedding.
- **Prototype sample:** The early A/B and image studies used selected product queries and a limited subset, so results are descriptive rather than definitive population-wide estimates.
- **Relevance metrics:** Matching product attributes is not the same as human-judged recommendation relevance or Precision@k.
- **Thresholds:** A strict similarity cutoff can decrease the number of returned recommendations; the default has no threshold.
- **Business interpretation:** More candidates do not necessarily imply better purchase outcomes; the team hybrid's trend and co-purchase features represent complementary signals.
- **Data refresh:** New/changed product text, images, or embedding models require regenerating affected vectors. New co-purchase/trend data may require refreshing the hybrid matrix without recreating unrelated embeddings.

## 11. Reproducibility and data handling

For an archive or team submission, preserve:

1. Source Python scripts and notebooks, including the **local** full-catalog embedding-generation script.
2. Prototype and full-catalog `.npz` embeddings, `.jsonl` metadata, run settings, and completion manifests.
3. Both ChromaDB folders or a **consistent, quiesced snapshot**, with collection names and validation manifests.
4. Product catalog inputs, evaluation exports, figures, and the team hybrid product matrix with its own documentation.
5. Dependency versions and instructions for recreating the Python environment.

Do **not** include `.venv/`, AWS access keys, SSH private keys, credentials, or plaintext RDS passwords in a shared archive. Keep secrets in approved environment or secret-management facilities. Product and transactional data must be shared only through authorized project channels.

### Dataset and project references

- H&M Personalized Fashion Recommendations (Kaggle competition): <https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations>
- Course: **ISOM 671 — Managing Big Data**
- Technical methodology: original project Notebooks **06, 07, 08, 10C, 10, and 11** and the saved experimental evaluation exports.

---

**Submission summary:** The recommendation engine delivers a verified 105,542-product MiniLM text index, reusable text/image/multimodal retrieval functions, experimental evaluations, and a team-developed hybrid product matrix combining similarity, co-purchase, and trend information. The accompanying notebooks, metadata, manifests, and source code support transparent review and reproducibility.
