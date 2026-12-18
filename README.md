# H&M Fashion Intelligence

**ISOM 671 — Managing Big Data | Group project**

This project combines H&M transaction history, product information, and product images to support fashion merchandising decisions. The pipeline prepares purchasing trends and co-purchase relationships, builds text and visual similarity indexes, and brings the results together in a Streamlit dashboard. It analyzes historical behavior; it does **not** forecast future sales.

## Data source
https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/overview

## Dashboard demo

[Watch the dashboard walkthrough](https://youtu.be/0eFWWxZbS0k).

## What the project does

- **Co-purchase recommendations:** Explore products bought in the same baskets using shared-basket counts, confidence, and lift.
- **Product similarity:** Find related articles using product descriptions and attributes or visual embeddings stored in ChromaDB.
- **Fashion trends:** Explore historical demand by category, color, pattern, sales channel, and month.
- **Hybrid intelligence:** Compare basket suggestions and similar styles alongside demand context in a product opportunity view.

## Project workflow

| Stage | Folder | Purpose |
| --- | --- | --- |
| 1. Load and clean data | [`01-data-preparation/`](01-data-preparation/) | Prepare H&M source data and preserve article IDs for joins across transactions, catalog records, images, and vectors. |
| 2. Trends and co-purchase | [`02-trends-copurchase/`](02-trends-copurchase/) | Build basket relationships and historical demand summaries for analysis and dashboard use. |
| 3. Vector database | [`03-vector-database/`](03-vector-database/) | Generate and index product text, image, and multimodal embeddings for similarity retrieval. |
| 4. Streamlit dashboard | [`04-streamlit-dashboard/`](04-streamlit-dashboard/) | Present the prepared analyses in five interactive pages. |

Each stage has its own code and documentation. Start with the README in the relevant folder for implementation details.

## Architecture

```mermaid
flowchart TD
    A["H&M transactions, catalog, and images in S3"]
    B["PySpark: baskets and demand summaries"]
    C["Text and image embedding pipelines"]
    D["Amazon RDS: catalog and analytical tables"]
    E["ChromaDB on EC2: similarity indexes"]
    F["Streamlit on EC2: interactive dashboard"]
    A --> B --> D --> F
    A --> C --> E --> F
    A -->|Product images| F
```

The dashboard reads **prepared RDS tables and persistent ChromaDB collections** at runtime. It does not rerun Spark jobs or generate embeddings when a user opens a page.

## Dashboard pages

| Page | Focus |
| --- | --- |
| Project Overview | Business context, data coverage, and architecture |
| Co-purchase Recommendations | Products frequently bought together |
| Product Similarity | Text and visual nearest-neighbor search |
| Fashion Trends | Historical demand patterns and top products |
| Hybrid Intelligence | Recommendation signals alongside selected-period demand |

## Technologies and coverage

**Stack:** Python, PySpark, Amazon S3, Amazon RDS, AWS EC2, ChromaDB, and Streamlit. The similarity work uses MiniLM for text and experiments with CLIP, FashionCLIP, and SigLIP2 for visual representations.

The documented deployment has a MiniLM text collection covering **105,542 articles**. Image and multimodal collections cover a smaller **1,071-article image-eligible research subset**. These are different coverage levels, so visual results should not be treated as catalog-wide recommendations.

## Data, setup, and limitations

The source is the [H&M Personalized Fashion Recommendations dataset](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations). Raw data, product images, generated embeddings, persistent databases, and cloud credentials are separate from the source code. Reproducing the deployed dashboard requires preparing the upstream data, loading its RDS tables, building the ChromaDB indexes, and configuring authorized AWS and database access. Consult the stage READMEs for the original build details.

The historical transactions span **September 2018 through September 2020**. Recommendation examples and similarity checks demonstrate the system's behavior, but they do not establish a measured improvement in sales or recommendation relevance. Visual search is limited to indexed products with available images.
