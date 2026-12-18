# H&M Fashion Intelligence Dashboard

A Streamlit dashboard for exploring historical H&M purchases, product similarity, and demand trends. It supports merchandising and product assortment decisions by showing which items were purchased together, which products have similar catalog attributes or images, and how demand changed over time. The dashboard describes historical evidence; it does not forecast future sales.

## Architecture and build flow

```mermaid
flowchart TB
    S3["Amazon S3: raw H&M data and product images"]
    ETL["PySpark and data preparation: baskets and monthly aggregates"]
    EMB["Text and image embedding pipelines"]
    RDS["Amazon RDS: catalog and analytical tables"]
    CHROMA["ChromaDB on EC2: vector collections"]
    APP["Streamlit on EC2: interactive dashboard"]
    S3 --> ETL --> RDS --> APP
    S3 --> EMB --> CHROMA --> APP
    S3 -->|Images| APP
```

The dashboard queries prepared RDS tables and existing ChromaDB collections at runtime. It does **not** scan the raw transaction CSV, recompute embeddings, or run Spark on every page load. Product image bytes are retrieved from S3 using the `s3_key` stored in the article catalog. An image manifest connects article IDs to those keys.

| Layer | Location and purpose |
| --- | --- |
| Raw data | `s3://msba-team2-data/` contains the original H&M inputs used by the analysis jobs. |
| Product photos and manifest | Images obtained from the Kaggle source were uploaded to the `mbd-hm-images` bucket. `image_manifest.csv` maps each catalog article to its S3 key and marks missing images; `image_utils.py` retrieves available photos. |
| Processing | Spark/ETL produces co-purchase and monthly summaries; `build_article_month_channel_counts.py` is the included Spark job for article-by-month-by-channel counts. |
| Structured data | RDS stores the article catalog, retained co-purchase recommendations, and trend/ranking tables. |
| Vectors | Persistent ChromaDB directories on EC2 hold text, image, and multimodal collections. |
| Interface | Streamlit combines the prepared data into five navigable pages. |

## Dashboard pages

| Page | What the user can do | Main source |
| --- | --- | --- |
| **Project Overview** | See the business problem, live catalog and recommendation coverage, capabilities, and system architecture. | RDS and ChromaDB |
| **Co-purchase Recommendations** | Filter or search for a product, inspect products frequently bought together, and examine confidence, lift, and shared baskets. | RDS `copurchase_recommendations` and `articles` |
| **Product Similarity** | Switch between text and visual similarity, select an indexed article and model, and retrieve nearby products. | ChromaDB vectors joined to RDS catalog; S3 images |
| **Fashion Trends** | Compare category, color, pattern, and sales-channel demand; inspect monthly heatmaps, top groups, and top products. | RDS monthly and top-article tables |
| **Hybrid Intelligence** | Select a product and one or more months; compare basket suggestions and similar styles with demand context and an opportunity matrix. | RDS + ChromaDB + S3 images |

The sidebar label is **Product Similarity**; its two choices are **Text similarity** and **Visual similarity**.

## Key data and definitions

- **Article ID:** The 10-character product variant identifier used to join transactions, catalog rows, image keys, and ChromaDB records. Preserve leading zeroes by storing it as text.
- **Image manifest:** `image_manifest.csv` has the columns `article_id`, `s3_key`, and `image_exists`. An available image has a relative bucket key such as `images/010/0108775015.jpg` and `image_exists=1`; an unavailable image has an empty key and `image_exists=0`. Join the manifest to the article catalog on the full 10-character `article_id`, not the shorter product code. The dashboard reads the resulting `s3_key` from RDS `articles` and requests that object from `mbd-hm-images`.
- **Co-purchase link:** A precomputed, retained association between a source article and a recommended article. `copurchase_count` counts shared baskets; `score` is displayed as confidence. A missing link is not proof that the products were never bought together. The hybrid page uses co-purchase results from the full recorded history; changing its month selector does not recalculate confidence.
- **Vector distance:** A ranking measure within the chosen ChromaDB collection. Smaller distance indicates closer vectors; it is neither purchase probability nor directly comparable across different models.
- **Purchase share:** A group's or product's purchases divided by the corresponding transaction total for the selected period. The hybrid demand change is the relative year-over-year change in share for the same selected months when a complete prior-year comparison is available. If article-level monthly counts are incomplete, the page labels and uses category-level demand instead. Selecting all recorded months cannot yield a complete prior-year comparison at the start of the dataset.
- **Opportunity matrix:** Horizontal position is cosine similarity in the chosen model; vertical position is recorded co-purchase confidence. Bubble size reflects selected-period purchase share. The dashed quadrant boundaries are display midpoints, not validated business thresholds. A similarity-only item appears at the baseline because no qualifying pair is stored, not because measured confidence equals zero.

The deployed text collection `hm_similarity_b_full_v1` contains approximately **105,542** indexed articles. The visual collections contain approximately **1,071** products each and are a research sample. The application offers several image/multimodal model collections, while the hybrid page uses `hm_image_fashionclip` for its visual mode. These numbers describe the observed deployment and can change if the indexes are rebuilt.

## Data preparation and storage

1. Store the original H&M catalog and transactions in `s3://msba-team2-data/`. Obtain the available article images from the Kaggle source and upload them to the separate image bucket, `mbd-hm-images`. Keep article IDs as strings throughout ingestion.
2. Generate `image_manifest.csv` after the image upload. It records the S3 key for each article with an image and an empty key for articles without one. Join the manifest to the article catalog by `article_id` so RDS `articles` has the `s3_key` and `image_exists` fields used by the dashboard. Validate a few `s3_key` objects against the image bucket.
3. Prepare historical basket recommendations and monthly category, color, pattern, sales-channel, and top-product summaries outside Streamlit. Load the results into RDS. The dashboard reads the prepared tables; the upstream co-purchase and embedding generation jobs are separate from the page modules.
4. For article-level demand, run `build_article_month_channel_counts.py` on EMR with `spark-submit --master yarn build_article_month_channel_counts.py`. Its source is `s3://msba-team2-data/transactions_train.csv`, and it writes headerless CSV parts to HDFS. The script header documents the `hdfs dfs -getmerge` step. Load the merged CSV with `load_article_month_channel_counts.sql`; adjust the `LOAD DATA LOCAL INFILE` path to the actual downloaded file.
5. `import_remaining_hm_csv.sql` defines and imports the monthly trend and top-article tables from prepared CSV outputs. Its example Windows paths are specific to the original build and must be changed for another environment. The deployed RDS schema also requires `articles` and `copurchase_recommendations` from the earlier catalog and basket preparation.
6. Persist the generated text and image embeddings in ChromaDB and ensure their IDs match catalog `article_id` values. The Streamlit app reads existing vectors; it does not download embedding models to serve a query.

The dashboard uses these RDS tables: `articles`, `copurchase_recommendations`, `monthly_category_trends`, `monthly_color_trends`, `monthly_pattern_trends`, `monthly_channel_trends`, `top_articles`, `top_articles_by_month`, and optionally `article_month_channel_counts`. The last table enables product-level demand when its monthly totals agree with the trend totals; otherwise the hybrid page falls back to a labeled category comparison.

## Application files and environment

| File | Responsibility |
| --- | --- |
| `app.py` | Streamlit entry point, navigation, and sidebar. |
| `overview.py` | Project overview and coverage metrics. |
| `copurchase.py` | Basket association explorer. |
| `similarity.py` | Text, image, and multimodal ChromaDB search. |
| `trends.py` | Historical trend views and top products. |
| `hybrid.py` | Combined product, period, recommendation, demand, and matrix view. |
| `image_utils.py` | S3 image retrieval and display. |
| `database.py` | RDS connection and `query_data` used by the page modules. |
| `image_manifest.csv` | Offline mapping from catalog article ID to image S3 key and availability. It is used to prepare catalog fields; the running dashboard queries those fields in RDS rather than reading this CSV. |

The deployed app directory is `/home/ec2-user/hm_dashboard/`; the existing virtual environment is `/home/ec2-user/hm_dashboard/.venv/`. The ChromaDB paths used by `similarity.py` are:

```text
/home/ec2-user/hm_recommendation_engine/databases/text_chromadb
/home/ec2-user/hm_recommendation_engine/databases/image_chromadb
```

The supplied `database.py` uses `st.connection("mysql", type="sql")` and calls `conn.query(...)`. A rebuilt deployment therefore needs a working named `mysql` SQL connection in Streamlit's connection configuration and a compatible SQL driver. The application uses Python 3.9 on EC2, Streamlit, pandas, NumPy, Altair, boto3/botocore, and ChromaDB. The graph on the overview page uses Streamlit's Graphviz chart support. For a clean rebuild, capture the installed dependencies into a `requirements.txt` from the working EC2 virtual environment and install those pinned versions in a new virtual environment. Database credentials and SSH private keys are deployment configuration and are not included in this README.

**Source handoff note:** The current local working folder contains `hm_app.py` (a working copy of the entry point). The actual entry point is named `app.py`, and `database.py` and `image_manifest.csv` were supplied separately. Include the current deployed `app.py`, the credential-free `database.py`, the manifest, and a dependency lockfile when assembling a fully reproducible source submission. Include a connection-configuration example without real credentials.

## Run and inspect the deployed dashboard

On EC2, first check whether Streamlit is already running:

```bash
curl -fsS http://127.0.0.1:8501/_stcore/health
```

If it is not running, use the existing virtual environment from the app directory:

```bash
cd /home/ec2-user/hm_dashboard
./.venv/bin/streamlit run app.py --server.port 8501
```

Keep that terminal session open while serving the dashboard. The EC2 instance has a private address, so a viewer on the university VPN can open a separate PowerShell window and establish an SSH tunnel using an authorized key:

```powershell
ssh -i "C:\path\to\approved-key.pem" -N -L 8502:127.0.0.1:8501 ec2-user@10.99.20.12
```

Keep the tunnel window open and visit `http://127.0.0.1:8502` on the same laptop. Here 8502 is the viewer's local port and 8501 is the Streamlit port on EC2. A `localhost` URL on one person's laptop cannot be sent as a working link to another laptop; each viewer needs their own tunnel or another approved deployment route.

## Verification and limitations

- Confirm that Overview displays RDS counts, both similarity index counts, and the architecture chart. Confirm each navigation page opens, the manifest's article IDs match RDS catalog IDs, and images load for articles with an S3 key.
- The project analyzes recorded H&M transactions from **September 2018 through September 2020**. It does not model current retail demand or validate the sales impact of recommendations.
- Visual similarity is restricted to the indexed research sample, even though the catalog and full text collection cover many more products. Not all catalog articles have images or retained basket links.
- When the complete `article_month_channel_counts` table is unavailable, selected-month top-product rankings use only each month's stored top-50 list and all-month rankings use the stored top-1,000 list. Filtering or combining those lists can omit products outside them; the page labels this limitation.
- The current dashboard depends on precomputed RDS tables and persistent ChromaDB files. Rebuilding the page code alone does not recreate the underlying data, vector indexes, or AWS permissions.
- Airflow scheduling and a RAG assistant are possible extensions; they are not part of this dashboard's current runtime.
