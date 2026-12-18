"""Project overview for the H&M Streamlit dashboard.

The coverage tiles are read from RDS. Chroma counts describe the two indexes
used for the dashboard's text and visual similarity, not sales coverage.
"""

import pandas as pd
import streamlit as st

from database import query_data


TEXT_COLLECTION = "hm_similarity_b_full_v1"
IMAGE_COLLECTION = "hm_image_fashionclip"


@st.cache_data(ttl=600, show_spinner=False)
def _coverage():
    rows = query_data("""
        SELECT
            (SELECT COUNT(*) FROM articles) AS catalog_count,
            (SELECT COUNT(*) FROM articles
             WHERE s3_key IS NOT NULL AND s3_key <> '') AS image_count,
            (SELECT COUNT(DISTINCT source_article_id)
             FROM copurchase_recommendations) AS source_count,
            (SELECT COUNT(*) FROM (
                SELECT source_article_id, recommended_article_id
                FROM copurchase_recommendations
                GROUP BY source_article_id, recommended_article_id
            ) AS unique_pairs) AS link_count
    """)
    if rows.empty:
        raise ValueError("RDS did not return dataset coverage.")
    result = {name: int(rows.iloc[0][name] or 0) for name in (
        "catalog_count", "image_count", "source_count", "link_count"
    )}
    months = query_data("""
        SELECT MIN(month) AS first_month, MAX(month) AS last_month
        FROM monthly_category_trends
    """)
    if not months.empty and pd.notna(months.iloc[0]["first_month"]):
        result["period"] = (
            str(months.iloc[0]["first_month"]),
            str(months.iloc[0]["last_month"]),
        )
    return result


@st.cache_data(ttl=600, show_spinner=False)
def _similarity_coverage():
    from similarity import _client, _text_client

    text_count = _text_client().get_collection(TEXT_COLLECTION).count()
    image_count = _client().get_collection(IMAGE_COLLECTION).count()
    return int(text_count), int(image_count)


def _capability(title, description, detail):
    with st.container(border=True):
        st.markdown("#### " + title)
        st.write(description)
        st.caption(detail)


ARCHITECTURE = r'''
digraph architecture {
    graph [rankdir=TB, bgcolor="transparent", pad="0.35", nodesep="0.55",
           ranksep="0.70", splines=polyline, outputorder=edgesfirst]
    node [shape=box, style="rounded,filled", fontname="Arial", fontsize=14,
          color="#9aa7b4", penwidth=1.4, margin="0.22,0.14"]
    edge [color="#768495", penwidth=1.6, arrowsize=0.8, fontname="Arial",
          fontsize=11, fontcolor="#526171"]

    s3 [label="Amazon S3\nTransactions · catalog · product images",
        fillcolor="#edf2f7"]
    analytics [label="Basket and trend processing\nHistorical transactions → summary tables",
               fillcolor="#fff3df", color="#c09a60"]
    embeddings [label="Embedding pipelines\nText and image vectors",
                fillcolor="#fff3df", color="#c09a60"]
    rds [label="Amazon RDS\nCatalog · co-purchase · monthly trends",
         fillcolor="#e9f4ed", color="#75a286"]
    chroma [label="ChromaDB\nFull text index · image research sample",
            fillcolor="#e9f4ed", color="#75a286"]
    app [label="EC2 / Streamlit\nRecommendations · trends · hybrid insights",
         fillcolor="#fce8eb", color="#c4818d", penwidth=2]

    {rank=same; analytics; embeddings}
    {rank=same; rds; chroma}
    s3 -> analytics -> rds -> app
    s3 -> embeddings -> chroma -> app
    s3 -> app [label="Photos", constraint=false, color="#9ca7b3"]
}
'''


def show_overview():
    st.header("Project Overview")

    # Preserve the original project framing and coverage section.
    st.subheader("Business Problem")
    st.write(
        "Fashion retailers manage large product catalogs and rapidly changing "
        "customer preferences."
    )
    st.write(
        "Our solution integrates historical purchasing behavior, product visual "
        "characteristics, and fashion demand trends to support more relevant "
        "product recommendations and merchandising decisions."
    )

    st.subheader("Dataset and Recommendation Coverage")
    try:
        coverage = _coverage()
    except Exception as exc:
        coverage = None
        st.warning(f"RDS coverage metrics are temporarily unavailable: {exc}")

    labels = (
        ("Product catalog", "catalog_count"),
        ("Articles with images", "image_count"),
        ("Products with recommendations", "source_count"),
        ("Recommendation links", "link_count"),
    )
    for column, (label, field) in zip(st.columns(4), labels):
        column.metric(label, f"{coverage[field]:,}" if coverage else "—")
    if coverage and coverage.get("period"):
        start, end = coverage["period"]
        st.caption(f"Recorded monthly analysis: {start} through {end}.")

    try:
        text_count, image_count = _similarity_coverage()
    except Exception:
        text_count = image_count = None
    st.caption(
        f"Data connections · RDS: {'connected' if coverage else 'unavailable'} · "
        f"ChromaDB: {'connected' if text_count is not None else 'unavailable'}"
    )

    st.divider()
    st.subheader("Analytical Capabilities")

    left, right = st.columns(2, gap="large")
    with left:
        _capability(
            "01 | Co-purchase",
            "Find products associated with the same historical shopping baskets. "
            "Explore recorded confidence and lift.",
            ("Live · RDS qualified recommendation links" if coverage else
             "RDS temporarily unavailable"),
        )
    with right:
        similarity_detail = (
            f"Live · ChromaDB: {text_count:,} text-indexed articles; "
            f"{image_count:,} image-indexed articles in a research sample"
            if text_count is not None and image_count is not None else
            "ChromaDB index counts currently unavailable"
        )
        _capability(
            "02 | Product Similarity",
            "Compare product descriptions or retrieve related products using "
            "stored image and multimodal embeddings.",
            similarity_detail,
        )

    left, right = st.columns(2, gap="large")
    with left:
        _capability(
            "03 | Fashion Trends",
            "Explore monthly category, color, pattern, and sales-channel demand, "
            "seasonality, and top products.",
            ("Live · RDS historical trend summaries" if coverage else
             "RDS temporarily unavailable"),
        )
    with right:
        _capability(
            "04 | Hybrid Insights",
            "Choose a product and one or more months. See basket matches and "
            "similar styles with demand context and a product opportunity matrix.",
            ("Live · RDS + ChromaDB; image results use the research sample"
             if coverage and text_count is not None else
             "One or more data sources temporarily unavailable"),
        )

    st.subheader("System Architecture")
    st.caption("Two analytical paths join in the EC2 dashboard; product photos are read from S3.")
    st.graphviz_chart(ARCHITECTURE, use_container_width=True)
    st.caption(
        "S3 data is processed into RDS summaries and ChromaDB vectors; the "
        "Streamlit app reads both and displays product photos from S3."
    )

    st.subheader("How to Interpret the Results")
    st.markdown(
        "- **Co-purchase:** A missing stored link does not mean two items were never "
        "purchased together. The recommendation table contains only retained pairs.\n"
        "- **Similarity:** Text covers the indexed catalog; image and multimodal "
        "results come from a smaller research sample. Vector distance is not a "
        "purchase probability.\n"
        "- **Demand:** A change in purchase share compares selected months with the "
        "same months a year earlier when that comparison exists.\n"
        "- **Scope:** The analysis describes recorded historical behavior. It does "
        "not validate future sales or the incremental impact of a recommendation."
    )


# Allow an older app.py import convention without duplicating the page.
show_project_overview = show_overview
