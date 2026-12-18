
import streamlit as st
import pandas as pd
import altair as alt

from database import query_data
from image_utils import display_product_image


def show_copurchase():

    st.header("Frequently Bought Together")

    st.caption(
        "Discover complementary products based on "
        "historical customer purchasing behavior."
    )

    # ==========================================
    # 1. Overall recommendation statistics
    # ==========================================

    summary = query_data("""
        SELECT
            COUNT(DISTINCT source_article_id) AS total_products,
            COUNT(*) AS total_recommendations,
            AVG(score) AS avg_confidence,
            AVG(lift) AS avg_lift
        FROM (
            SELECT
                source_article_id,
                recommended_article_id,
                MAX(score) AS score,
                MAX(lift) AS lift
            FROM copurchase_recommendations
            GROUP BY source_article_id, recommended_article_id
        ) unique_recommendations
    """)

    stats = summary.iloc[0]

    if int(stats["total_recommendations"]) == 0:
        st.warning("No recommendation records available.")
        return

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Products with recommendations",
        f"{int(stats['total_products']):,}"
    )

    col2.metric(
        "Recommendation links",
        f"{int(stats['total_recommendations']):,}"
    )

    col3.metric(
        "Average confidence",
        f"{float(stats['avg_confidence']):.2%}"
    )

    col4.metric(
    "Recommendations per product",
    f"{stats['total_recommendations'] / stats['total_products']:.2f}"
    )

    st.divider()

    # ==========================================
    # 2. Retrieve available source products
    # ==========================================

    products = query_data("""
        SELECT
            a.article_id,
            a.prod_name,
            a.product_type_name,
            a.colour_group_name,
            a.s3_key,
            a.image_exists
        FROM articles a
        INNER JOIN (
            SELECT DISTINCT source_article_id
            FROM copurchase_recommendations
        ) c
            ON a.article_id = c.source_article_id
        ORDER BY a.prod_name, a.article_id
    """)

    if products.empty:
        st.warning(
            "No recommendation IDs match the product catalog."
        )
        return

    products["article_id"] = (
        products["article_id"].astype(str)
    )

    products["product_type_name"] = (
        products["product_type_name"].fillna("Unknown")
    )

    products["colour_group_name"] = (
        products["colour_group_name"].fillna("Unknown")
    )

    products["prod_name"] = (
        products["prod_name"].fillna("Unnamed product")
    )

    products = products.drop_duplicates(subset=["article_id"])

    # ==========================================
    # 3. Product category and search filters
    # ==========================================

    st.subheader("Find a Product")

    filter1, filter2, filter3 = st.columns([1, 1, 2])

    categories = sorted(
        products["product_type_name"].unique().tolist()
    )

    with filter1:

        selected_category = st.selectbox(
            "Product category",
            ["All categories"] + categories
        )

    filtered = products.copy()

    if selected_category != "All categories":

        filtered = filtered[
            filtered["product_type_name"]
            == selected_category
        ]

    colors = sorted(
        filtered["colour_group_name"].unique().tolist()
    )

    with filter2:

        selected_color = st.selectbox(
            "Color",
            ["All colors"] + colors
        )

    if selected_color != "All colors":

        filtered = filtered[
            filtered["colour_group_name"]
            == selected_color
        ]

    with filter3:

        search_text = st.text_input(
            "Search by product name or article ID",
            placeholder="e.g. Strap top"
        )

    if search_text.strip():

        search_text = search_text.strip()

        filtered = filtered[
            filtered["prod_name"].str.contains(
                search_text,
                case=False,
                regex=False,
                na=False
            )
            |
            filtered["article_id"].str.contains(
                search_text,
                regex=False,
                na=False
            )
        ]

    if filtered.empty:
        st.warning("No products match your filters.")
        return

    st.caption(
        f"{len(filtered):,} matching products"
    )

    # ==========================================
    # 4. Select a product
    # ==========================================

    filtered = filtered.copy()

    filtered["display_label"] = (
        filtered["prod_name"]
        + " | "
        + filtered["colour_group_name"]
        + " | "
        + filtered["article_id"]
    )

    labels = dict(zip(
        filtered["article_id"],
        filtered["display_label"]
    ))

    selected_id = st.selectbox(
        "Select a product",
        options=filtered["article_id"].tolist(),
        format_func=lambda x: labels[x]
    )

    selected = filtered.loc[
        filtered["article_id"] == selected_id
    ].iloc[0]

    # ==========================================
    # 5. Display selected product
    # ==========================================

    st.divider()
    st.subheader("Selected Product")

    image_col, detail_col = st.columns([1, 3])

    with image_col:

        display_product_image(
            selected["s3_key"]
        )

    with detail_col:

        st.markdown(
            f"### {selected['prod_name']}"
        )

        st.write(
            f"**Article ID:** {selected_id}"
        )

        st.write(
            f"**Category:** "
            f"{selected['product_type_name']}"
        )

        st.write(
            f"**Color:** "
            f"{selected['colour_group_name']}"
        )

    # ==========================================
    # 6. Retrieve recommendations, then select five distinct products
    # ==========================================

    recommendations = query_data(
        """
        SELECT
            c.recommended_article_id,
            a.prod_name,
            a.product_type_name,
            a.colour_group_name,
            a.s3_key,
            a.image_exists,
            c.`rank`,
            c.copurchase_count,
            c.score,
            c.lift
        FROM copurchase_recommendations c
        LEFT JOIN articles a
            ON c.recommended_article_id = a.article_id
        WHERE c.source_article_id = :article_id
        ORDER BY c.`rank`, c.score DESC, c.copurchase_count DESC,
                 c.recommended_article_id
        """,
        params={"article_id": selected_id}
    )

    if recommendations.empty:
        st.info("No recommendations available.")
        return

    recommendations["recommended_article_id"] = (
        recommendations["recommended_article_id"]
        .astype(str)
    )

    for column in ["rank", "score", "lift", "copurchase_count"]:

        recommendations[column] = pd.to_numeric(
            recommendations[column],
            errors="coerce"
        )

    # Duplicate pairs in the RDS table (or a non-unique catalog join) must
    # not consume recommendation slots. Deduplicate before taking the top five.
    recommendations = (
        recommendations
        .sort_values(
            ["rank", "score", "copurchase_count", "recommended_article_id"],
            ascending=[True, False, False, True],
            kind="stable"
        )
        .drop_duplicates(subset=["recommended_article_id"], keep="first")
        .head(5)
        .reset_index(drop=True)
    )
    recommendations["rank"] = range(1, len(recommendations) + 1)

    recommendations["prod_name"] = (
        recommendations["prod_name"]
        .fillna("Unknown product")
    )

    recommendations["chart_label"] = (
        recommendations["prod_name"]
        + " ("
        + recommendations["recommended_article_id"]
        + ")"
    )

    # ==========================================
    # 7. Recommendation cards
    # ==========================================

    st.divider()

    st.subheader("Frequently Bought Together")

    st.caption(
        f"Top {len(recommendations)} recommendations "
        "ranked by historical purchase confidence."
    )

    # One full-width row per recommendation matches the selected-product
    # layout: a quarter-width photo on the left, details on the right.
    for _, row in recommendations.iterrows():

        with st.container(border=True):

            image_col, detail_col = st.columns([1, 3], gap="large")

            with image_col:
                display_product_image(row["s3_key"])

            with detail_col:
                st.caption(f"Recommendation #{int(row['rank'])}")
                st.markdown(f"### {row['prod_name']}")
                st.caption(
                    f"{row['recommended_article_id']}  ·  "
                    f"{row['product_type_name']}  |  "
                    f"{row['colour_group_name']}"
                )

                confidence_col, lift_col, baskets_col = st.columns(3)
                confidence_col.metric("Confidence", f"{row['score']:.2%}")
                lift_col.metric("Lift", f"{row['lift']:.2f}")
                baskets_col.metric(
                    "Shared baskets",
                    f"{row['copurchase_count']:,.0f}"
                )

    
    # ==========================================
    # 8. Recommendation comparison matrix
    # ==========================================

    import html

    st.divider()
    st.subheader("Recommendation Strength")

    st.caption(
        "Compare purchase probability, association "
        "strength and supporting evidence."
    )

    comparison = recommendations[
        [
            "rank",
            "prod_name",
            "recommended_article_id",
            "score",
            "lift",
            "copurchase_count"
        ]
    ].copy()

    comparison = comparison.sort_values("rank")

    # Define colors
    confidence_color = "#CC071E"
    lift_color = "#507BB5"
    count_color = "#40917A"

    # Calculate maximum values for relative bar scaling
    max_confidence = comparison["score"].max()
    max_lift = comparison["lift"].max()
    max_count = comparison["copurchase_count"].max()

    # Generate individual metric bars
    def metric_bar(value, max_value, color, label):

        if pd.isna(value):
            return "—"

        percentage = (
            value / max_value * 100
            if pd.notna(max_value) and max_value > 0
            else 0
        )

        percentage = max(0, min(percentage, 100))

        return f"""
        <div style="
            display:flex;
            align-items:center;
            gap:10px;
            width:100%;
        ">
            <div style="
                flex:1;
                height:9px;
                background-color:#EEEEEE;
                border-radius:5px;
                overflow:hidden;
            ">
                <div style="
                    width:{percentage:.2f}%;
                    height:100%;
                    background-color:{color};
                    border-radius:5px;
                "></div>
            </div>
            <span style="
                font-size:13px;
                white-space:nowrap;
                min-width:55px;
                text-align:right;
            ">
                {label}
            </span>
        </div>
        """

    # Generate table rows
    rows = ""

    for _, row in comparison.iterrows():

        product_name = html.escape(
            str(row["prod_name"])
        )

        article_id = html.escape(
            str(row["recommended_article_id"])
        )

        confidence_bar = metric_bar(
            row["score"],
            max_confidence,
            confidence_color,
            f"{row['score']:.2%}"
        )

        lift_bar = metric_bar(
            row["lift"],
            max_lift,
            lift_color,
            f"{row['lift']:,.2f}"
        )

        count_bar = metric_bar(
            row["copurchase_count"],
            max_count,
            count_color,
            f"{row['copurchase_count']:,.0f}"
        )

        rows += f"""
        <tr>
            <td style="text-align:center;">
                {int(row['rank'])}
            </td>
            <td>{product_name}</td>
            <td>{article_id}</td>
            <td>{confidence_bar}</td>
            <td>{lift_bar}</td>
            <td>{count_bar}</td>
        </tr>
        """

    # Create styled comparison table
    table_html = f"""
    <style>
        .recommendation-matrix-wrapper {{
            width:100%;
            overflow-x:auto;
            border:1px solid #E2E2E2;
            border-radius:10px;
            margin-top:12px;
            margin-bottom:16px;
        }}

        .recommendation-matrix {{
            width:100%;
            min-width:800px;
            border-collapse:collapse;
            font-size:14px;
            color:#262626;
            background-color:#FFFFFF;
        }}

        .recommendation-matrix th {{
            background-color:#F5F6F8;
            padding:14px 12px;
            text-align:left;
            font-weight:600;
            border-bottom:1px solid #E2E2E2;
        }}

        .recommendation-matrix td {{
            padding:15px 12px;
            border-bottom:1px solid #EEEEEE;
            vertical-align:middle;
        }}

        .recommendation-matrix tr:last-child td {{
            border-bottom:none;
        }}

        .recommendation-matrix tbody tr:hover {{
            background-color:#FAFAFA;
        }}
    </style>

    <div class="recommendation-matrix-wrapper">
        <table class="recommendation-matrix">
            <thead>
                <tr>
                    <th style="width:6%;">Rank</th>
                    <th style="width:24%;">Product</th>
                    <th style="width:13%;">Article ID</th>
                    <th style="width:19%;">Confidence</th>
                    <th style="width:19%;">Lift</th>
                    <th style="width:19%;">Shared Baskets</th>
                </tr>
            </thead>
            <tbody>
                {rows}
            </tbody>
        </table>
    </div>
    """

    st.html(table_html)

    st.caption(
        "Bars are scaled independently within each metric "
        "for the currently selected product."
    )

    # Metric explanations
    c1, c2, c3 = st.columns(3)

    with c1:

        st.markdown(
            f'<span style="color:{confidence_color};'
            'font-weight:600;">Confidence</span>',
            unsafe_allow_html=True
        )

        st.caption(
            "Likelihood of purchasing the recommended "
            "product given the selected product."
        )

    with c2:

        st.markdown(
            f'<span style="color:{lift_color};'
            'font-weight:600;">Lift</span>',
            unsafe_allow_html=True
        )

        st.caption(
            "Strength of the purchase association "
            "relative to independent purchasing."
        )

    with c3:

        st.markdown(
            f'<span style="color:{count_color};'
            'font-weight:600;">Shared Baskets</span>',
            unsafe_allow_html=True
        )

        st.caption(
            "Amount of historical evidence "
            "supporting the recommendation."
        )


    # ==========================================
    # 9. Business interpretation
    # ==========================================

    best = recommendations.iloc[0]

    st.subheader("Business Insight")

    st.info(
        f"Among historical baskets containing "
        f"{selected['prod_name']} "
        f"({selected['colour_group_name']}), "
        f"{best['score']:.2%} also contained "
        f"{best['prod_name']} "
        f"({best['colour_group_name']}). "
        f"The observed co-occurrence was "
        f"{best['lift']:.2f} times the level "
        f"expected under statistical independence."
    )

    with st.expander("Methodology and metric definitions"):

        st.markdown("""
        **Basket definition**

        Transactions from the same customer, date,
        and sales channel are grouped into one basket.

        **Confidence**

        The proportion of baskets containing the source
        product that also contain the recommended product.

        **Lift**

        The ratio of observed co-occurrence to expected
        co-occurrence under statistical independence.

        **Co-purchase count**

        The number of historical baskets containing
        both products.

        **Recommendation criteria**

        - At least 20 shared baskets.
        - Each article appears in at least 50 baskets.
        - Lift greater than 1 before rounding.
        - Maximum five recommendations per source product.
        - Ranked primarily by confidence.

        Recommendations are calculated using the full
        historical transaction dataset.
        """)
