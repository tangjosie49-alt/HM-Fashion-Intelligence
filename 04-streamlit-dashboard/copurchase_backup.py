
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
            COUNT(DISTINCT source_article_id)
                AS total_products,
            COUNT(*) AS total_recommendations,
            AVG(score) AS avg_confidence,
            AVG(lift) AS avg_lift
        FROM copurchase_recommendations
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
        "Average lift",
        f"{float(stats['avg_lift']):.2f}x"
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
    # 6. Retrieve top 5 recommendations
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
        ORDER BY c.`rank`
        LIMIT 5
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

    for column in ["score", "lift", "copurchase_count"]:

        recommendations[column] = pd.to_numeric(
            recommendations[column],
            errors="coerce"
        )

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

    columns = st.columns(len(recommendations))

    for col, (_, row) in zip(
        columns,
        recommendations.iterrows()
    ):

        with col:

            with st.container(border=True):

                st.caption(
                    f"Recommendation #{int(row['rank'])}"
                )

                display_product_image(
                    row["s3_key"]
                )

                st.markdown(
                    f"**{row['prod_name']}**"
                )

                st.caption(
                    row["recommended_article_id"]
                )

                st.caption(
                    f"{row['product_type_name']} | "
                    f"{row['colour_group_name']}"
                )

                st.metric(
                    "Confidence",
                    f"{row['score']:.2%}"
                )

                st.metric(
                    "Lift",
                    f"{row['lift']:.2f}x"
                )

                st.caption(
                    f"{row['copurchase_count']:,.0f} "
                    "shared baskets"
                )

    # ==========================================
    # 8. Recommendation strength chart
    # ==========================================

    st.divider()

    st.subheader("Recommendation Strength")

    metric = st.radio(
        "Compare products by",
        [
            "Confidence",
            "Lift",
            "Co-purchase count"
        ],
        horizontal=True
    )

    metric_map = {
        "Confidence": "score",
        "Lift": "lift",
        "Co-purchase count": "copurchase_count"
    }

    format_map = {
        "Confidence": ".1%",
        "Lift": ".2f",
        "Co-purchase count": ",.0f"
    }

    metric_col = metric_map[metric]
    axis_format = format_map[metric]

    base = alt.Chart(recommendations).encode(

        y=alt.Y(
            "chart_label:N",
            title=None,
            sort=alt.SortField(
                field=metric_col,
                order="descending"
            ),
            axis=alt.Axis(labelLimit=300)
        ),

        x=alt.X(
            f"{metric_col}:Q",
            title=metric,
            axis=alt.Axis(format=axis_format)
        ),

        tooltip=[
            alt.Tooltip(
                "prod_name:N",
                title="Product"
            ),
            alt.Tooltip(
                "recommended_article_id:N",
                title="Article ID"
            ),
            alt.Tooltip(
                "score:Q",
                title="Confidence",
                format=".2%"
            ),
            alt.Tooltip(
                "lift:Q",
                title="Lift",
                format=".2f"
            ),
            alt.Tooltip(
                "copurchase_count:Q",
                title="Shared baskets",
                format=","
            )
        ]
    )

    bars = base.mark_bar(
        color="#CC071E",
        cornerRadiusEnd=4,
        size=30
    )

    labels_chart = base.mark_text(
        align="left",
        dx=5
    ).encode(
        text=alt.Text(
            f"{metric_col}:Q",
            format=axis_format
        )
    )

    chart = (
        bars + labels_chart
    ).properties(
        height=300
    ).configure_view(
        strokeWidth=0
    )

    st.altair_chart(
        chart,
        use_container_width=True
    )

    # ==========================================
    # 9. Detailed recommendation results
    # ==========================================

    st.subheader("Recommendation Details")

    display_columns = [
        "rank",
        "recommended_article_id",
        "prod_name",
        "product_type_name",
        "colour_group_name",
        "copurchase_count",
        "score",
        "lift"
    ]

    st.dataframe(
        recommendations[display_columns],
        hide_index=True,
        use_container_width=True,
        column_config={
            "rank": "Rank",
            "recommended_article_id": "Article ID",
            "prod_name": "Product Name",
            "product_type_name": "Category",
            "colour_group_name": "Color",
            "copurchase_count": "Shared Baskets",
            "score": st.column_config.NumberColumn(
                "Confidence",
                format="percent"
            ),
            "lift": st.column_config.NumberColumn(
                "Lift",
                format="%.2f"
            )
        }
    )

    # ==========================================
    # 10. Business interpretation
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
