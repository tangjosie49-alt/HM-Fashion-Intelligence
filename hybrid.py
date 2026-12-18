"""Hybrid recommendations from live RDS history and the EC2 Chroma indexes.

Add `from hybrid import show_hybrid` to app.py and call `show_hybrid()` for the
Hybrid Intelligence navigation item. Python 3.9 / Streamlit 1.50 compatible.
"""

from datetime import datetime

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from database import query_data
from image_utils import display_product_image
from similarity import IMAGE_DB, TEXT_DB, _client, _neighbors, _text_client


TEXT_COLLECTION = "hm_similarity_b_full_v1"
IMAGE_COLLECTION = "hm_image_fashionclip"


def _values(rows, column):
    return rows[column].astype(str).tolist() if not rows.empty else []


def _placeholders(values, prefix):
    params = {f"{prefix}_{i}": value for i, value in enumerate(values)}
    return ", ".join(f":{name}" for name in params), params


@st.cache_data(ttl=600, show_spinner=False)
def _months():
    rows = query_data("SELECT DISTINCT month FROM monthly_category_trends ORDER BY month")
    return tuple(_values(rows, "month"))


@st.cache_data(ttl=600, show_spinner=False)
def _categories():
    rows = query_data("""
        SELECT DISTINCT product_type_name AS category
        FROM articles WHERE product_type_name IS NOT NULL
        ORDER BY product_type_name
    """)
    return tuple(_values(rows, "category"))


@st.cache_data(ttl=600, show_spinner=False)
def _search_products(term, category="All categories"):
    selected_category = None if category == "All categories" else category
    if term.strip():
        term = term.strip()
        rows = query_data("""
            SELECT a.article_id, a.prod_name, a.product_type_name,
                   a.colour_group_name, a.s3_key
            FROM articles a
            WHERE (a.article_id LIKE :prefix OR a.prod_name LIKE :name)
              AND (:category IS NULL OR a.product_type_name = :category)
            ORDER BY CASE WHEN a.article_id = :exact THEN 0
                          WHEN a.article_id LIKE :prefix THEN 1 ELSE 2 END,
                     a.prod_name, a.article_id
            LIMIT 50
        """, params={"exact": term, "prefix": f"{term}%", "name": f"%{term}%",
                     "category": selected_category})
    else:
        if selected_category:
            rows = query_data("""
                SELECT a.article_id, a.prod_name, a.product_type_name,
                       a.colour_group_name, a.s3_key
                FROM top_articles t
                JOIN articles a ON a.article_id = t.article_id
                WHERE a.product_type_name = :category
                ORDER BY t.`rank` LIMIT 50
            """, params={"category": selected_category})
            if rows.empty:
                rows = query_data("""
                    SELECT article_id, prod_name, product_type_name,
                           colour_group_name, s3_key
                    FROM articles WHERE product_type_name = :category
                    ORDER BY article_id LIMIT 50
                """, params={"category": selected_category})
        else:
            rows = query_data("""
                SELECT a.article_id, a.prod_name, a.product_type_name,
                       a.colour_group_name, a.s3_key
                FROM top_articles t
                JOIN articles a ON a.article_id = t.article_id
                ORDER BY t.`rank` LIMIT 1000
            """)
            # One representative of each type makes the starting list diverse.
            # Typing in the search box still searches the entire articles table.
            rows = rows.drop_duplicates("product_type_name").head(50)
    if not rows.empty:
        rows["article_id"] = rows["article_id"].astype(str)
        rows = rows.drop_duplicates("article_id")
    return rows


@st.cache_data(ttl=600, show_spinner=False)
def _catalog(article_ids):
    if not article_ids:
        return pd.DataFrame()
    chunks = []
    for start in range(0, len(article_ids), 200):
        ids = article_ids[start:start + 200]
        holders, params = _placeholders(ids, "id")
        chunks.append(query_data(f"""
            SELECT article_id, prod_name, product_type_name,
                   colour_group_name, s3_key
            FROM articles WHERE article_id IN ({holders})
        """, params=params))
    rows = pd.concat(chunks, ignore_index=True)
    if not rows.empty:
        rows["article_id"] = rows["article_id"].astype(str)
        rows = rows.drop_duplicates("article_id").set_index("article_id", drop=False)
    return rows


@st.cache_data(ttl=600, show_spinner=False)
def _basket(article_id):
    rows = query_data("""
        SELECT recommended_article_id, `rank`, score,
               copurchase_count, lift
        FROM copurchase_recommendations
        WHERE source_article_id = :id
        ORDER BY `rank`, score DESC, copurchase_count DESC,
                 recommended_article_id
        LIMIT 50
    """, params={"id": article_id})
    if rows.empty:
        return rows
    rows["recommended_article_id"] = rows["recommended_article_id"].astype(str)
    for field in ("score", "copurchase_count", "lift"):
        rows[field] = pd.to_numeric(rows[field], errors="coerce")
    return rows.drop_duplicates("recommended_article_id").head(5).reset_index(drop=True)


@st.cache_data(ttl=600, show_spinner=False)
def _article_counts_available():
    rows = query_data("""
        SELECT COUNT(*) AS n FROM information_schema.tables
        WHERE table_schema = DATABASE()
          AND table_name = 'article_month_channel_counts'
    """)
    return bool(int(rows.iloc[0]["n"]))


def _prior_year(month):
    date = datetime.strptime(month, "%Y-%m")
    return f"{date.year - 1:04d}-{date.month:02d}"


@st.cache_data(ttl=600, show_spinner=False)
def _period_data(article_ids, categories, months):
    """Shares use all transactions as denominators, not a top-product list."""
    previous = tuple(_prior_year(month) for month in months)
    required = tuple(sorted(set(months + previous)))
    month_sql, month_params = _placeholders(required, "month")
    totals = query_data(f"""
        SELECT month, SUM(purchase_count) AS total
        FROM monthly_category_trends
        WHERE month IN ({month_sql}) GROUP BY month
    """, params=month_params)
    totals_by_month = {str(row["month"]): int(row["total"])
                       for _, row in totals.iterrows()}
    current_total = sum(totals_by_month.get(month, 0) for month in months)
    prior_complete = all(totals_by_month.get(month, 0) > 0 for month in previous)
    prior_total = sum(totals_by_month.get(month, 0) for month in previous)
    current_complete = all(totals_by_month.get(month, 0) > 0 for month in months)

    use_articles = False
    if _article_counts_available() and current_complete:
        coverage_months = required if prior_complete else months
        coverage_sql, coverage_params = _placeholders(coverage_months, "coverage")
        coverage = query_data(f"""
            SELECT month, SUM(purchase_count) AS total
            FROM article_month_channel_counts
            WHERE month IN ({coverage_sql}) GROUP BY month
        """, params=coverage_params)
        article_totals = {str(row["month"]): int(row["total"])
                          for _, row in coverage.iterrows()}
        use_articles = all(article_totals.get(month) == totals_by_month[month]
                           for month in coverage_months)

    counts = {}
    kind = "product" if use_articles else "category"
    if use_articles and article_ids:
        id_sql, id_params = _placeholders(article_ids, "id")
        rows = query_data(f"""
            SELECT article_id, month, SUM(purchase_count) AS n
            FROM article_month_channel_counts
            WHERE month IN ({month_sql}) AND article_id IN ({id_sql})
            GROUP BY article_id, month
        """, params={**month_params, **id_params})
        for _, row in rows.iterrows():
            key = (str(row["article_id"]), str(row["month"]))
            counts[key] = int(row["n"])
    elif categories:
        cat_sql, cat_params = _placeholders(tuple(sorted(set(categories.values()))), "cat")
        rows = query_data(f"""
            SELECT category, month, purchase_count AS n
            FROM monthly_category_trends
            WHERE month IN ({month_sql}) AND category IN ({cat_sql})
        """, params={**month_params, **cat_params})
        for _, row in rows.iterrows():
            counts[(str(row["category"]), str(row["month"]))] = int(row["n"])

    result = {}
    for article_id in article_ids:
        category = categories.get(article_id)
        lookup = article_id if use_articles else category
        current_n = sum(counts.get((lookup, month), 0) for month in months)
        prior_n = sum(counts.get((lookup, month), 0) for month in previous)
        current_share = current_n / current_total if current_complete and current_total else None
        prior_share = prior_n / prior_total if prior_complete and prior_total else None
        change = ((current_share / prior_share) - 1) if (
            current_share is not None and prior_share is not None and prior_share > 0
        ) else None
        result[article_id] = {
            "kind": kind, "share": current_share, "change": change,
            "current_count": current_n if current_complete else None,
            "prior_count": prior_n if prior_complete else None,
            "prior_months": previous,
        }
    return result, kind


def _demand_label(info):
    prefix = "Product" if info["kind"] == "product" else "Category"
    if info["change"] is None:
        return f"{prefix} demand: no prior-year comparison"
    return f"{prefix} purchase-share change: {info['change']:+.1%} YoY"


def _demand_help(info, months):
    source = "article" if info["kind"] == "product" else "category"
    current = info["current_count"]
    previous = info["prior_count"]
    return (
        f"{source.title()} purchase share across {', '.join(months)} versus "
        f"{', '.join(info['prior_months'])}. "
        f"Recorded purchases: {current if current is not None else 'unavailable'} "
        f"versus {previous if previous is not None else 'unavailable'}. "
        "Percentage change in share, not percentage-point change."
    )


def _chroma_collection(mode):
    if mode == "Visual · research sample":
        if not (IMAGE_DB / "chroma.sqlite3").is_file():
            return None
        return _client().get_collection(IMAGE_COLLECTION)
    if not (TEXT_DB / "chroma.sqlite3").is_file():
        return None
    return _text_client().get_collection(TEXT_COLLECTION)


def _cosine_scores(collection, article_ids):
    if collection is None or not article_ids:
        return {}
    records = collection.get(ids=list(article_ids), include=["embeddings"])
    embeddings = records.get("embeddings")
    if embeddings is None or len(embeddings) == 0:
        return {}
    vectors = {str(article_id): np.asarray(vector, dtype=float)
               for article_id, vector in zip(records["ids"], embeddings)}
    source = vectors.get(article_ids[0])
    if source is None:
        return {}
    source_norm = np.linalg.norm(source)
    if source_norm == 0:
        return {}
    return {
        article_id: float(np.dot(source, vector) / (source_norm * np.linalg.norm(vector)))
        for article_id, vector in vectors.items()
        if article_id != article_ids[0] and np.linalg.norm(vector) > 0
    }


def _product_card(article_id, catalog, demand, months, detail, badge):
    if article_id not in catalog.index:
        return
    row = catalog.loc[article_id]
    with st.container(border=True):
        image_col, detail_col = st.columns([1, 3], gap="large")
        with image_col:
            key = row.get("s3_key")
            display_product_image(key if pd.notna(key) else None)
        with detail_col:
            name = row.get("prod_name")
            st.markdown(f"### {name if pd.notna(name) else 'Unnamed product'}")
            product_type = row.get("product_type_name")
            color_name = row.get("colour_group_name")
            st.caption(
                f"{article_id} · "
                f"{product_type if pd.notna(product_type) else 'Unknown category'} · "
                f"{color_name if pd.notna(color_name) else 'Unknown color'}"
            )
            st.write(f"**{badge}:** {detail}")
            info = demand[article_id]
            change = info["change"]
            color = "#168449" if change is not None and change > 0 else "#6c737c"
            st.markdown(
                f"<div style='color:{color};font-weight:600'>"
                f"{_demand_label(info)}</div>", unsafe_allow_html=True,
            )
            st.caption(_demand_help(info, months))


def _opportunity_chart(selected_id, basket, alternatives, catalog,
                       demand, collection, mode):
    basket_by_id = {
        row["recommended_article_id"]: row for _, row in basket.iterrows()
    } if not basket.empty else {}
    alternative_ids = [article_id for article_id, _ in alternatives]
    candidates = list(dict.fromkeys(list(basket_by_id) + alternative_ids))
    cosine = _cosine_scores(collection, [selected_id] + candidates)
    points = []
    for article_id in candidates:
        if article_id not in cosine or article_id not in catalog.index:
            continue
        has_pair = article_id in basket_by_id
        score = basket_by_id[article_id]["score"] if has_pair else None
        score = float(score) if score is not None and pd.notna(score) else None
        if score is not None and score < 0:
            score = None
        source = "Both" if has_pair and article_id in alternative_ids else (
            "Pair" if has_pair else "Similar style"
        )
        info = demand[article_id]
        points.append({
            "article_id": article_id,
            "name": str(catalog.loc[article_id].get("prod_name") or article_id)[:25],
            "cosine": cosine[article_id],
            "position_y": score if score is not None else 0.0,
            "pair_evidence": f"{score:.2%}" if score is not None else "No qualifying link shown",
            "source": source,
            "share": info["share"] if info["share"] is not None else 0.0,
            "demand": _demand_label(info),
        })
    if not points:
        st.info("No candidates have embeddings in the selected similarity model for this graph.")
        return None
    frame = pd.DataFrame(points)
    linked = frame.loc[frame["position_y"] > 0, "position_y"]
    x_min, x_max = float(frame["cosine"].min()), float(frame["cosine"].max())
    padding = max(0.02, (x_max - x_min) * 0.12)
    x_min, x_max = max(-1.0, x_min - padding), min(1.0, x_max + padding)
    if x_max <= x_min:
        x_max = min(1.0, x_min + 0.05)
    y_max = max(0.02, float(linked.max()) * 1.25 if not linked.empty else 0.02)
    # Midpoints keep the four plotted regions equal in width and height.
    # They describe the displayed range; they are not calibrated business cutoffs.
    x_mid = (x_min + x_max) / 2
    y_mid = y_max / 2
    x = alt.X("cosine:Q", title="Cosine similarity in selected model",
              scale=alt.Scale(domain=[x_min, x_max]))
    y = alt.Y("position_y:Q", title="Recorded co-purchase confidence",
              scale=alt.Scale(domain=[0, y_max]), axis=alt.Axis(format="%"))
    colors = alt.Color("source:N", legend=None, scale=alt.Scale(
        domain=["Pair", "Similar style", "Both"],
        range=["#36865d", "#4676ae", "#8861a5"],
    ))
    background = pd.DataFrame([
        {"x0": x_min, "x1": x_mid, "y0": 0, "y1": y_mid, "fill": "#f0f1f0"},
        {"x0": x_mid, "x1": x_max, "y0": 0, "y1": y_mid, "fill": "#f3eef8"},
        {"x0": x_min, "x1": x_mid, "y0": y_mid, "y1": y_max, "fill": "#eaf4ee"},
        {"x0": x_mid, "x1": x_max, "y0": y_mid, "y1": y_max, "fill": "#eaf0f9"},
    ])
    quadrants = alt.Chart(background).mark_rect().encode(
        # Shared axes inherit titles from the first layer of a layered chart.
        x=alt.X("x0:Q", scale=alt.Scale(domain=[x_min, x_max]),
                title="Cosine similarity in selected model"),
        x2="x1:Q", y=alt.Y("y0:Q", scale=alt.Scale(domain=[0, y_max]),
                            axis=alt.Axis(format="%"),
                            title="Recorded co-purchase confidence"),
        y2="y1:Q", color=alt.Color("fill:N", scale=None, legend=None),
    )
    bubbles = alt.Chart(frame).mark_circle(stroke="white", strokeWidth=2, opacity=.87).encode(
        x=x, y=y, color=colors,
        size=alt.Size("share:Q", legend=None, scale=alt.Scale(range=[100, 380])),
        tooltip=[
            alt.Tooltip("name:N", title="Product"),
            alt.Tooltip("article_id:N", title="Article ID"),
            alt.Tooltip("source:N", title="Source"),
            alt.Tooltip("cosine:Q", title="Cosine similarity", format=".3f"),
            alt.Tooltip("pair_evidence:N", title="Co-purchase"),
            alt.Tooltip("share:Q", title=f"{next(iter(demand.values()))['kind'].title()} share", format=".3%"),
            alt.Tooltip("demand:N", title="Demand change"),
        ],
    )
    quadrant_names = pd.DataFrame([
        {"x": (x_min + x_mid) / 2, "y": y_max * .94,
         "label": "Complementary", "fill": "#347c56"},
        {"x": (x_mid + x_max) / 2, "y": y_max * .94,
         "label": "Both signals", "fill": "#3968a1"},
        {"x": (x_min + x_mid) / 2, "y": y_max * .08,
         "label": "Lower pair evidence", "fill": "#777777"},
        {"x": (x_mid + x_max) / 2, "y": y_max * .08,
         "label": "Similar styles", "fill": "#80619b"},
    ])
    quadrant_labels = alt.Chart(quadrant_names).mark_text(
        fontSize=14, fontWeight="bold", opacity=.8
    ).encode(x="x:Q", y="y:Q", text="label:N",
             color=alt.Color("fill:N", scale=None, legend=None))
    vertical = alt.Chart(pd.DataFrame({"cut": [x_mid]})).mark_rule(
        strokeDash=[5, 5], color="#999"
    ).encode(x="cut:Q")
    horizontal = alt.Chart(pd.DataFrame({"cut": [y_mid]})).mark_rule(
        strokeDash=[5, 5], color="#999"
    ).encode(y="cut:Q")
    st.caption("Green: purchased together · Blue: similar style · Purple: both. "
               "Hover over a bubble for the product and its metrics.")
    _, chart_col, _ = st.columns([1, 14, 1])
    with chart_col:
        st.altair_chart(
            (quadrants + vertical + horizontal + quadrant_labels + bubbles)
            .properties(height=430),
            use_container_width=True,
        )
    missing = len(candidates) - len(points)
    st.caption(
        f"The dashed lines mark the midpoints of the displayed similarity and "
        f"confidence ranges. {missing} candidate(s) lack an embedding "
        f"in {mode} and are omitted. Similarity-only products sit at the baseline "
        "because no qualifying pair is stored; that is not a measured zero. "
        "Bubble size reflects selected-period purchase share."
    )
    with st.expander("View plotted products and exact metrics"):
        st.dataframe(
            frame[["name", "article_id", "source", "cosine", "pair_evidence", "demand"]]
            .rename(columns={"name": "Product", "article_id": "Article ID",
                             "source": "Role", "cosine": "Cosine similarity",
                             "pair_evidence": "Co-purchase", "demand": "Demand change"}),
            hide_index=True, use_container_width=True,
        )
    return {"points": frame, "x_mid": x_mid, "y_mid": y_mid,
            "missing": missing}


def _business_insights(matrix, demand):
    st.subheader("Business insights")
    if matrix is None:
        st.info("Choose the text similarity model or an indexed visual product "
                "to compare candidates in the matrix.")
        return
    frame = matrix["points"]
    x_mid, y_mid = matrix["x_mid"], matrix["y_mid"]
    st.write(
        "Upper left highlights recorded co-purchases with lower relative similarity: "
        "use these as complementary suggestions. Upper right has both signals. "
        "Lower right contains similar styles with weaker or no qualifying pair evidence: "
        "present these as alternatives, without assuming they add to the same basket. "
        "Lower left has less evidence from the two selected signals."
    )
    linked = frame[frame["position_y"] > 0]
    dual = linked[(linked["cosine"] >= x_mid) & (linked["position_y"] >= y_mid)]
    complementary = linked[(linked["cosine"] < x_mid) &
                           (linked["position_y"] >= y_mid)]
    similar_only = frame[(frame["source"] == "Similar style") &
                         (frame["cosine"] >= x_mid)]
    if not dual.empty:
        row = dual.sort_values("position_y", ascending=False).iloc[0]
        st.write(
            f"**Both signals:** {row['name']} has {row['pair_evidence']} recorded "
            "co-purchase confidence and high similarity relative to the displayed candidates."
        )
    if not complementary.empty:
        row = complementary.sort_values("position_y", ascending=False).iloc[0]
        st.write(
            f"**Pairing opportunity:** {row['name']} has {row['pair_evidence']} "
            "recorded co-purchase confidence and is a distinct style in this comparison."
        )
    if not similar_only.empty:
        row = similar_only.sort_values("cosine", ascending=False).iloc[0]
        st.write(
            f"**Alternative style:** {row['name']} is a close match in the selected "
            "similarity model, but has no qualifying co-purchase link in the stored list."
        )
    rising = [row for _, row in frame.iterrows()
              if demand[row["article_id"]]["change"] is not None and
              demand[row["article_id"]]["change"] > 0]
    if rising:
        best = max(rising, key=lambda row: demand[row["article_id"]]["change"])
        info = demand[best["article_id"]]
        level = "Product" if info["kind"] == "product" else "Category"
        st.write(
            f"**Historical demand:** {best['name']} has {level.lower()} purchase-share "
            f"change of {info['change']:+.1%} versus the same selected months a year earlier."
        )
    st.caption(
        "The dashed thresholds are midpoints of this display, not validated cutoffs. "
        "A missing co-purchase link is not a measured zero; similarity and historical "
        "demand do not establish incremental sales or causation."
    )


def show_hybrid():
    st.header("Hybrid Recommendation & Insights")
    st.caption("Two ways to recommend products, with historical demand on each card.")
    try:
        all_months = _months()
        if not all_months:
            st.warning("Monthly trend summaries are not available in RDS.")
            return
        category_col, search_col, month_col = st.columns([1, 2, 1])
        with category_col:
            category = st.selectbox(
                "Category", ["All categories"] + list(_categories()),
                key="hybrid_category",
            )
        with search_col:
            term = st.text_input("Find a product", placeholder="Name or article ID")
            choices = _search_products(term, category)
            if choices.empty:
                st.info("No catalog products match that search.")
                return
            lookup = choices.set_index("article_id", drop=False)
            selected_id = st.selectbox(
                "Selected product", choices["article_id"].tolist(),
                format_func=lambda article_id: (
                    f"{lookup.loc[article_id]['prod_name']} · "
                    f"{lookup.loc[article_id]['colour_group_name']} · {article_id}"
                ),
            )
            if not term.strip():
                st.caption(
                    "Popular starting products across categories. Type a name or "
                    "article ID to search the full catalog."
                )
        with month_col:
            period = st.radio(
                "Analysis period", ["Selected months", "All months"],
                horizontal=True, key="hybrid_period_scope",
            )
            if period == "All months":
                months = all_months
                st.caption(f"All recorded months ({all_months[0]} to {all_months[-1]})")
            else:
                months = st.multiselect(
                    "Choose months", list(reversed(all_months)),
                    default=[all_months[-1]],
                    placeholder="Choose one or more months",
                )
        if not months:
            st.info("Select at least one month to see demand context.")
            return
        months = tuple(sorted(months))
        st.caption("Category filters the source-product list. Recommendations may include other categories.")
        st.info(
            "The selected months control demand comparisons. Co-purchase confidence "
            "uses the full recorded transaction history and does not change with this selection."
        )
        if period == "All months":
            st.caption(
                "All months include the beginning of the recorded history, so a complete "
                "prior-year comparison is unavailable. Purchase shares and counts still use "
                "the full recorded period."
            )
        basket = _basket(selected_id)
        count = st.segmented_control(
            "Number of suggestions", options=[3, 5], default=3,
            key="hybrid_result_count",
        ) or 3
        basket_ids = _values(basket.head(count), "recommended_article_id")
        mode = st.segmented_control(
            "Similarity source", ["Text · full catalog", "Visual · research sample"],
            default="Text · full catalog", key="hybrid_similarity_mode",
        ) or "Text · full catalog"
        collection = _chroma_collection(mode)
        alternatives = _neighbors(collection, selected_id, max(10, count)) if collection else []
        alternative_ids = [article_id for article_id, _ in alternatives
                           if article_id != selected_id][:count]

        all_ids = tuple(dict.fromkeys([selected_id] + basket_ids +
                                      [article_id for article_id, _ in alternatives]))
        catalog = _catalog(all_ids)
        categories = {article_id: str(catalog.loc[article_id]["product_type_name"])
                      for article_id in all_ids if article_id in catalog.index and
                      pd.notna(catalog.loc[article_id]["product_type_name"])}
        demand, demand_kind = _period_data(all_ids, categories, months)

        if demand_kind == "category":
            st.caption(
                "Product-level monthly counts are unavailable or incomplete for this comparison. "
                "The cards show category purchase-share change, clearly labeled as category demand."
            )
        selected = lookup.loc[selected_id]
        with st.container(border=True):
            image_col, info_col = st.columns([1, 3], gap="large")
            with image_col:
                key = selected.get("s3_key")
                display_product_image(key if pd.notna(key) else None)
            with info_col:
                st.markdown(f"### {selected.get('prod_name') or 'Unnamed product'}")
                st.caption(f"{selected_id} · {selected.get('product_type_name') or 'Unknown category'} "
                           f"· {selected.get('colour_group_name') or 'Unknown color'}")
                selected_demand = demand[selected_id]
                change = selected_demand["change"]
                color = "#168449" if change is not None and change > 0 else "#6c737c"
                st.markdown(
                    f"<div style='color:{color};font-weight:600'>"
                    f"{_demand_label(selected_demand)}</div>", unsafe_allow_html=True,
                )
                st.caption(_demand_help(selected_demand, months))
        st.subheader("Pair with this item")
        st.caption("Complementary suggestions from recorded co-purchases.")
        if basket_ids:
            for article_id in basket_ids:
                row = basket[basket["recommended_article_id"] == article_id].iloc[0]
                confidence = f"{row['score']:.2%}" if pd.notna(row["score"]) else "unavailable"
                baskets = (f"{int(row['copurchase_count']):,}" if
                           pd.notna(row["copurchase_count"]) else "unknown")
                detail = f"Confidence {confidence} · {baskets} shared baskets"
                _product_card(article_id, catalog, demand, months, detail, "Bought together")
        else:
            st.info(
                "No co-purchase recommendations are stored for this article as a source "
                "in the precomputed RDS table. The stored pairs are a filtered set; "
                "this does not mean the item was never bought with another product."
            )

        st.subheader("Explore similar styles")
        st.caption("Related designs may be alternatives or additional purchases.")
        if mode.startswith("Visual"):
            st.caption("The image index covers 1,071 research-sample products.")
        if alternative_ids:
            distances = dict(alternatives)
            for article_id in alternative_ids:
                distance = distances[article_id]
                detail = (f"Vector distance {float(distance):.3f}" if distance is not None
                          else "Vector distance unavailable")
                _product_card(article_id, catalog, demand, months, detail, mode)
        else:
            st.info("This product is not indexed in the selected similarity source, "
                    "or no neighboring products were returned. Try the text index.")

        st.subheader("Product opportunity matrix")
        st.caption("The same candidate products, with similarity and co-purchase evidence side by side.")
        matrix = _opportunity_chart(selected_id, basket.head(count),
                                    alternatives[:count], catalog, demand, collection, mode)
        _business_insights(matrix, demand)
    except ImportError:
        st.error("Install the dashboard's Chroma dependency to use hybrid recommendations.")
    except Exception as exc:
        st.error(f"Hybrid analysis could not be loaded: {exc}")


show_hybrid_intelligence = show_hybrid
