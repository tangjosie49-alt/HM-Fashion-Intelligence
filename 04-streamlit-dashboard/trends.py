"""Fashion trend explorer backed by the six monthly summary tables in RDS."""

from calendar import month_abbr
from html import escape

import altair as alt
import pandas as pd
import streamlit as st

from database import query_data
from image_utils import display_product_image


SEASONS = {
    1: ("Winter", "#dcecf9"), 2: ("Winter", "#dcecf9"),
    3: ("Spring", "#def1df"), 4: ("Spring", "#def1df"),
    5: ("Spring", "#def1df"), 6: ("Summer", "#fff0bf"),
    7: ("Summer", "#fff0bf"), 8: ("Summer", "#fff0bf"),
    9: ("Fall", "#fbe1cc"), 10: ("Fall", "#fbe1cc"),
    11: ("Fall", "#fbe1cc"), 12: ("Winter", "#dcecf9"),
}

COLOR_HEX = {
    "Black": "#171717", "White": "#ffffff", "Dark Blue": "#183a70",
    "Light Beige": "#dfc9a9", "Blue": "#2865bf", "Beige": "#cbb58d",
    "Light Blue": "#9ac9f4", "Light Pink": "#f4b8cc",
    "Off White": "#f7f4e9", "Grey": "#888b8e", "Red": "#c6373f",
    "Greenish Khaki": "#748459", "Dark Red": "#7e1e2d",
    "Dark Grey": "#4a4f54", "Dark Green": "#245840",
    "Pink": "#e678a4", "Yellow": "#e6bf3c",
    "Yellowish Brown": "#a5793f", "Light Grey": "#ced1d4",
    "Light Orange": "#f6b27e", "Dark Beige": "#937b5c",
    "Dark Orange": "#b66421", "Gold": "#c19a31",
    "Dark Pink": "#a83c70", "Green": "#4e9b60",
    "Light Yellow": "#fff1a2", "Orange": "#e97931",
    "Light Green": "#b4d899", "Dark Turquoise": "#186c72",
    "Silver": "#b7bec6", "Dark Yellow": "#a88622",
    "Light Purple": "#c9b1dd", "Light Turquoise": "#a9e1db",
    "Turquoise": "#37b2b2", "Other Pink": "#d79ab5",
    "Greyish Beige": "#b7aea0", "Dark Purple": "#553972",
    "Other Yellow": "#d3b661", "Light Red": "#f29aa1",
    "Purple": "#8960ad", "Other Orange": "#dc915e",
    "Other": "#8a8a8a", "Other Red": "#b55b63",
    "Other Green": "#6e9876", "Other Blue": "#688bb5",
    "Other Purple": "#9c82b0", "Other Turquoise": "#6ea8aa",
    "Bronze/Copper": "#aa6d3c", "Transparent": "#e8eef2",
    "Unknown": "#727272",
}
LIGHT_COLORS = {
    "White", "Off White", "Light Beige", "Light Grey",
    "Light Yellow", "Transparent", "Silver",
}

@st.cache_data(ttl=600, show_spinner=False)
def _load_trends():
    tables = {}
    for key, table in (
        ("category", "monthly_category_trends"),
        ("color", "monthly_color_trends"),
        ("pattern", "monthly_pattern_trends"),
        ("channel", "monthly_channel_trends"),
    ):
        tables[key] = query_data(
            f"SELECT * FROM {table} ORDER BY month"  # fixed table names above
        )
    return tables


@st.cache_data(ttl=600, show_spinner=False)
def _available_product_channels():
    table = query_data("""
        SELECT COUNT(*) AS available
        FROM information_schema.tables
        WHERE table_schema = DATABASE()
          AND table_name = 'article_month_channel_counts'
    """)
    if not int(table.iloc[0]["available"]):
        return []
    channels = query_data("""
        SELECT DISTINCT sales_channel_id
        FROM article_month_channel_counts
        ORDER BY sales_channel_id
    """)
    return channels["sales_channel_id"].astype(int).tolist()


@st.cache_data(ttl=600, show_spinner=False)
def _product_filter_options():
    columns = {
        "product_type_name": "category",
        "colour_group_name": "color",
        "graphical_appearance_name": "pattern",
    }
    return {
        column: sorted(
            query_data(f"SELECT DISTINCT {column} AS {alias} FROM articles")
            [alias].dropna().astype(str).unique().tolist()
        )
        for column, alias in columns.items()
    }


@st.cache_data(ttl=600, show_spinner=False)
def _load_top_products(selected_months, filters=(), channel=None, full_counts=False):
    """Rank after applying filters; use exact counts when the aggregate exists."""
    parameters = {}
    conditions = []
    if selected_months is not None:
        parameters.update({
            f"month_{index}": month for index, month in enumerate(selected_months)
        })
        placeholders = ", ".join(f":month_{index}" for index in range(len(selected_months)))
        conditions.append(f"t.month IN ({placeholders})")
    if channel is not None:
        parameters["channel"] = int(channel)
        conditions.append("t.sales_channel_id = :channel")
    allowed = {"product_type_name", "colour_group_name", "graphical_appearance_name"}
    for column, values in filters:
        if column not in allowed:
            raise ValueError("Unexpected product filter")
        placeholders = []
        for index, value in enumerate(values):
            name = f"{column}_{index}"
            parameters[name] = value
            placeholders.append(f":{name}")
        if placeholders:
            conditions.append(f"a.{column} IN ({', '.join(placeholders)})")
    if full_counts:
        source = "article_month_channel_counts"
    elif selected_months is None:
        source = "top_articles"
    else:
        source = "top_articles_by_month"
    if channel is not None and not full_counts:
        raise ValueError("Sales channel needs article-level channel counts")
    where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    products = query_data(f"""
        SELECT t.article_id, SUM(t.purchase_count) AS purchase_count,
               a.prod_name, a.product_type_name, a.colour_group_name,
               a.graphical_appearance_name, a.s3_key
        FROM {source} t
        LEFT JOIN articles a ON a.article_id = t.article_id
        {where}
        GROUP BY t.article_id, a.prod_name, a.product_type_name,
                 a.colour_group_name, a.graphical_appearance_name, a.s3_key
        ORDER BY purchase_count DESC, t.article_id
        LIMIT 10
    """, params=parameters)
    products = products.copy()
    products["rank"] = range(1, len(products) + 1)
    return products


def _prepare(frame, label_column):
    frame = frame.copy()
    frame["month"] = pd.to_datetime(frame["month"], format="%Y-%m", errors="coerce")
    frame = frame.dropna(subset=["month"])
    frame["purchase_count"] = pd.to_numeric(frame["purchase_count"], errors="coerce").fillna(0)
    frame["purchase_share"] = pd.to_numeric(frame["purchase_share"], errors="coerce")
    frame[label_column] = frame[label_column].fillna("Unknown").astype(str)
    return frame


def _metric_selector(key):
    return st.radio(
        "Measure", ["Purchase share", "Purchase count"],
        horizontal=True, key=f"{key}_measure",
    )


def _line_chart(frame, label_column, names, metric, key):
    data = frame[frame[label_column].isin(names)].copy()
    if data.empty:
        st.info("Select at least one series to see its monthly trend.")
        return
    value = "purchase_share" if metric == "Purchase share" else "purchase_count"
    fmt = ".1%" if value == "purchase_share" else ",.0f"
    data["month_label"] = data["month"].dt.strftime("%b %Y")
    color = (
        alt.Color(
            f"{label_column}:N", title=None, legend=None,
            scale=alt.Scale(domain=names, range=[COLOR_HEX.get(name, "#777777") for name in names]),
        )
        if key == "color" else alt.Color(f"{label_column}:N", title=None)
    )
    base = alt.Chart(data).encode(
        x=alt.X("month:T", title="Month", axis=alt.Axis(format="%b %Y", labelAngle=-35)),
        y=alt.Y(f"{value}:Q", title=metric, axis=alt.Axis(format="%" if value == "purchase_share" else "~s")),
        color=color,
        tooltip=[
            alt.Tooltip("month_label:N", title="Month"),
            alt.Tooltip(f"{label_column}:N", title=label_column.title()),
            alt.Tooltip(f"{value}:Q", title=metric, format=fmt),
        ],
    )
    chart = base.mark_line(strokeWidth=2.5) + base.mark_circle(size=55, stroke="#64748b", strokeWidth=0.7)
    if key == "color":
        pale = [name for name in names if name in LIGHT_COLORS]
        if pale:
            outline = alt.Chart(data[data[label_column].isin(pale)]).mark_line(
                color="#64748b", strokeWidth=5
            ).encode(x="month:T", y=f"{value}:Q", detail=f"{label_column}:N")
            chart = outline + chart
    st.altair_chart(chart.properties(height=330).interactive(), use_container_width=True, key=f"{key}_chart")
    if key == "color":
        items = "".join(
            "<span style='display:inline-flex;align-items:center;gap:6px;white-space:nowrap'>"
            f"<span style='display:inline-block;width:14px;height:14px;border-radius:50%;"
            f"background:{COLOR_HEX.get(name, '#777777')};border:1px solid #64748b'></span>"
            f"{escape(name)}</span>" for name in names
        )
        st.markdown(
            "<div style='display:flex;flex-wrap:wrap;gap:12px 20px;margin:4px 0 16px'>"
            + items + "</div>", unsafe_allow_html=True,
        )


def _heatmap(frame, label_column, names, metric, year):
    """Use a compact HTML grid to keep month numbers and season bands readable."""
    if not names:
        st.info("Select a series to display the monthly heatmap.")
        return
    subset = frame.loc[
        (frame["month"].dt.year == year) & frame[label_column].isin(names),
        [label_column, "month", "purchase_count", "purchase_share"],
    ]
    field = "purchase_share" if metric == "Purchase share" else "purchase_count"
    values = pd.to_numeric(subset[field], errors="coerce").dropna()
    low = float(values.min()) if not values.empty else 0
    high = float(values.max()) if not values.empty else 0
    colors = ["#fff1f2", "#fda4af", "#fb4e60", "#c51636", "#790d27"]
    cells = [
        "<div style='overflow-x:auto'><table style='width:100%;min-width:800px;"
        "border-collapse:separate;border-spacing:3px;table-layout:fixed'>"
        "<colgroup><col style='width:170px'>" + "<col>" * 12 + "</colgroup>"
    ]
    cells.append("<thead><tr><th style='text-align:left'>Series</th>")
    for month in range(1, 13):
        season, background = SEASONS[month]
        cells.append(
            f"<th title='{season}' style='background:{background};padding:9px 2px;"
            f"border-radius:5px;text-align:center'>{month_abbr[month]}</th>"
        )
    cells.append("</tr></thead><tbody>")
    lookup = {(row[label_column], row["month"].month): row[field] for _, row in subset.iterrows()}
    for name in names:
        cells.append(f"<tr><th style='text-align:left;white-space:nowrap;overflow:hidden;text-overflow:ellipsis' title='{escape(name, quote=True)}'>{escape(name)}</th>")
        for month in range(1, 13):
            value = lookup.get((name, month))
            if value is None or pd.isna(value):
                cells.append("<td title='No data' style='text-align:center;background:#f3f3f3;border-radius:5px;padding:12px 2px;color:#999'>—</td>")
            else:
                number = float(value)
                level = min(4, int((number - low) / (high - low) * 5)) if high > low else 2
                text_color = "white" if level >= 3 else "#2b2023"
                label = f"{number:.1%}" if field == "purchase_share" else f"{number:,.0f}"
                cells.append(
                    f"<td title='{escape(name, quote=True)} · {month_abbr[month]} {year}: {label}' "
                    f"style='background:{colors[level]};color:{text_color};"
                    f"text-align:center;border-radius:5px;padding:12px 2px;font-size:13px;font-weight:600'>{label}</td>"
                )
        cells.append("</tr>")
    cells.append("</tbody></table></div>")
    st.markdown("".join(cells), unsafe_allow_html=True)
    low_label = f"{low:.1%}" if field == "purchase_share" else f"{low:,.0f}"
    high_label = f"{high:.1%}" if field == "purchase_share" else f"{high:,.0f}"
    swatches = "".join(f"<span style='display:inline-block;width:28px;height:14px;background:{color}'></span>" for color in colors)
    st.markdown(
        f"<div style='display:flex;align-items:center;gap:8px;margin:8px 0;color:#555'>"
        f"<span>Lower ({low_label})</span><span style='display:flex;gap:2px'>{swatches}</span>"
        f"<span>Higher ({high_label})</span></div>", unsafe_allow_html=True,
    )
    st.caption("Five red levels compare the values shown above. Header colors mark seasons; gray means no data.")


def _series_tab(frame, label_column, title, key, heatmap=False):
    if frame.empty:
        st.info(f"No {title.lower()} trend records are available in RDS.")
        return
    frame = _prepare(frame, label_column)
    if frame.empty:
        st.info("No valid monthly records are available.")
        return
    st.subheader(f"{title} trends")
    labels = (frame.groupby(label_column)["purchase_count"].sum()
              .sort_values(ascending=False).index.tolist())
    options = st.multiselect(
        f"Choose {title.lower()} to compare",
        labels, default=labels[:5], key=f"{key}_series",
    )
    first, second = st.columns([2, 1])
    with first:
        all_months = sorted(frame["month"].dt.strftime("%Y-%m").unique().tolist())
        start, end = st.select_slider(
            "Month range", options=all_months,
            value=(all_months[0], all_months[-1]), key=f"{key}_range",
        )
    with second:
        measure = _metric_selector(key)
    in_range = frame[frame["month"].dt.strftime("%Y-%m").between(start, end)]
    st.caption("Purchase share is each group's portion of that month's transactions; use it to compare months with different total volume.")
    _line_chart(in_range, label_column, options, measure, key)

    if heatmap:
        st.subheader("Seasonal monthly heatmap")
        available_years = sorted(frame["month"].dt.year.unique().tolist())
        default_year = available_years.index(2019) if 2019 in available_years else len(available_years) - 1
        year = st.selectbox("Year", available_years, index=default_year, key=f"{key}_year")
        _heatmap(frame, label_column, options, measure, year)

    st.subheader("Top groups in selected period")
    rank = in_range.groupby(label_column, as_index=False)["purchase_count"].sum()
    rank = rank.sort_values("purchase_count", ascending=False).head(10)
    total_purchases = in_range["purchase_count"].sum()
    if rank.empty or not total_purchases:
        st.info("No purchases are available in the selected period.")
        return
    rank["purchase_share"] = rank["purchase_count"] / total_purchases
    chart = alt.Chart(rank).mark_bar(color="#c81435", cornerRadiusEnd=4).encode(
        x=alt.X(
            "purchase_count:Q",
            title="Purchases",
            axis=alt.Axis(format="~s"),
        ),
        y=alt.Y(
            f"{label_column}:N",
            title=None,
            sort=alt.SortField(field="purchase_count", order="descending"),
        ),
        tooltip=[
            alt.Tooltip(f"{label_column}:N", title="Group"),
            alt.Tooltip("purchase_count:Q", title="Purchase count", format=",.0f"),
            alt.Tooltip("purchase_share:Q", title="Purchase share", format=".1%"),
        ],
    )
    st.altair_chart(
        chart.properties(height=360), use_container_width=True, key=f"{key}_ranking"
    )
    st.caption("Purchase share is calculated from all groups across the selected months.")


def _channel_tab(frame):
    if frame.empty:
        st.info("No sales channel trend records are available in RDS.")
        return
    frame = _prepare(frame, "sales_channel_id")
    frame["channel"] = "Channel " + frame["sales_channel_id"].astype(str)
    st.subheader("Sales channel mix")
    st.caption("Channel IDs are shown as stored in the H&M data. No online or store label is assumed.")
    measure = _metric_selector("channel")
    _line_chart(frame, "channel", sorted(frame["channel"].unique()), measure, "channel")
    latest = frame[frame["month"] == frame["month"].max()].copy()
    if not latest.empty:
        latest["date"] = latest["month"].dt.strftime("%B %Y")
        st.caption(f"Latest recorded month: {latest['date'].iloc[0]}")
        cols = st.columns(len(latest))
        for col, (_, row) in zip(cols, latest.iterrows()):
            col.metric(row["channel"], f"{row['purchase_share']:.1%}",
                       help=f"{int(row['purchase_count']):,} purchases")


def _products_tab(months):
    st.subheader("Most purchased products")
    scope = st.radio(
        "Ranking period", ["Selected months", "All months"], horizontal=True
    )
    selected_months = None
    if scope == "Selected months":
        selected = st.multiselect(
            "Choose months", months[::-1], default=months[-1:],
            placeholder="Select one or more months",
        )
        if not selected:
            st.info("Choose at least one month to see product rankings.")
            return
        selected_months = tuple(sorted(selected))

    dimensions = {
        "Category": "product_type_name",
        "Color": "colour_group_name",
        "Pattern": "graphical_appearance_name",
    }
    options = _product_filter_options()
    channel_ids = _available_product_channels()
    st.markdown("#### Filter products")
    category_col, color_col, pattern_col, channel_col = st.columns(4)
    selected_filters = {}
    for column_ui, (label, column) in zip(
        (category_col, color_col, pattern_col), dimensions.items()
    ):
        with column_ui:
            selected_filters[column] = st.multiselect(
                label, options[column],
                placeholder={
                    "Category": "All categories", "Color": "All colors",
                    "Pattern": "All patterns",
                }[label],
                key=f"product_{column}",
            )
    with channel_col:
        channel_label = st.selectbox(
            "Sales channel",
            ["All channels"] + [f"Channel {number}" for number in channel_ids],
            disabled=not channel_ids,
            help=(
                None if channel_ids else
                "Upload article_month_channel_counts to RDS to enable this filter."
            ),
        )
    channel = None if channel_label == "All channels" else int(channel_label.split()[-1])
    filters = tuple(
        (column, tuple(values)) for column, values in selected_filters.items() if values
    )
    products = _load_top_products(
        selected_months, filters, channel, full_counts=bool(channel_ids)
    )
    if products.empty:
        st.info("No products match these filters and months.")
        return
    if channel_ids:
        st.caption("Ranked by purchases across the chosen months and filters.")
    elif scope == "Selected months":
        st.caption(
            "These rankings use each month's overall top-50 list. Products outside "
            "those lists are unavailable, so filtered and combined rankings may be incomplete. "
            "The sales channel filter will appear after article-level channel counts are loaded."
        )
    else:
        st.caption(
            "These rankings use the stored all-time top-1,000 list. Products outside "
            "that list are unavailable for filtering. The sales channel filter needs "
            "article-level channel counts."
        )
    st.caption("Product images and descriptions come from the article catalog.")
    for _, row in products.head(10).iterrows():
        with st.container(border=True):
            image_col, info_col = st.columns([1, 3], gap="large")
            with image_col:
                image_key = row.get("s3_key")
                display_product_image(image_key if pd.notna(image_key) else None)
            with info_col:
                st.caption(f"#{int(row['rank'])} · {row['article_id']}")
                name = row.get("prod_name")
                category = row.get("product_type_name")
                color = row.get("colour_group_name")
                pattern = row.get("graphical_appearance_name")
                st.markdown(f"### {name if pd.notna(name) else 'Unnamed product'}")
                st.caption(
                    " · ".join(
                        str(value) if pd.notna(value) else "Unknown"
                        for value in (category, color, pattern)
                    )
                )
                st.metric("Purchases", f"{int(row['purchase_count']):,}")


def show_trends():
    st.header("Fashion Trend Explorer")
    st.caption("Explore historical fashion demand and seasonal purchasing patterns, September 2018–September 2020.")
    try:
        trends = _load_trends()
        category, color, pattern, channel, products = st.tabs(
            ["Category", "Color", "Pattern", "Sales Channel", "Top Products"]
        )
        with category:
            _series_tab(trends["category"], "category", "Categories", "category", heatmap=True)
        with color:
            _series_tab(trends["color"], "color", "Colors", "color", heatmap=True)
        with pattern:
            _series_tab(trends["pattern"], "pattern", "Patterns", "pattern", heatmap=True)
        with channel:
            _channel_tab(trends["channel"])
        with products:
            months = sorted(trends["category"]["month"].astype(str).unique().tolist())
            _products_tab(months)
    except Exception as exc:
        st.error(f"Fashion trend data could not be loaded: {exc}")
