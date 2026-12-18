"""Live product similarity search over the text and image Chroma indexes on EC2."""

from pathlib import Path

import pandas as pd
import streamlit as st

from database import query_data
from image_utils import display_product_image


IMAGE_DB = Path("/home/ec2-user/hm_recommendation_engine/databases/image_chromadb")
TEXT_DB = Path("/home/ec2-user/hm_recommendation_engine/databases/text_chromadb")
MODELS = {
    "hm_image_fashionclip": "FashionCLIP · image",
    "hm_image_clip_b16": "CLIP ViT-B/16 · image",
    "hm_image_siglip2": "SigLIP2 · image",
    "hm_multimodal_fashionclip_025": "FashionCLIP multimodal · 0.25",
    "hm_multimodal_fashionclip_050": "FashionCLIP multimodal · 0.50",
    "hm_multimodal_fashionclip_075": "FashionCLIP multimodal · 0.75",
}
TEXT_MODELS = {
    "hm_similarity_b_full_v1": "Full catalog · text model B",
    "hm_similarity_a_v1": "Research sample · text model A",
    "hm_similarity_b_v1": "Research sample · text model B",
}


@st.cache_resource(show_spinner=False)
def _client():
    import chromadb

    return chromadb.PersistentClient(path=str(IMAGE_DB))


@st.cache_resource(show_spinner=False)
def _text_client():
    import chromadb

    return chromadb.PersistentClient(path=str(TEXT_DB))


@st.cache_data(ttl=600, show_spinner=False)
def _collection_ids(name, kind="visual"):
    collection = (_client() if kind == "visual" else _text_client()).get_collection(name)
    count = collection.count()
    if not count:
        return ()
    records = collection.get(limit=count, include=[])
    return tuple(str(article_id) for article_id in records["ids"])


@st.cache_data(ttl=600, show_spinner=False)
def _catalog(article_ids):
    if not article_ids:
        return pd.DataFrame()
    chunks = []
    for start in range(0, len(article_ids), 250):
        batch = article_ids[start:start + 250]
        params = {f"id_{i}": article_id for i, article_id in enumerate(batch)}
        placeholders = ", ".join(f":{key}" for key in params)
        chunks.append(query_data(f"""
            SELECT article_id, product_code, prod_name, product_type_name,
                   colour_group_name, graphical_appearance_name, s3_key
            FROM articles WHERE article_id IN ({placeholders})
        """, params=params))
    data = pd.concat(chunks, ignore_index=True)
    if data.empty:
        return data
    data["article_id"] = data["article_id"].astype(str)
    return data.drop_duplicates("article_id").set_index("article_id", drop=False)


@st.cache_data(ttl=600, show_spinner=False)
def _search_catalog(term):
    """Return a small searchable catalog window for the full text index."""
    if not term.strip():
        return pd.DataFrame()
    term = term.strip()
    rows = query_data("""
        SELECT article_id, product_code, prod_name, product_type_name,
               colour_group_name, graphical_appearance_name, s3_key
        FROM articles
        WHERE article_id LIKE :prefix OR prod_name LIKE :name
        ORDER BY CASE WHEN article_id = :exact THEN 0
                      WHEN article_id LIKE :prefix THEN 1 ELSE 2 END,
                 prod_name, article_id
        LIMIT 50
    """, params={"exact": term, "prefix": f"{term}%", "name": f"%{term}%"})
    if rows.empty:
        return rows
    rows["article_id"] = rows["article_id"].astype(str)
    return rows.drop_duplicates("article_id").set_index("article_id", drop=False)


def _value(row, field, fallback="Unknown"):
    value = row.get(field)
    return str(value) if pd.notna(value) and str(value).strip() else fallback


def _image_key(row):
    value = row.get("s3_key")
    return value if pd.notna(value) else None


def _neighbors(collection, selected_id, limit):
    """Use the already indexed image vector; no model download is required."""
    source = collection.get(ids=[selected_id], include=["embeddings"])
    vectors = source.get("embeddings")
    if vectors is None or len(vectors) == 0:
        return []
    vector = vectors[0]
    vector = vector.tolist() if hasattr(vector, "tolist") else list(vector)
    found = collection.query(
        query_embeddings=[vector],
        n_results=min(collection.count(), max(limit + 1, 25)),
        include=["distances"],
    )
    ids = found["ids"][0]
    distances = found.get("distances")
    distances = distances[0] if distances is not None else [None] * len(ids)
    neighbors = []
    seen = {selected_id}
    for article_id, distance in zip(ids, distances):
        article_id = str(article_id)
        if article_id in seen:
            continue
        seen.add(article_id)
        neighbors.append((article_id, distance))
        if len(neighbors) == limit:
            break
    return neighbors


def _show_visual_similarity():
    st.subheader("Visual Similarity")
    st.caption(
        "Find related products using the stored image and multimodal vectors on EC2. "
        "This is a research sample of the catalog."
    )
    if not (IMAGE_DB / "chroma.sqlite3").is_file():
        st.warning("The image similarity database is not available on this server.")
        return
    try:
        client = _client()
        listed = client.list_collections()
        available = {
            item if isinstance(item, str) else item.name for item in listed
        } & MODELS.keys()
        names = [name for name in MODELS if name in available]
        if not names:
            st.warning("No image similarity collections are available.")
            return
        selected_model = st.selectbox(
            "Similarity model", names,
            format_func=lambda name: MODELS[name],
            help="These models are research alternatives; the dashboard does not claim one is best.",
        )
        collection = client.get_collection(selected_model)
        ids = _collection_ids(selected_model)
        if not ids:
            st.info("The selected image collection has no indexed products.")
            return
        st.caption(
            f"{len(ids):,} indexed products in this collection. "
            "Results are limited to this sample, and model distances are not comparable across models."
        )
        catalog = _catalog(ids)
        if catalog.empty:
            st.warning("No indexed article IDs matched the RDS product catalog.")
            return
        available_ids = [article_id for article_id in ids if article_id in catalog.index]
        if not available_ids:
            st.warning("No indexed products have catalog details in RDS.")
            return
        products = catalog.loc[available_ids]
        first, second, third = st.columns([1, 1, 2])
        with first:
            categories = sorted(products["product_type_name"].dropna().unique().tolist())
            category = st.selectbox("Category", ["All categories"] + categories)
        filtered = products if category == "All categories" else products[
            products["product_type_name"] == category
        ]
        with second:
            colors = sorted(filtered["colour_group_name"].dropna().unique().tolist())
            color = st.selectbox("Color", ["All colors"] + colors)
        if color != "All colors":
            filtered = filtered[filtered["colour_group_name"] == color]
        with third:
            search = st.text_input("Search indexed products", placeholder="Name or article ID")
        if search.strip():
            needle = search.strip()
            filtered = filtered[
                filtered["prod_name"].fillna("").str.contains(needle, case=False, regex=False)
                | filtered["article_id"].str.contains(needle, case=False, regex=False)
            ]
        if filtered.empty:
            st.info("No indexed products match these filters.")
            return
        choices = filtered.sort_values("prod_name", kind="stable").index.tolist()
        selected_id = st.selectbox(
            "Select an indexed product", choices,
            format_func=lambda article_id: (
                f"{_value(catalog.loc[article_id], 'prod_name')} · "
                f"{_value(catalog.loc[article_id], 'colour_group_name')} · {article_id}"
            ),
        )
        selected = catalog.loc[selected_id]
        st.subheader("Selected product")
        with st.container(border=True):
            image_col, detail_col = st.columns([1, 3], gap="large")
            with image_col:
                display_product_image(_image_key(selected))
            with detail_col:
                st.markdown(f"### {_value(selected, 'prod_name')}")
                st.caption(f"Article {selected_id} · Family {_value(selected, 'product_code')}")
                st.caption(
                    " · ".join(_value(selected, column) for column in
                               ("product_type_name", "colour_group_name", "graphical_appearance_name"))
                )
        limit = st.segmented_control(
            "Number of similar products", options=[3, 5, 10],
            default=5, key="visual_result_count",
        ) or 5
        neighbors = _neighbors(collection, selected_id, limit)
        st.subheader("Similar products")
        st.caption(
            "Ranked by Chroma vector distance within the selected image collection. "
            "Smaller distance means closer vectors; it is not purchase confidence."
        )
        if not neighbors:
            st.info("No neighboring indexed products were returned.")
            return
        shown = 0
        for article_id, distance in neighbors:
            if article_id not in catalog.index:
                continue
            shown += 1
            row = catalog.loc[article_id]
            with st.container(border=True):
                image_col, detail_col = st.columns([1, 3], gap="large")
                with image_col:
                    display_product_image(_image_key(row))
                with detail_col:
                    st.caption(f"Recommendation #{shown} · Article {article_id}")
                    st.markdown(f"### {_value(row, 'prod_name')}")
                    st.caption(
                        " · ".join(_value(row, column) for column in
                                   ("product_type_name", "colour_group_name", "graphical_appearance_name"))
                    )
                    if distance is not None:
                        st.metric("Vector distance", f"{float(distance):.3f}")
            if shown == limit:
                break
        if shown == 0:
            st.info("The neighboring article IDs are missing from the RDS product catalog.")
    except ImportError:
        st.error("The dashboard environment needs the Chroma package before live search can run.")
    except Exception as exc:
        st.error(f"Image similarity search could not be loaded: {exc}")


def _show_text_similarity():
    st.subheader("Text Similarity")
    st.caption(
        "Find products with similar catalog text and attributes using the vectors stored in Chroma on EC2. "
        "The full-catalog model and the two research-sample models have different coverage."
    )
    if not (TEXT_DB / "chroma.sqlite3").is_file():
        st.warning("The text similarity database is not available on this server.")
        return
    try:
        client = _text_client()
        available = {
            item if isinstance(item, str) else item.name for item in client.list_collections()
        }
        models = [name for name in TEXT_MODELS if name in available]
        if not models:
            st.warning("No text similarity collections are available.")
            return
        selected_model = st.selectbox(
            "Text model", models, format_func=lambda name: TEXT_MODELS[name],
            key="text_model",
        )
        collection = client.get_collection(selected_model)
        count = collection.count()
        full_catalog = selected_model == "hm_similarity_b_full_v1"
        st.caption(
            f"{count:,} indexed products in this collection. "
            "Vector distances are meaningful only within the selected model."
        )

        if full_catalog:
            search = st.text_input(
                "Search the catalog by product name or article ID",
                value="0108775015", key="full_text_search",
                help="Searches catalog names and article IDs; up to 50 matches are shown.",
            )
            catalog = _search_catalog(search)
            if catalog.empty:
                st.info("Enter a product name or article ID that appears in the catalog.")
                return
            indexed = set(collection.get(ids=catalog.index.tolist(), include=[])["ids"])
            catalog = catalog.loc[[article_id for article_id in catalog.index if article_id in indexed]]
            st.caption("Showing up to 50 catalog matches. Refine the search to find another product.")
        else:
            ids = _collection_ids(selected_model, kind="text")
            catalog = _catalog(ids)
            search = st.text_input(
                "Search indexed products by name or article ID",
                key="sample_text_search",
            ).strip()
            if search and not catalog.empty:
                catalog = catalog[
                    catalog["prod_name"].fillna("").str.contains(search, case=False, regex=False)
                    | catalog["article_id"].str.contains(search, case=False, regex=False)
                ]
        if catalog.empty:
            st.info("No indexed products match that search. Try a different name or article ID.")
            return

        choices = catalog.sort_values("prod_name", kind="stable").index.tolist()
        selected_id = st.selectbox(
            "Select a product", choices,
            format_func=lambda article_id: (
                f"{_value(catalog.loc[article_id], 'prod_name')} · "
                f"{_value(catalog.loc[article_id], 'colour_group_name')} · {article_id}"
            ),
            key="text_product",
        )
        selected = catalog.loc[selected_id]
        st.subheader("Selected product")
        with st.container(border=True):
            image_col, detail_col = st.columns([1, 3], gap="large")
            with image_col:
                display_product_image(_image_key(selected))
            with detail_col:
                st.markdown(f"### {_value(selected, 'prod_name')}")
                st.caption(f"Article {selected_id} · Family {_value(selected, 'product_code')}")
                st.caption(
                    " · ".join(_value(selected, column) for column in
                               ("product_type_name", "colour_group_name", "graphical_appearance_name"))
                )

        limit = st.segmented_control(
            "Number of similar products", options=[3, 5, 10],
            default=5, key="text_result_count",
        ) or 5
        neighbors = _neighbors(collection, selected_id, limit)
        st.subheader("Similar products")
        st.caption(
            "Ranked by Chroma vector distance in the selected text collection. "
            "Smaller distance means closer vectors; it is not purchase confidence."
        )
        if not neighbors:
            st.info("No neighboring indexed products were returned.")
            return
        details = _catalog(tuple(article_id for article_id, _ in neighbors))
        shown = 0
        for article_id, distance in neighbors:
            if details.empty or article_id not in details.index:
                continue
            shown += 1
            row = details.loc[article_id]
            with st.container(border=True):
                image_col, detail_col = st.columns([1, 3], gap="large")
                with image_col:
                    display_product_image(_image_key(row))
                with detail_col:
                    st.caption(f"Recommendation #{shown} · Article {article_id}")
                    st.markdown(f"### {_value(row, 'prod_name')}")
                    st.caption(
                        " · ".join(_value(row, column) for column in
                                   ("product_type_name", "colour_group_name", "graphical_appearance_name"))
                    )
                    if distance is not None:
                        st.metric("Vector distance", f"{float(distance):.3f}")
            if shown == limit:
                break
        if not shown:
            st.info("The neighboring article IDs are missing from the RDS product catalog.")
    except ImportError:
        st.error("The dashboard environment needs the Chroma package before live search can run.")
    except Exception as exc:
        st.error(f"Text similarity search could not be loaded: {exc}")


def show_similarity():
    st.header("Product Similarity")
    kind = st.segmented_control(
        "Similarity type", ["Text similarity", "Visual similarity"],
        default="Visual similarity", key="similarity_type",
    ) or "Visual similarity"
    if kind == "Text similarity":
        _show_text_similarity()
    else:
        _show_visual_similarity()
