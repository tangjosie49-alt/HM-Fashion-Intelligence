import streamlit as st

from database import query_data
from image_utils import display_product_image

st.set_page_config(
    page_title="Product Image Test",
    layout="wide"
)

st.title("RDS + S3 Integration Test")

products = query_data("""
    SELECT
        article_id,
        prod_name,
        product_type_name,
        colour_group_name,
        s3_key
    FROM articles
    WHERE image_exists = 1
    ORDER BY article_id
    LIMIT 5
""", ttl=0)

cols = st.columns(5)

for col, (_, row) in zip(cols, products.iterrows()):

    with col:

        display_product_image(row["s3_key"])

        st.markdown(f"**{row['prod_name']}**")

        st.caption(row["article_id"])
        st.caption(row["product_type_name"])
        st.caption(row["colour_group_name"])
