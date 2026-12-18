
import streamlit as st

from copurchase import show_copurchase

st.set_page_config(
    page_title="H&M Fashion Intelligence",
    page_icon="🛍️",
    layout="wide"
)

st.markdown("""
<style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    div[data-testid="stMetricValue"] {
        font-size: 1.7rem;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
# H&M Fashion Intelligence
""")

st.caption(
    "Data-driven fashion recommendations "
    "and retail trend analytics"
)

st.sidebar.title("H&M Analytics")

page = st.sidebar.radio(
    "Navigation",
    [
        "Co-purchase Recommendations",
        "Visual Similarity",
        "Fashion Trends"
    ]
)

st.sidebar.divider()

st.sidebar.caption("ISOM 671 | Big Data Final Project")

if page == "Co-purchase Recommendations":

    show_copurchase()

elif page == "Visual Similarity":

    st.header("Visual Similarity")
    st.info("ChromaDB integration coming soon.")

elif page == "Fashion Trends":

    st.header("Fashion Trends")
    st.info("Trend analysis coming soon.")

