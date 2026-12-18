
import streamlit as st

from overview import show_overview
from copurchase import show_copurchase
from similarity import show_similarity
from trends import show_trends
from hybrid import show_hybrid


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

st.title("H&M Fashion Intelligence")

st.caption(
    "Data-driven fashion recommendations "
    "and retail trend analytics"
)

st.sidebar.title("H&M Analytics")

pages = {
    "Project Overview": show_overview,
    "Co-purchase Recommendations": show_copurchase,
    "Product Similarity": show_similarity,
    "Fashion Trends": show_trends,
    "Hybrid Intelligence": show_hybrid
}

page = st.sidebar.radio(
    "Navigation",
    list(pages.keys())
)

st.sidebar.divider()

st.sidebar.markdown("**Data Infrastructure**")
st.sidebar.caption("AWS EC2 · Application")
st.sidebar.caption("AWS RDS · Structured analytics")
st.sidebar.caption("Amazon S3 · Product images")
st.sidebar.caption("ChromaDB · Integration pending")

st.sidebar.divider()
st.sidebar.caption("ISOM 671 | Big Data Final Project")

pages[page]()

