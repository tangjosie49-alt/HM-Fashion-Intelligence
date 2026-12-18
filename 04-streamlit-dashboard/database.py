import streamlit as st


def get_connection():
    return st.connection("mysql", type="sql")


def query_data(sql, params=None, ttl=300):

    conn = get_connection()

    return conn.query(
        sql,
        params=params,
        ttl=ttl
    )
