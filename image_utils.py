
import boto3
import streamlit as st

from botocore.exceptions import ClientError

IMAGE_BUCKET = "mbd-hm-images"


@st.cache_resource
def get_s3_client():
    return boto3.client("s3")


@st.cache_data(ttl=3600, max_entries=500)
def get_product_image(s3_key):

    if not s3_key:
        return None

    try:
        response = get_s3_client().get_object(
            Bucket=IMAGE_BUCKET,
            Key=s3_key
        )

        with response["Body"] as body:
            return body.read()

    except ClientError as e:

        error_code = e.response["Error"]["Code"]

        if error_code in ("NoSuchKey", "404"):
            return None

        raise


def display_product_image(s3_key):

    try:
        image = get_product_image(s3_key)

        if image:
            st.image(
                image,
                # Streamlit can measure nested bordered cards as tiny during
                # rendering. A fixed requested width is capped by the parent
                # column, so it also fits the selected-product area.
                width=600
            )
        else:
            st.info("Image unavailable")

    except ClientError:
        st.warning("Unable to retrieve image")
