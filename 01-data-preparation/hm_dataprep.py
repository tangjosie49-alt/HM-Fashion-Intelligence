"""
Reads the raw CSVs, cleans the values in place, and writes each cleaned file to another bucket:

s3://msba-team2-hmf/raw/articles/<file>.csv      -> s3://msba-team2-data/<file>.csv
s3://msba-team2-hmf/raw/customers/<file>.csv     -> s3://msba-team2-data/<file>.csv
s3://msba-team2-hmf/raw/transactions/<file>.csv  -> s3://msba-team2-data/<file>.csv

Run:  spark-submit --master yarn hm_dataprep_clean.py

Checkpoints are recorded in S3 bucket. Only source raw files that arrived since the last run are processed.
To redo everything, delete s3://msba-team2-hmf/checkpoints_clean/ (and the output files).
"""

import os
import re
from urllib.parse import unquote

import boto3
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType

spark = SparkSession.builder.appName("HM_Data_Cleaning_Incremental").getOrCreate()

SRC_BUCKET = "msba-team2-hmf"
RAW = "s3://" + SRC_BUCKET + "/raw/"
CHECKPOINTS = "s3://" + SRC_BUCKET + "/checkpoints_clean/"

OUT_BUCKET = "msba-team2-data"
OUT_PREFIX = ""                             # bucket root
TMP_PREFIX = "_tmp"                        # scratch space, emptied after each file

s3 = boto3.client("s3")
SRC_COL = "_src_file"                      # helper column, dropped before writing


def string_schema(columns):
    return StructType([StructField(c, StringType(), True) for c in columns])


ARTICLES_COLS = [
    "article_id", "product_code", "prod_name", "product_type_no",
    "product_type_name", "product_group_name", "graphical_appearance_no",
    "graphical_appearance_name", "colour_group_code", "colour_group_name",
    "perceived_colour_value_id", "perceived_colour_value_name",
    "perceived_colour_master_id", "perceived_colour_master_name",
    "department_no", "department_name", "index_code", "index_name",
    "index_group_no", "index_group_name", "section_no", "section_name",
    "garment_group_no", "garment_group_name", "detail_desc",
]
CUSTOMERS_COLS = ["customer_id", "FN", "Active", "club_member_status",
                  "fashion_news_frequency", "age", "postal_code"]
TRANSACTIONS_COLS = ["t_dat", "customer_id", "article_id", "price", "sales_channel_id"]


# ---------------------------------------------------------------------------
# Cleaning: keep column in all strings to avoid data type casting error
# ---------------------------------------------------------------------------
def trim_all(df):
    return df.select([F.trim(F.col(c)).alias(c) for c in df.columns])


def blank_to_null(df):
    return df.select([
        F.when(F.col(c) == "", F.lit(None)).otherwise(F.col(c)).alias(c)
        for c in df.columns
    ])


def clean_articles(df):
    df = trim_all(df)
    df = df.withColumn("article_id", F.lpad(F.col("article_id"), 10, "0"))
    df = df.filter(F.col("article_id").rlike("^[0-9]{10}$"))
    df = df.dropDuplicates(["article_id"])
    df = blank_to_null(df)
    return df.fillna({"detail_desc": ""})              # missing description -> empty text


def clean_customers(df):
    df = trim_all(df)
    df = df.filter(F.col("customer_id").isNotNull() & (F.col("customer_id") != ""))
    df = df.dropDuplicates(["customer_id"])
    df = blank_to_null(df)
    # age must be a whole number between 0 and 120, otherwise empty
    age = F.col("age").cast("int")
    df = df.withColumn(
        "age", F.when((age >= 0) & (age <= 120), age.cast("string")).otherwise(F.lit(None))
    )
    # FN / Active are 1.0 flags; blank means "no"
    return df.fillna({"FN": "0.0", "Active": "0.0"})


def clean_transactions(df):
    df = trim_all(df)
    df = df.withColumn("article_id", F.lpad(F.col("article_id"), 10, "0"))
    date_ok = F.to_date(F.col("t_dat"), "yyyy-MM-dd")
    df = df.filter(
        F.col("article_id").rlike("^[0-9]{10}$")
        & F.col("customer_id").isNotNull() & (F.col("customer_id") != "")
        & date_ok.isNotNull()
    )
    df = df.withColumn("t_dat", F.date_format(date_ok, "yyyy-MM-dd"))
    price = F.col("price").cast("double")
    df = df.withColumn("price", F.when(price > 0, F.col("price")).otherwise(F.lit(None)))
    df = df.withColumn(
        "sales_channel_id",
        F.when(F.col("sales_channel_id").isin("1", "2"), F.col("sales_channel_id"))
         .otherwise(F.lit(None)),
    )
    return blank_to_null(df)


# ---------------------------------------------------------------------------
# Writing: one cleaned CSV per source file in the other bucket
# Need to enhance performance by splitting multi-part files
# ---------------------------------------------------------------------------
def write_single_csv(df, file_name, batch_id):
    tmp = "%s/%s_%s/" % (TMP_PREFIX, batch_id, file_name)
    (df.coalesce(1).write.mode("overwrite").option("header", True)
       .csv("s3://%s/%s" % (OUT_BUCKET, tmp)))

    part = None
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=OUT_BUCKET, Prefix=tmp):
        for obj in page.get("Contents", []):
            if os.path.basename(obj["Key"]).startswith("part-"):
                part = obj["Key"]
    if part is None:
        raise RuntimeError("No part file found under s3://%s/%s" % (OUT_BUCKET, tmp))
    # s3.copy() does a multipart copy, so it works above 5 GB (copy_object is capped at 5 GB)
    s3.copy(CopySource={"Bucket": OUT_BUCKET, "Key": part},
            Bucket=OUT_BUCKET, Key=OUT_PREFIX + file_name)
    print("Saved s3://%s/%s" % (OUT_BUCKET, OUT_PREFIX + file_name))

    # remove scratch files (part file, _SUCCESS, markers)
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=OUT_BUCKET, Prefix=tmp):
        objs = [{"Key": o["Key"]} for o in page.get("Contents", [])]
        if objs:
            s3.delete_objects(Bucket=OUT_BUCKET, Delete={"Objects": objs})


def original_name(src):
    """customers_20261203185432033.csv -> customers.csv (drops the _<digits> suffix)."""
    return re.sub(r"_\d{8,}(?=\.csv$)", "", os.path.basename(unquote(src)), flags=re.I)


def make_batch_fn(columns, clean_fn):
    def process(batch_df, batch_id):
        batch_df.cache()
        sources = [r[SRC_COL] for r in batch_df.select(SRC_COL).distinct().collect()]
        # Group input files by output name (timestamp suffix removed), so files that
        # map to the same name are cleaned together and written as one file.
        targets = {}
        for src in sources:
            targets.setdefault(original_name(src), []).append(src)
        for file_name, srcs in targets.items():
            df = batch_df.filter(F.col(SRC_COL).isin(srcs)).select(columns)
            before = df.count()
            cleaned = clean_fn(df).select(columns)      # same columns, same order
            cleaned.cache()
            after = cleaned.count()
            print("%s: %d rows in, %d rows out" % (file_name, before, after))
            write_single_csv(cleaned, file_name, batch_id)
            cleaned.unpersist()
        batch_df.unpersist()
    return process


def run_incremental(name, columns, clean_fn):
    print("##### Incremental run:", name)
    query = (
        spark.readStream
        .schema(string_schema(columns))
        .option("header", True)
        .option("multiLine", True)             # article descriptions may contain line breaks
        .option("escape", '"')
        .csv(RAW + name + "/")
        .withColumn(SRC_COL, F.input_file_name())
        .writeStream
        .foreachBatch(make_batch_fn(columns, clean_fn))
        .option("checkpointLocation", CHECKPOINTS + name + "/")
        .trigger(availableNow=True)
        .start()
    )
    query.awaitTermination()


run_incremental("articles", ARTICLES_COLS, clean_articles)
run_incremental("customers", CUSTOMERS_COLS, clean_customers)
run_incremental("transactions", TRANSACTIONS_COLS, clean_transactions)
