
import io
import boto3
import pandas as pd

try:
    import tomllib
except ImportError:
    import tomli as tomllib

from botocore import UNSIGNED
from botocore.config import Config
from botocore.exceptions import ClientError

from sqlalchemy import create_engine, URL
from sqlalchemy.types import VARCHAR, Text, Integer

# ==========================================
# 1. RDS connection
# ==========================================

with open(".streamlit/secrets.toml", "rb") as f:
    config = tomllib.load(f)["connections"]["mysql"]

url = URL.create(
    "mysql+pymysql",
    username=config["username"],
    password=config["password"],
    host=config["host"],
    port=int(config["port"]),
    database=config["database"]
)

engine = create_engine(url, pool_pre_ping=True)

# ==========================================
# 2. Read data directly from S3
# ==========================================

s3 = boto3.client("s3")

def read_s3_csv(bucket, key, dtype=None,
                public_fallback=False):

    try:
        response = s3.get_object(
            Bucket=bucket,
            Key=key
        )

    except ClientError as e:

        if (
            not public_fallback
            or e.response["Error"]["Code"]
            not in ("AccessDenied", "403")
        ):
            raise

        public_s3 = boto3.client(
            "s3",
            config=Config(signature_version=UNSIGNED)
        )

        response = public_s3.get_object(
            Bucket=bucket,
            Key=key
        )

    with response["Body"] as body:
        return pd.read_csv(
            io.BytesIO(body.read()),
            dtype=dtype
        )


articles = read_s3_csv(
    "msba-team2-data",
    "articles.csv",
    dtype={
        "article_id": str,
        "product_code": str
    },
    public_fallback=True
)

manifest = read_s3_csv(
    "mbd-hm-images",
    "image_manifest.csv",
    dtype={"article_id": str}
)

print("Catalog rows:", len(articles))
print("Manifest rows:", len(manifest))

# ==========================================
# 3. Validate article IDs
# ==========================================

for df in [articles, manifest]:

    df["article_id"] = (
        df["article_id"].str.strip().str.zfill(10)
    )

    assert df["article_id"].notna().all()
    assert df["article_id"].str.fullmatch(
        r"\d{10}"
    ).all()

    assert df["article_id"].is_unique, \
        "Duplicate article IDs found"

# ==========================================
# 4. Select product attributes
# ==========================================

columns = [
    "article_id",
    "product_code",
    "prod_name",
    "product_type_name",
    "product_group_name",
    "graphical_appearance_name",
    "colour_group_name",
    "department_name",
    "index_name",
    "section_name",
    "garment_group_name",
    "detail_desc"
]

articles = articles[columns].copy()

# ==========================================
# 5. Merge image information
# ==========================================

catalog = articles.merge(
    manifest[
        ["article_id", "s3_key", "image_exists"]
    ],
    on="article_id",
    how="left",
    validate="one_to_one"
)

catalog["image_exists"] = (
    catalog["image_exists"]
    .fillna(0)
    .astype(int)
)

assert catalog["image_exists"].isin([0, 1]).all()

catalog.loc[
    catalog["image_exists"] == 0,
    "s3_key"
] = None

assert catalog.loc[
    catalog["image_exists"] == 1,
    "s3_key"
].notna().all()

assert len(catalog) == len(articles)

print("\nMerged catalog rows:", len(catalog))

print(
    "Articles with images:",
    catalog["image_exists"].sum()
)

print(
    "Articles without images:",
    (catalog["image_exists"] == 0).sum()
)

print(
    "Image coverage:",
    f"{catalog['image_exists'].mean():.2%}"
)

# ==========================================
# 6. Define MySQL data types
# ==========================================

sql_types = {
    "article_id": VARCHAR(10),
    "product_code": VARCHAR(20),
    "prod_name": VARCHAR(255),
    "product_type_name": VARCHAR(100),
    "product_group_name": VARCHAR(100),
    "graphical_appearance_name": VARCHAR(100),
    "colour_group_name": VARCHAR(100),
    "department_name": VARCHAR(100),
    "index_name": VARCHAR(100),
    "section_name": VARCHAR(100),
    "garment_group_name": VARCHAR(100),
    "detail_desc": Text(),
    "s3_key": VARCHAR(255),
    "image_exists": Integer()
}

# ==========================================
# 7. Load merged catalog into RDS
# ==========================================

catalog.to_sql(
    name="articles",
    con=engine,
    if_exists="fail",
    index=False,
    dtype=sql_types,
    chunksize=1000,
    method="multi"
)

# ==========================================
# 8. Add primary key and indexes
# ==========================================

with engine.begin() as conn:

    conn.exec_driver_sql("""
        ALTER TABLE articles
        ADD PRIMARY KEY (article_id)
    """)

    conn.exec_driver_sql("""
        CREATE INDEX idx_product_type
        ON articles(product_type_name)
    """)

    conn.exec_driver_sql("""
        CREATE INDEX idx_product_name
        ON articles(prod_name)
    """)

    target_count = conn.exec_driver_sql("""
        SELECT COUNT(*) FROM articles
    """).scalar()

    assert target_count == len(catalog)

print("\nRDS article count:", target_count)
print("Catalog successfully loaded into RDS.")

engine.dispose()
