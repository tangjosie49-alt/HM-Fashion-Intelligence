# ISOM 671 Final Project - Person 2: Trends and Co-purchase
# Ayushi Chowksey
# Builds the files the dashboard needs:
# top_articles.csv, monthly_category_trends.csv, top_articles_by_month.csv,
# monthly_color_trends.csv, monthly_pattern_trends.csv, monthly_channel_trends.csv,
# copurchase_recommendations.csv
# Run on EMR with: spark-submit --master yarn person2_trends_copurchase.py

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window

spark = SparkSession.builder \
    .appName("Person2_Trends_Copurchase") \
    .getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

# File locations. Change these to the August sample files to test locally.
articles_path = "s3://msba-team2-data/articles.csv"
transactions_path = "s3://msba-team2-data/transactions_train.csv"
output_folder = "/home/hadoop/"

# Read article_id as a string so the leading zero is kept
articles = spark.read.option("header", True).csv(articles_path)
transactions = spark.read.option("header", True).csv(transactions_path)

# Each row is one item bought, so buying 2 of the same shirt is 2 rows
print("Transaction rows:", transactions.count())
transactions.agg(F.min("t_dat").alias("first_date"),
                 F.max("t_dat").alias("last_date")).show()

# Fix the product type names that are spelled two ways
articles = articles.withColumn(
    "product_type_name",
    F.when(F.col("product_type_name") == "Dog wear", "Dog Wear")
     .when(F.col("product_type_name") == "Earring", "Earrings")
     .when(F.col("product_type_name") == "Flat shoe", "Flat shoes")
     .otherwise(F.col("product_type_name"))
)


# 1. Top articles: most purchased products overall

article_counts = transactions.groupBy("article_id") \
    .agg(F.count("*").alias("purchase_count"))

rank_window = Window.orderBy(F.desc("purchase_count"), F.asc("article_id"))

top_articles = article_counts \
    .withColumn("rank", F.row_number().over(rank_window)) \
    .filter(F.col("rank") <= 1000) \
    .select("article_id", "rank", "purchase_count")

top_articles.show(10)
top_articles.toPandas().to_csv(output_folder + "top_articles.csv", index=False)


# 2. Monthly category trends: purchases per product type per month
# Share = this category's purchases divided by all purchases that month,
# so we can see how the product mix changes with the seasons

transactions.join(articles.select("article_id", "product_type_name", "colour_group_name",
                                  "graphical_appearance_name"), "article_id", "left") \
    .createOrReplaceTempView("sales_v")

monthly_category_trends = spark.sql("""
    SELECT month, category, purchase_count,
           ROUND(purchase_count / SUM(purchase_count) OVER (PARTITION BY month), 4) AS purchase_share
    FROM (
        SELECT date_format(t_dat, 'yyyy-MM') AS month,
               product_type_name AS category,
               COUNT(*) AS purchase_count
        FROM sales_v
        GROUP BY date_format(t_dat, 'yyyy-MM'), product_type_name
    ) t
    ORDER BY month, purchase_count DESC
""")

monthly_category_trends.show(10)
monthly_category_trends.toPandas().to_csv(output_folder + "monthly_category_trends.csv", index=False)


# 3. Top products per month, so the dashboard can show best sellers for a season
# ROW_NUMBER restarts at 1 for each month, then we keep the top 50

top_articles_by_month = spark.sql("""
    SELECT month, article_id, rank, purchase_count
    FROM (
        SELECT month, article_id, purchase_count,
               ROW_NUMBER() OVER (PARTITION BY month ORDER BY purchase_count DESC, article_id) AS rank
        FROM (
            SELECT date_format(t_dat, 'yyyy-MM') AS month, article_id, COUNT(*) AS purchase_count
            FROM sales_v
            GROUP BY date_format(t_dat, 'yyyy-MM'), article_id
        ) a
    ) b
    WHERE rank <= 50
    ORDER BY month, rank
""")

top_articles_by_month.show(10)
top_articles_by_month.toPandas().to_csv(output_folder + "top_articles_by_month.csv", index=False)


# 4. Monthly trends for colors, patterns and sales channels
# Same count and share logic as the category trends, just grouped by a different column
# Colors like Other Orange and Orange stay separate, as the team agreed
# sales_channel_id is 1 or 2 in the data, H&M does not label which is store and which is online

monthly_color_trends = spark.sql("""
    SELECT month, colour_group_name AS color, purchase_count,
           ROUND(purchase_count / SUM(purchase_count) OVER (PARTITION BY month), 4) AS purchase_share
    FROM (
        SELECT date_format(t_dat, 'yyyy-MM') AS month, colour_group_name, COUNT(*) AS purchase_count
        FROM sales_v
        GROUP BY date_format(t_dat, 'yyyy-MM'), colour_group_name
    ) t
    ORDER BY month, purchase_count DESC
""")
monthly_color_trends.toPandas().to_csv(output_folder + "monthly_color_trends.csv", index=False)

monthly_pattern_trends = spark.sql("""
    SELECT month, graphical_appearance_name AS pattern, purchase_count,
           ROUND(purchase_count / SUM(purchase_count) OVER (PARTITION BY month), 4) AS purchase_share
    FROM (
        SELECT date_format(t_dat, 'yyyy-MM') AS month, graphical_appearance_name, COUNT(*) AS purchase_count
        FROM sales_v
        GROUP BY date_format(t_dat, 'yyyy-MM'), graphical_appearance_name
    ) t
    ORDER BY month, purchase_count DESC
""")
monthly_pattern_trends.toPandas().to_csv(output_folder + "monthly_pattern_trends.csv", index=False)

monthly_channel_trends = spark.sql("""
    SELECT month, sales_channel_id, purchase_count,
           ROUND(purchase_count / SUM(purchase_count) OVER (PARTITION BY month), 4) AS purchase_share
    FROM (
        SELECT date_format(t_dat, 'yyyy-MM') AS month, sales_channel_id, COUNT(*) AS purchase_count
        FROM sales_v
        GROUP BY date_format(t_dat, 'yyyy-MM'), sales_channel_id
    ) t
    ORDER BY month, sales_channel_id
""")
monthly_channel_trends.show(10)
monthly_channel_trends.toPandas().to_csv(output_folder + "monthly_channel_trends.csv", index=False)


# 5. Co-purchase recommendations
# There is no order ID, so a basket is the same customer, same day, same channel.
# collect_set keeps each article once per basket.

baskets = transactions \
    .select("customer_id", "t_dat", "sales_channel_id", "article_id") \
    .dropDuplicates() \
    .groupBy("customer_id", "t_dat", "sales_channel_id") \
    .agg(F.collect_set("article_id").alias("items")) \
    .withColumn("basket_size", F.size("items"))

# Leave out the very large baskets because they create too many pairs
baskets = baskets.filter(F.col("basket_size") <= 20)
total_baskets = baskets.count()
print("Baskets used:", total_baskets)

# How many baskets each article shows up in
item_baskets = baskets.select(F.explode("items").alias("article_id")) \
    .groupBy("article_id") \
    .agg(F.count("*").alias("item_baskets"))

# Every pair of different articles in the same basket, counted once per basket
pairs = baskets.filter(F.col("basket_size") >= 2) \
    .select("items", F.explode("items").alias("article_a")) \
    .select("article_a", F.explode("items").alias("article_b")) \
    .filter(F.col("article_a") < F.col("article_b")) \
    .groupBy("article_a", "article_b") \
    .agg(F.count("*").alias("copurchase_count"))

# Keep pairs with enough history to trust
# lift above 1 means they are bought together more often than by chance
a_counts = item_baskets.select(F.col("article_id").alias("article_a"), F.col("item_baskets").alias("baskets_a"))
b_counts = item_baskets.select(F.col("article_id").alias("article_b"), F.col("item_baskets").alias("baskets_b"))

good_pairs = pairs.filter(F.col("copurchase_count") >= 20) \
    .join(a_counts, "article_a") \
    .join(b_counts, "article_b") \
    .filter((F.col("baskets_a") >= 50) & (F.col("baskets_b") >= 50)) \
    .withColumn("lift", F.col("copurchase_count") * total_baskets / (F.col("baskets_a") * F.col("baskets_b"))) \
    .filter(F.col("lift") > 1)

# Turn each pair into two recommendations, A to B and B to A
# score is the confidence: the share of baskets with the source article that also had the other one
a_to_b = good_pairs.select(
    F.col("article_a").alias("source_article_id"),
    F.col("article_b").alias("recommended_article_id"),
    "copurchase_count",
    (F.col("copurchase_count") / F.col("baskets_a")).alias("score"),
    "lift")

b_to_a = good_pairs.select(
    F.col("article_b").alias("source_article_id"),
    F.col("article_a").alias("recommended_article_id"),
    "copurchase_count",
    (F.col("copurchase_count") / F.col("baskets_b")).alias("score"),
    "lift")

rec_window = Window.partitionBy("source_article_id") \
    .orderBy(F.desc("score"), F.desc("copurchase_count"))

copurchase_recommendations = a_to_b.unionByName(b_to_a) \
    .withColumn("rank", F.row_number().over(rec_window)) \
    .filter(F.col("rank") <= 5) \
    .select("source_article_id", "recommended_article_id", "rank", "copurchase_count",
            F.round("score", 4).alias("score"), F.round("lift", 2).alias("lift")) \
    .orderBy("source_article_id", "rank")

print("Articles with recommendations:", copurchase_recommendations.select("source_article_id").distinct().count())
copurchase_recommendations.show(10)
copurchase_recommendations.toPandas().to_csv(output_folder + "copurchase_recommendations.csv", index=False)

spark.stop()
