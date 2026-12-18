# H&M Data Preparation: How to Run

## Overview

The pipeline has two stages:

1. Upload the raw H&M files from your local PC to S3.
2. Run `hm_dataprep.py` on an AWS EMR cluster. It cleans the raw CSVs with Spark Structured Streaming and writes one cleaned CSV per source file.

### Buckets used

| Location | Purpose |
|---|---|
| `s3://msba-team2-hmf/raw/` | Raw input (`articles/`, `customers/`, `transactions/`) |
| `s3://msba-team2-hmf/images/` | Product images |
| `s3://msba-team2-hmf/checkpoints_clean/` | Incremental-processing checkpoints |
| `s3://msba-team2-data/` | Cleaned output (bucket root) |
| `s3://msba-team2-data/_tmp/` | Scratch space, emptied after each file |

### Prerequisites

- AWS CLI installed and configured (`aws configure`) on your local PC.
- Access to the EMR cluster (SSH / VS Code Remote-SSH), with Python 3 and Spark.
- IAM permissions to read and write the buckets above.
- Local files in the working folder: `.\images`, `articles.csv`, `customers.csv`, `transactions_train.csv`.

---

## Step 1: Upload raw files to S3

**Where:** PowerShell on your local PC, from the folder containing the data files.

```powershell
aws configure set default.s3.preferred_transfer_client classic
aws configure set default.s3.max_concurrent_requests 50
aws configure set default.s3.max_queue_size 10000

aws s3 sync ".\images" s3://msba-team2-hmf/images/ --only-show-errors
aws s3 cp ".\articles.csv" s3://msba-team2-hmf/raw/articles/
aws s3 cp ".\customers.csv" s3://msba-team2-hmf/raw/customers/
aws s3 cp ".\transactions_train.csv" s3://msba-team2-hmf/raw/transactions/
```

**Incremental loads:** to add new data later, upload new files under a different name (e.g. `customers_20261203185432033.csv`) into the same `raw/` folder. The script strips the trailing `_<digits>` timestamp when naming its output, so that file is written as `customers.csv`.

---

## Step 2: One-time EMR setup

**Where:** EMR master node (Remote-SSH terminal). Copy `hm_dataprep.py` to the node first.

```bash
python3 -m venv .venv
source .venv/bin/activate
# pip install boto3

# Reduce Spark log noise (errors only)
sudo cp /etc/spark/conf/log4j2.properties.template /etc/spark/conf/log4j2.properties
sudo sed -i 's/rootLogger.level = info/rootLogger.level = error/g' /etc/spark/conf/log4j2.properties
```

On later sessions you only need to re-activate the environment:

```bash
source .venv/bin/activate
```

---

## Step 3 (optional): Reset checkpoints to reprocess everything

> **WARNING:** run this **only** if you want to re-process **all** raw files from scratch. It deletes the incremental checkpoints. Skip it for normal incremental runs.

```bash
aws s3 rm s3://msba-team2-hmf/checkpoints_clean/ --recursive
```

Existing output files in `s3://msba-team2-data/` are overwritten on the next run.

---

## Step 4: Run the data preparation

**Where:** EMR master node, with the virtual environment activated.

```bash
spark-submit --master yarn hm_dataprep.py
```

**What it does**

- Processes articles, customers, then transactions (in that order).
- Only raw files that arrived since the last run are processed (tracked by the checkpoints in `s3://msba-team2-hmf/checkpoints_clean/`).
- Cleans each dataset: trims values, pads `article_id` to 10 digits, removes duplicates and invalid rows, turns blanks into nulls, and validates age, price, date and sales channel.
- Writes **one** cleaned CSV per source file, with the same name, to `s3://msba-team2-data/` (`articles.csv`, `customers.csv`, `transactions_train.csv`; names follow the raw files).
- Prints `<file>: N rows in, M rows out` and `Saved s3://...` for each file.

---

## Step 5: Verify the output

```bash
aws s3 ls s3://msba-team2-data/
```

Check the row counts printed by the job against your expectations.

---

## Notes

- Running again with no new raw files does nothing (nothing new to process).
- Single-file output (`coalesce(1)`) is slow for the large transactions file. Splitting into multi-part files is a known improvement (see the comment in the script).
- If a run fails midway, fix the cause and re-run; unfinished batches are retried from the checkpoint.
