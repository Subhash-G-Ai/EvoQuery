---
title: EvoQuery
sdk: docker
app_port: 7860
---

# EvoQuery

A natural-language-to-SQL analytics application built with Sentence-BERT, FAISS, Qwen2.5-Coder, SQLGlot, DuckDB and Streamlit.

## Features

- Natural-language questions over the Olist Brazilian e-commerce dataset.
- Semantic metric retrieval and intent-based reranking.
- Clarification for ambiguous sales definitions.
- SQL planning, local Qwen SQL generation, SQLGlot read-only validation and DuckDB execution.
- Two-period comparisons with absolute/percentage change and automatic charts.
- Chat-style Streamlit interface.

## Dataset setup

The app downloads and extracts one file named `olist_dataset.zip` from a public Hugging Face Dataset repository on first startup. The ZIP must contain the nine original Olist CSV files at its root (or in a single containing folder).

Create a public Dataset repository, upload `olist_dataset.zip` and its dataset-card `README.md`, then set this Space Variable:

- `EVOQUERY_DATASET_REPO` = `your-username/your-olist-dataset-repo`

No access token is needed for a public dataset repository. Keep any private tokens in Space Secrets, never in GitHub.

**Dataset licence:** the supplied dataset card identifies CC BY-NC-SA 4.0. Preserve attribution and comply with the non-commercial and share-alike conditions. This project is intended as a non-commercial educational demo. Review the original source and licence before redistribution or other use: https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce

## Run locally

```bash
python -m venv .venv
# Activate the environment, then:
pip install -r requirements.txt
# Set EVOQUERY_DATASET_ARCHIVE to the local path of olist_dataset.zip, or extract its CSVs into data/
streamlit run app.py
```

## Deploy

Use a Docker Space (the built-in Streamlit Space SDK is deprecated). Upload the app source files to a public GitHub repository and create a public Docker Space. Configure `EVOQUERY_DATASET_REPO` in Space Variables. The first startup downloads the dataset and both model families.

The Qwen2.5-Coder 1.5B model runs locally in the Space. CPU inference may be slow. The app needs substantially more RAM than lightweight Streamlit demos; check current hosting hardware, plan requirements, disk, and billing before deploying. Hugging Face currently lists CPU Basic at 2 vCPU/16 GB RAM, but Docker Spaces on CPU Basic require an eligible paid subscription. A public URL does not guarantee uptime, fast responses, or unlimited concurrent use.

## Safety and limitations

- SQL validation permits read-only SELECT/WITH queries and applies a default row limit.
- This is a fixed-schema Olist demo, not a general database connector.
- Date comparisons use `orders.order_purchase_timestamp`.
- Test the full app on the selected host before sharing its URL.
