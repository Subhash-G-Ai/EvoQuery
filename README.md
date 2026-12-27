# EvoQuery

A natural-language-to-SQL analytics application built with Sentence-BERT, FAISS, a locally hosted quantized Qwen2.5-Coder model, SQLGlot, DuckDB and Streamlit.

## Features

- Natural-language questions over the Olist Brazilian e-commerce dataset.
- Semantic metric retrieval and intent-based reranking.
- Clarification for ambiguous sales definitions.
- SQL planning, local Qwen SQL generation, SQLGlot read-only validation and DuckDB execution.
- Two-period comparisons with absolute/percentage change and automatic charts.
- Chat-style Streamlit interface.

## Dataset setup

The app downloads and extracts `olist_dataset.zip` from a public Hugging Face Dataset repository on first startup. The ZIP must contain the nine original Olist CSV files at its root or inside a single containing folder.

Set this value in **Streamlit Community Cloud → App settings → Secrets**:

```toml
EVOQUERY_DATASET_REPO = "Subhash220/evoquery-olist"
```

No access token is needed for a public dataset repository. Never put private tokens in GitHub.

**Dataset licence:** the supplied dataset card identifies CC BY-NC-SA 4.0. Preserve attribution and comply with the non-commercial and share-alike conditions. Review the original source and licence before redistribution or other use: https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce

## Model runtime

The app uses the official Qwen2.5-Coder-0.5B-Instruct GGUF model in Q4_K_M quantization through llama.cpp CPU inference. The model file is downloaded from Hugging Face at startup. This reduces memory use compared with loading the 1.5B model in FP32, but does not guarantee that every free hosting instance has enough RAM, disk or CPU time. First startup downloads both the dataset and model.

## Run locally

Use Python 3.11, then:

```bash
python -m venv .venv
# Activate the environment, then:
pip install -r requirements.txt
# Set EVOQUERY_DATASET_ARCHIVE to a local olist_dataset.zip, or extract its CSVs into data/
streamlit run app.py
```

## Deploy

Deploy the GitHub repository using Streamlit Community Cloud, selecting Python 3.11 and `app.py` as the main file. Add the dataset setting shown above under App settings → Secrets. The first startup downloads the dataset, Sentence-BERT and quantized Qwen model.

A public URL does not guarantee uptime, fast responses or unlimited concurrent use. Verify the full app on the actual host before sharing it.

## Safety and limitations

- SQL validation permits read-only SELECT/WITH queries and applies a default row limit.
- This is a fixed-schema Olist demo, not a general database connector.
- Date comparisons use `orders.order_purchase_timestamp`.
- Qwen is smaller and quantized; its SQL-generation quality may differ from the original 1.5B FP32 model.
