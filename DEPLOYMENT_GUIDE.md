# EvoQuery deployment checklist

## 1. Dataset

The app uses the public Hugging Face Dataset repository `Subhash220/evoquery-olist`, which contains `olist_dataset.zip`.

In Streamlit Community Cloud, open the app settings and add this under **Secrets**:

```toml
EVOQUERY_DATASET_REPO = "Subhash220/evoquery-olist"
```

No token is needed for a public dataset repository. Do not put passwords or private tokens in source code or GitHub.

Keep the dataset attribution and CC BY-NC-SA 4.0 notice. The dataset is for non-commercial use under the supplied dataset card's licence terms.

## 2. App deployment

1. Open the GitHub repository `Subhash-G-Ai/EvoQuery`.
2. Deploy it with Streamlit Community Cloud.
3. Select branch `main` after the tested changes have been merged.
4. Select `app.py` as the main file.
5. Select Python 3.11 in Advanced settings.
6. Add the dataset setting under App settings → Secrets.
7. Wait for dependency installation, dataset download and model download to finish.

## 3. Model and resource notes

EvoQuery uses Sentence-BERT plus Qwen2.5-Coder-0.5B-Instruct in Q4_K_M GGUF format through llama.cpp CPU inference. This is substantially smaller than the previous 1.5B FP32 loading path, but free hosting resource limits can still cause slow startup, memory exhaustion or app restarts. The model and dataset are downloaded on first startup.

## 4. Smoke tests after deployment

- `How many orders were placed?`
- `Show sales by product category.`
- `Show monthly sales trends.`
- `Compare total item sales excluding freight between January 2017 and January 2018.`
- `Compare sales between January 2017 and January 2018.` (should ask which sales definition is intended)

Check that generated SQL is read-only, results are plausible, and charts use actual query results. Do not share the public URL as production-ready until these tests pass on the deployed app.
