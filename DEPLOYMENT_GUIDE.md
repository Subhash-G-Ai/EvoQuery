# EvoQuery deployment checklist

This package is prepared for deployment, but it has not been published to your accounts. You must create the repositories and Space under your own account. Do not share account passwords or access tokens in chat.

## A. Publish the dataset

1. Download `EvoQuery_Dataset_Repo.zip` from the project package and extract it.
2. Create a **public Hugging Face Dataset repository**.
3. Upload the two files from the extracted folder: `olist_dataset.zip` and `README.md`. The archive is about 45 MB and contains all nine CSVs. You can use the Hugging Face CLI (after installing `huggingface_hub` and signing in):

   ```bash
   hf auth login
   hf repos create YOUR_USERNAME/evoquery-olist --type dataset
   hf upload YOUR_USERNAME/evoquery-olist ./olist_dataset.zip --repo-type dataset
   hf upload YOUR_USERNAME/evoquery-olist ./README.md --repo-type dataset
   ```

   The `hf upload` command supports large-file uploads. See the official [Hugging Face upload guide](https://huggingface.co/docs/hub/repositories-getting-started).
4. Keep the attribution and CC BY-NC-SA 4.0 notice. The dataset is for non-commercial use under the supplied dataset card's licence terms.

## B. Publish the app source

1. Create a public GitHub repository named `EvoQuery`.
2. Upload the contents of the `EvoQuery_App` folder (not the enclosing folder).
3. Do not upload passwords, tokens, private files, or a local DuckDB database.

## C. Create the public app

1. Create a Hugging Face Space and select **Docker**.
2. Upload the same `EvoQuery_App` files to the Space repository.
3. In Space Settings → Variables, add `EVOQUERY_DATASET_REPO` with value `your-username/your-olist-dataset-repo`.
4. No token is needed if the dataset repository is public. If you deliberately use a private dataset repository, add `HF_TOKEN` as a Space Secret; never place it in source code.
5. Wait for the image build, dataset download, and model downloads.

## D. Hardware and cost check

Qwen2.5-Coder-1.5B runs locally. CPU inference may be slow. Hugging Face currently documents CPU Basic as 2 vCPU and 16 GB RAM, but creating/running Docker Spaces on CPU Basic requires an eligible paid subscription. Check the current account eligibility and pricing before creating the Space. If you do not have the required plan, stop before any billing step and ask a parent/guardian to review the options. Official details: https://huggingface.co/docs/hub/spaces-overview.

A public link cannot be guaranteed to work without interruption for every user: free/low-cost hosts may sleep, restart, or limit memory, compute, disk, and concurrent requests. The app has to pass the tests below on the actual host before you share the URL.

## E. Smoke tests after deployment

- `How many orders were placed?`
- `Show sales by product category.`
- `Show monthly sales trends.`
- `Compare total item sales excluding freight between January 2017 and January 2018.`
- `Compare sales between January 2017 and January 2018.` (should ask which sales definition is intended)

Check that generated SQL is read-only, results are plausible, and charts use actual query results.
