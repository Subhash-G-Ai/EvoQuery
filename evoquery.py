"""EvoQuery backend extracted and adapted from the user's Colab notebook."""
from __future__ import annotations

import ast
import json
import os
import re
import threading
import zipfile
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import duckdb
import faiss
import numpy as np
import pandas as pd
import sqlglot
from sqlglot import exp
from sentence_transformers import SentenceTransformer
from huggingface_hub import hf_hub_download
from llama_cpp import Llama

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.getenv("EVOQUERY_DATA_DIR", BASE_DIR / "data"))
METRIC_CATALOG_PATH = BASE_DIR / "metric_catalog.json"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
LLM_GGUF_REPO = "Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF"
LLM_GGUF_FILE = "qwen2.5-coder-0.5b-instruct-q4_k_m.gguf"

# Streamlit cache_resource shares one Llama instance across user sessions.
# llama.cpp generation must be serialized to avoid concurrent native decode calls.
_LLM_GENERATION_LOCK = threading.RLock()

CSV_TABLES = {
    "sellers": "olist_sellers_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
    "customers": "olist_customers_dataset.csv",
    "geolocation": "olist_geolocation_dataset.csv",
    "orders": "olist_orders_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "order_payments": "olist_order_payments_dataset.csv",
    "order_reviews": "olist_order_reviews_dataset.csv",
    "products": "olist_products_dataset.csv",
}

RELATIONSHIPS = [
    ("orders", "customer_id", "customers", "customer_id"),
    ("order_items", "order_id", "orders", "order_id"),
    ("order_items", "product_id", "products", "product_id"),
    ("order_items", "seller_id", "sellers", "seller_id"),
    ("order_payments", "order_id", "orders", "order_id"),
    ("order_reviews", "order_id", "orders", "order_id"),
    ("products", "product_category_name", "category_translation", "product_category_name"),
]

TABLE_ALIASES = {
    "oi": "order_items", "o": "orders", "s": "sellers",
    "p": "products", "c": "customers", "op": "order_payments",
    "r": "order_reviews", "ct": "category_translation",
}
GROUPING_MAP = {
    "seller": ("sellers", "seller_id"),
    "product": ("products", "product_id"),
    "customer": ("customers", "customer_id"),
    "category": ("products", "product_category_name"),
}
SALES_METRICS = ["gross_item_sales", "order_value", "recorded_payments"]
COMPARISON_EXPRESSIONS = {
    "gross_item_sales": ("oi.price", "order_items"),
    "order_value": ("(oi.price + oi.freight_value)", "order_items"),
    "delivered_item_sales": ("CASE WHEN o.order_status = 'delivered' THEN oi.price ELSE 0 END", "order_items"),
    "recorded_payments": ("op.payment_value", "order_payments"),
    "product_sales": ("oi.price", "order_items"),
}


def load_metric_catalog() -> pd.DataFrame:
    with open(METRIC_CATALOG_PATH, "r", encoding="utf-8") as f:
        rows = json.load(f)
    return pd.DataFrame(rows)


def _extract_dataset_archive(archive_path: Path, data_dir: Path) -> None:
    """Safely extract only the nine expected CSV files from the Olist archive."""
    expected = set(CSV_TABLES.values())
    data_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        members = {Path(info.filename).name: info for info in archive.infolist()
                   if not info.is_dir() and Path(info.filename).name in expected}
        absent = expected - set(members)
        if absent:
            raise FileNotFoundError("Dataset archive is missing: " + ", ".join(sorted(absent)))
        for filename, info in members.items():
            # Read by archive member, write to the fixed data directory; no archive paths are trusted.
            target = data_dir / filename
            with archive.open(info) as source, target.open("wb") as destination:
                import shutil
                shutil.copyfileobj(source, destination)


def load_database(data_dir: str | Path = DATA_DIR):
    """Load the nine Olist CSVs into an in-memory DuckDB instance.

    A public Hugging Face Dataset repo can contain either the nine CSVs or
    one file named olist_dataset.zip. The archive is downloaded and extracted
    automatically on first startup.
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    missing = [filename for filename in CSV_TABLES.values() if not (data_dir / filename).is_file()]

    if missing and os.getenv("EVOQUERY_DATASET_REPO"):
        from huggingface_hub import snapshot_download
        snapshot_download(
            repo_id=os.environ["EVOQUERY_DATASET_REPO"],
            repo_type="dataset",
            local_dir=str(data_dir),
            allow_patterns=["olist_dataset.zip", *CSV_TABLES.values(), "README.md"],
            token=os.getenv("HF_TOKEN") or None,
        )
        missing = [filename for filename in CSV_TABLES.values() if not (data_dir / filename).is_file()]

    archive_path = Path(os.getenv("EVOQUERY_DATASET_ARCHIVE", BASE_DIR / "olist_dataset.zip"))
    downloaded_archive = data_dir / "olist_dataset.zip"
    if missing and downloaded_archive.is_file():
        _extract_dataset_archive(downloaded_archive, data_dir)
        missing = [filename for filename in CSV_TABLES.values() if not (data_dir / filename).is_file()]
    elif missing and archive_path.is_file():
        _extract_dataset_archive(archive_path, data_dir)
        missing = [filename for filename in CSV_TABLES.values() if not (data_dir / filename).is_file()]

    if missing:
        raise FileNotFoundError(
            "Missing Olist CSV files: " + ", ".join(missing) +
            ". Upload olist_dataset.zip or the nine CSV files to the configured public dataset repository, "
            "then set EVOQUERY_DATASET_REPO in Streamlit Secrets."
        )

    conn = duckdb.connect(database=":memory:")
    for table, filename in CSV_TABLES.items():
        path = str(data_dir / filename)
        conn.execute(
            f'CREATE TABLE "{table}" AS SELECT * FROM read_csv_auto(?, header=true)',
            [path],
        )

    # Match the category translations added in the notebook.
    conn.execute("""
        INSERT INTO category_translation
        SELECT * FROM (VALUES
            ('portateis_cozinha_e_preparadores_de_alimentos', 'portable_kitchen_food_processors'),
            ('pc_gamer', 'gaming_computers')
        ) AS t(product_category_name, product_category_name_english)
        WHERE NOT EXISTS (
            SELECT 1 FROM category_translation c
            WHERE c.product_category_name = t.product_category_name
        )
    """)

    schema_rows = []
    for table in CSV_TABLES:
        desc = conn.execute(f'DESCRIBE "{table}"').fetchdf()
        for _, row in desc.iterrows():
            schema_rows.append({
                "table_name": table,
                "column_name": row["column_name"],
                "data_type": row["column_type"],
            })
    schema_catalog = pd.DataFrame(schema_rows)
    relationship_catalog = pd.DataFrame([
        {
            "child_table": child,
            "child_column": f"{child}.{child_col}",
            "parent_table": parent,
            "parent_column": f"{parent}.{parent_col}",
            "join_condition": f"{child}.{child_col} = {parent}.{parent_col}",
        }
        for child, child_col, parent, parent_col in RELATIONSHIPS
    ])
    return conn, schema_catalog, relationship_catalog


def load_models():
    """Load Sentence-BERT and a compact 4-bit Qwen GGUF model once per process."""
    embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    # Download only the selected quantized model file; Hugging Face caches it
    # between app reruns/restarts when the host preserves its cache directory.
    model_path = hf_hub_download(
        repo_id=LLM_GGUF_REPO,
        filename=LLM_GGUF_FILE,
    )
    qwen_model = Llama(
        model_path=model_path,
        n_ctx=4096,
        n_threads=max(1, min(os.cpu_count() or 2, 4)),
        n_batch=256,
        n_gpu_layers=0,
        verbose=False,
    )
    # llama.cpp reads the model's embedded chat template, so no HF tokenizer
    # object is needed by the rest of the application.
    return embedding_model, None, qwen_model


def build_metric_index(metric_catalog: pd.DataFrame, embedding_model):
    rows = metric_catalog.to_dict(orient="records")
    texts = []
    for row in rows:
        synonyms = row.get("synonyms") or []
        if isinstance(synonyms, str):
            synonyms = [synonyms]
        texts.append(
            f"Metric: {row['metric_name']}. Description: {row['description']}. "
            f"Synonyms: {', '.join(map(str, synonyms))}"
        )
    vectors = embedding_model.encode(texts, convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(vectors)
    idx = faiss.IndexFlatIP(vectors.shape[1])
    idx.add(vectors)
    return idx, rows


def search_metrics(question: str, index, metric_mapping: list[dict], embedding_model, k: int = 5):
    vector = embedding_model.encode([question], convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(vector)
    scores, indices = index.search(vector, min(k, len(metric_mapping)))
    rows = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue
        metric = metric_mapping[int(idx)]
        rows.append({
            "metric_name": metric["metric_name"],
            "description": metric["description"],
            "similarity_score": float(score),
            "faiss_index": int(idx),
        })
    return pd.DataFrame(rows)


def rerank_metrics(question: str, candidates: pd.DataFrame) -> pd.DataFrame:
    q = question.lower()
    results = candidates.copy()
    results["rerank_score"] = results["similarity_score"].astype(float)

    def boost(metric, amount):
        results.loc[results["metric_name"] == metric, "rerank_score"] += amount

    def penalize(metric, amount):
        results.loc[results["metric_name"] == metric, "rerank_score"] -= amount

    if re.search(r"\b(item sales|total item sales|sales excluding freight)\b", q):
        boost("gross_item_sales", 0.80); penalize("product_sales", 0.30)
    elif re.search(r"\b(sales by product|sales by category|revenue by product|revenue by category|sales per product|product-level revenue)\b", q):
        boost("product_sales", 0.80); penalize("gross_item_sales", 0.30)

    if re.search(r"\b(how many orders|number of orders|total orders|orders placed)\b", q):
        boost("order_count", 0.80); penalize("delivered_order_count", 0.30); penalize("canceled_order_count", 0.30)
    if re.search(r"\b(delivered orders|completed orders|successfully delivered orders)\b", q):
        boost("delivered_order_count", 0.80)
    if re.search(r"\b(canceled orders|cancelled orders|number of canceled|number of cancelled)\b", q):
        boost("canceled_order_count", 0.80); penalize("order_cancellation_rate", 0.30)
    if re.search(r"\b(unique customers|distinct customers|total customers|customers who placed orders)\b", q):
        boost("unique_customer_count", 0.80); penalize("repeat_customer_count", 0.35)
    if re.search(r"\b(repeat customers|returning customers|multiple orders|ordered more than once|repeat buyers)\b", q):
        boost("repeat_customer_count", 0.80); penalize("unique_customer_count", 0.35)
    if re.search(r"\b(delivered sales|sales from delivered orders)\b", q):
        boost("delivered_item_sales", 0.90); penalize("gross_item_sales", 0.30)
    if re.search(r"\b(cancellation rate|cancellation percentage|cancel rate|percentage of orders canceled|proportion of canceled orders)\b", q):
        boost("order_cancellation_rate", 0.90); penalize("canceled_order_count", 0.30)
    time_intent = bool(re.search(r"\b(monthly|month|yearly|year|quarterly|quarter|weekly|week|daily|day|trends?|over time|growth)\b", q))
    revenue_intent = bool(re.search(r"\b(sales|revenue|turnover|earnings)\b", q))
    if time_intent and revenue_intent:
        boost("gross_item_sales", 0.40)
    if re.search(r"\b(sales|revenue)\b", q) and re.search(r"\b(sellers?|vendors?)\b", q):
        boost("sales_per_seller", 0.75)
    return results.sort_values("rerank_score", ascending=False).reset_index(drop=True)


def parse_catalog_tables(value):
    if isinstance(value, str):
        try:
            value = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            value = [value]
    return list(value) if isinstance(value, (list, tuple, set)) else []


def build_schema_graph(relationship_catalog: pd.DataFrame):
    graph: dict[str, list] = {}
    for _, row in relationship_catalog.iterrows():
        child, parent = row["child_table"], row["parent_table"]
        graph.setdefault(child, []); graph.setdefault(parent, [])
        child_col = str(row["child_column"]).split(".")[-1]
        parent_col = str(row["parent_column"]).split(".")[-1]
        edge = {
            "child_table": child, "parent_table": parent,
            "child_column": child_col, "parent_column": parent_col,
            "join_condition": f"{child}.{child_col} = {parent}.{parent_col}",
        }
        graph[child].append((parent, edge)); graph[parent].append((child, edge))
    return graph


def find_join_paths(required_tables, relationship_catalog: pd.DataFrame):
    from collections import deque
    graph = build_schema_graph(relationship_catalog)
    if not required_tables:
        return [], []
    connected = {required_tables[0]}
    all_edges, all_tables = [], {required_tables[0]}
    for target in required_tables[1:]:
        if target in connected:
            continue
        queue = deque((table, []) for table in connected)
        visited = set(connected)
        found = None
        while queue:
            current, path = queue.popleft()
            if current == target:
                found = path
                break
            for neighbor, edge in graph.get(current, []):
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append((neighbor, path + [(neighbor, edge)]))
        if found is None:
            raise ValueError(f"No join path found to table: {target}")
        for table, edge in found:
            key = (edge["child_table"], edge["parent_table"], edge["child_column"], edge["parent_column"])
            keys = {(e["child_table"], e["parent_table"], e["child_column"], e["parent_column"]) for e in all_edges}
            if key not in keys:
                all_edges.append(edge)
            connected.add(table); all_tables.add(table)
    return all_edges, list(all_tables)


def build_sql_plan(question: str, metric_name: str, metric_catalog: pd.DataFrame,
                   schema_catalog: pd.DataFrame, relationship_catalog: pd.DataFrame):
    q = question.lower()
    rows = metric_catalog[metric_catalog.metric_name == metric_name]
    if rows.empty:
        raise ValueError(f"Metric not found: {metric_name}")
    metric = rows.iloc[0]
    required = parse_catalog_tables(metric["required_tables"])
    expression = str(metric["sql_expression"])
    group_by, additional = [], []

    grouping_requested = bool(re.search(r"\b(by|per|each|grouped by)\b", q))
    time_requested = bool(re.search(r"\b(monthly|month|yearly|year|quarterly|quarter|weekly|week|daily|day|trend|over time)\b", q))
    category_requested = bool(re.search(
        r"\b(category|categories|electronics?|computers?|furniture|health|beauty|sports?|toys?|books?|fashion|clothing|telephony|watches?)\b",
        q,
    ))

    # Seller-order ranking is a dedicated grouped metric, not overall order_count.
    if metric_name == "seller_order_count":
        group_by.append("sellers.seller_id")
        additional.extend(["sellers", "order_items", "orders"])

    # Rank products by the number of order-item records.
    if metric_name == "top_selling_products":
        group_by.append("products.product_id")
        additional.append("products")

    # Time and category are independent dimensions: a request can group by both.
    if re.search(r"\b(category|categories)\b", q):
        group_by.append("category_translation.product_category_name_english")
        additional.extend(["products", "category_translation"])
    elif category_requested:
        # Include category tables so the SQL generator can apply a named category filter.
        additional.extend(["products", "category_translation"])

    if time_requested:
        if re.search(r"\b(monthly|month)\b", q): unit = "month"
        elif re.search(r"\b(yearly|year)\b", q): unit = "year"
        elif re.search(r"\b(quarterly|quarter)\b", q): unit = "quarter"
        elif re.search(r"\b(weekly|week)\b", q): unit = "week"
        else: unit = "day"
        group_by.append(f"DATE_TRUNC('{unit}', orders.order_purchase_timestamp)")
        additional.append("orders")
    elif grouping_requested and not category_requested:
        for entity, (table, column) in GROUPING_MAP.items():
            if re.search(rf"\b{entity}s?\b", q):
                group_by.append(f"{table}.{column}")
                if table not in required: additional.append(table)
                break

    # Multiple planning rules can request the same dimension (for example, seller ranking).
    group_by = list(dict.fromkeys(group_by))

    expression_columns = re.findall(r"\b([A-Za-z_]\w*)\.([A-Za-z_]\w*)\b", expression)
    expression_tables = list(dict.fromkeys(TABLE_ALIASES.get(alias, alias) for alias, _ in expression_columns))
    selected_candidates = list(dict.fromkeys(required + additional + expression_tables))

    for col_ref in group_by:
        if col_ref.startswith("DATE_TRUNC"): continue
        table, col = col_ref.split(".", 1)
        exists = ((schema_catalog.table_name == table) & (schema_catalog.column_name == col)).any()
        if not exists: raise ValueError(f"Grouping column not found: {col_ref}")

    join_edges, all_tables = find_join_paths(selected_candidates, relationship_catalog)
    if re.search(r"\b(highest|top|most|largest)\b", q): direction = "DESC"
    elif re.search(r"\b(lowest|bottom|least|smallest)\b", q): direction = "ASC"
    else: direction = None
    limit_match = re.search(r"\b(?:top|bottom|first)\s+(\d+)\b", q)
    limit = int(limit_match.group(1)) if limit_match else None
    order_by = {"expression": expression, "direction": direction} if direction else None
    filter_intent = None
    if category_requested or re.search(r"\b(where|during|between|after|before|delivered|canceled|cancelled|in \d{4})\b", q):
        filter_intent = "Interpret requested filters using actual schema columns. Preserve conditions already included in the metric expression."

    return {
        "original_question": question, "metric": metric_name,
        "metric_description": metric["description"], "metric_expression": expression,
        "metric_columns": [
            {"table": TABLE_ALIASES.get(a, a), "column": c, "reference": f"{TABLE_ALIASES.get(a, a)}.{c}"}
            for a, c in expression_columns
        ],
        "required_tables": required, "additional_tables": additional,
        "selected_tables": all_tables,
        "joins": [edge["join_condition"] for edge in join_edges],
        "group_by": group_by,
        "filters": {"needs_interpretation": filter_intent is not None, "instruction": filter_intent},
        "order_by": order_by, "limit": limit, "fanout_risks": [],
    }


def retrieve_schema_for_plan(sql_plan: dict, schema_catalog: pd.DataFrame):
    parts = []
    for table in sql_plan["selected_tables"]:
        rows = schema_catalog[schema_catalog.table_name == table]
        if rows.empty: continue
        cols = [f"{r.column_name} ({r.data_type})" for r in rows.itertuples()]
        parts.append(f"TABLE: {table}\nCOLUMNS: {', '.join(cols)}")
    parts.append("MANDATORY GROUP BY COLUMNS: " + ", ".join(sql_plan["group_by"]))
    parts.append("MANDATORY JOINS: " + ", ".join(sql_plan["joins"]))
    return "\n\n".join(parts)


def validate_sql(query: str, schema_catalog: pd.DataFrame, default_limit: int = 100):
    errors, warnings = [], []
    if not isinstance(query, str) or not query.strip():
        return {"valid": False, "errors": ["SQL query is empty."], "warnings": [], "validated_sql": None}
    try:
        statements = [s for s in sqlglot.parse(query, read="duckdb") if s is not None]
    except Exception as exc:
        return {"valid": False, "errors": [f"SQL parsing failed: {exc}"], "warnings": [], "validated_sql": None}
    if len(statements) != 1:
        return {"valid": False, "errors": ["Multiple SQL statements are not allowed."], "warnings": [], "validated_sql": None}
    tree = statements[0]
    if not isinstance(tree, (exp.Select, exp.Union, exp.Intersect, exp.Except)):
        errors.append("Only SELECT or WITH queries are allowed.")
    blocked = (exp.Insert, exp.Update, exp.Delete, exp.Drop, exp.Create, exp.Alter, exp.Command)
    for node in tree.walk():
        if isinstance(node, blocked): errors.append(f"Blocked SQL operation: {type(node).__name__}")

    known_columns = {}
    for row in schema_catalog.itertuples():
        known_columns.setdefault(str(row.table_name).lower(), set()).add(str(row.column_name).lower())
    known_tables = set(known_columns)
    cte_columns = {}
    for cte in tree.find_all(exp.CTE):
        name = cte.alias_or_name.lower(); select = cte.this
        if isinstance(select, exp.Select):
            out = set()
            for projection in select.expressions:
                n = projection.alias_or_name
                if n: out.add(n.lower())
                elif isinstance(projection, exp.Column): out.add(projection.name.lower())
            cte_columns[name] = out
    cte_names = set(cte_columns)
    alias_mapping = {}
    for table in tree.find_all(exp.Table):
        name = table.name.lower(); alias = table.alias.lower() if table.alias else name
        if name in cte_names: alias_mapping[alias] = name
        elif name in known_tables: alias_mapping[alias] = name; alias_mapping[name] = name
        else: errors.append(f"Unknown table: {name}")
    all_columns = set().union(*known_columns.values(), *cte_columns.values()) if known_columns or cte_columns else set()
    # SQLGlot/DuckDB can expose SELECT aliases (for example, `month`) in GROUP BY
    # and ORDER BY. Collect projection aliases as a fallback in addition to the
    # per-SELECT scope check below, so valid aliases are not rejected as schema columns.
    projection_aliases = {
        str(projection.alias_or_name).lower()
        for select in tree.find_all(exp.Select)
        for projection in select.expressions
        if projection.alias_or_name
    }
    all_columns.update(projection_aliases)
    for col in tree.find_all(exp.Column):
        name = col.name.lower(); ref = col.table.lower() if col.table else None
        if name == "*": continue
        if ref:
            resolved = alias_mapping.get(ref)
            if resolved is None: errors.append(f"Unknown table alias or reference: {ref}")
            elif resolved in cte_columns and name not in cte_columns[resolved]: errors.append(f"Unknown column: {resolved}.{name}")
            elif resolved in known_columns and name not in known_columns[resolved]: errors.append(f"Unknown column: {resolved}.{name}")
        elif name not in all_columns:
            # DuckDB permits SELECT aliases in GROUP BY and ORDER BY.
            # Treat an unqualified name as valid only when it is projected
            # by the SELECT scope that contains this reference.
            owner_select = col.find_ancestor(exp.Select)
            select_aliases = set()
            if owner_select is not None:
                for projection in owner_select.expressions:
                    alias_name = projection.alias_or_name
                    if alias_name:
                        select_aliases.add(str(alias_name).lower())
            if name not in select_aliases:
                errors.append(f"Unknown column: {name}")
    if errors:
        return {"valid": False, "errors": list(dict.fromkeys(errors)), "warnings": warnings, "validated_sql": None}
    top_select = tree if isinstance(tree, exp.Select) else tree.find(exp.Select)
    if top_select and top_select.args.get("limit") is None:
        tree = tree.limit(default_limit); warnings.append(f"Default LIMIT {default_limit} added.")
    return {"valid": True, "errors": [], "warnings": warnings, "validated_sql": tree.sql(dialect="duckdb")}


def generate_sql_with_llm(question: str, sql_plan: dict, schema_context: str, tokenizer, llm_model, max_new_tokens: int = 500):
    system = """You are EvoQuery, a DuckDB SQL generation engine. Generate exactly one read-only SELECT or WITH query. Use ONLY the supplied schema and joins. The SQL plan is authoritative for the metric expression and filters. Define every alias before use. Preserve CASE conditions. Do not invent tables or columns. Include requested GROUP BY columns. Return SQL only, with no Markdown or explanation."""
    user = f"USER QUESTION:\n{question}\n\nAUTHORITATIVE SQL PLAN:\n{json.dumps(sql_plan, default=str)}\n\nDATABASE SCHEMA:\n{schema_context}\n\nGenerate one syntactically valid DuckDB query."
    with _LLM_GENERATION_LOCK:
        response = llm_model.create_chat_completion(
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            max_tokens=max_new_tokens,
            temperature=0.0,
        )
    sql = response["choices"][0]["message"]["content"].strip()
    sql = re.sub(r"^```(?:sql)?\s*", "", sql, flags=re.I)
    sql = re.sub(r"\s*```$", "", sql)
    return sql.strip()


def repair_sql_with_llm(question: str, sql_plan: dict, schema_context: str,
                         broken_sql: str, failure: str, tokenizer, llm_model,
                         max_new_tokens: int = 500):
    """Make one bounded repair attempt using validator or DuckDB feedback."""
    system = (
        "You are EvoQuery's SQL repair engine. Return exactly one read-only DuckDB "
        "SELECT or WITH query. Fix only the reported SQL problem. Use only the "
        "authoritative plan and supplied schema. Do not invent tables or columns. "
        "Do not add statements, comments, Markdown, or explanations."
    )
    user = (
        f"USER QUESTION:\n{question}\n\nAUTHORITATIVE PLAN:\n"
        f"{json.dumps(sql_plan, default=str)}\n\nSCHEMA:\n{schema_context}"
        f"\n\nFAILED SQL:\n{broken_sql}\n\nVALIDATOR / EXECUTION ERROR:\n{failure}"
        "\n\nReturn the corrected SQL only."
    )
    with _LLM_GENERATION_LOCK:
        response = llm_model.create_chat_completion(
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            max_tokens=max_new_tokens,
            temperature=0.0,
        )
    sql = response["choices"][0]["message"]["content"].strip()
    sql = re.sub(r"^\x60{3}(?:sql)?\s*", "", sql, flags=re.I)
    sql = re.sub(r"\s*\x60{3}$", "", sql)
    return sql.strip()


def _extract_json(text: str) -> dict:
    # Prefer a fenced or plain JSON object; tolerate harmless text around it.
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError(f"Qwen did not return a JSON object: {text[:500]}")
    parsed = json.loads(text[start:end + 1])
    if not isinstance(parsed, dict): raise ValueError("Qwen response must be a JSON object.")
    return parsed


def qwen_json(prompt: str, tokenizer, llm_model, max_new_tokens: int = 300, system: str = "Return exactly one valid JSON object and no surrounding text.") -> dict:
    with _LLM_GENERATION_LOCK:
        response = llm_model.create_chat_completion(
            messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            max_tokens=max_new_tokens,
            temperature=0.0,
        )
    text = response["choices"][0]["message"]["content"].strip()
    return _extract_json(text)


def metric_definition(metric_catalog: pd.DataFrame, metric_name: str):
    rows = metric_catalog[metric_catalog.metric_name == metric_name]
    if rows.empty: return None
    row = rows.iloc[0]
    return {"metric_name": metric_name, "description": str(row.description), "sql_expression": str(row.sql_expression)}


def explicit_sales_metric(question: str):
    q = question.lower()
    if re.search(r"\b(payment|payments|collected|paid)\b", q): return "recorded_payments"
    if re.search(r"\b(including|include|with)\s+(the\s+)?freight\b", q): return "order_value"
    if re.search(r"\b(item\s+sales|product\s+sales)\b|\bexcluding\s+(the\s+)?freight\b|\bwithout\s+(the\s+)?freight\b", q): return "gross_item_sales"
    if re.search(r"\bdelivered\b", q): return "delivered_item_sales"
    if re.search(r"\b(sellers?|vendors?)\b", q): return "sales_per_seller"
    if re.search(r"\b(category|categories|by product|per product)\b", q): return "product_sales"
    return None


def understand_query(question: str, metric_catalog: pd.DataFrame, index, metric_mapping,
                     embedding_model, tokenizer, llm_model):
    q = question.lower()

    # Olist records payment amounts and methods, but has no payment outcome/status
    # field. Never infer failed payments from canceled orders.
    failed_payment_intent = bool(re.search(
        r"\b(failed|failure|unsuccessful|declined|rejected)\b.{0,35}\b(payments?|transactions?)\b"
        r"|\b(payments?|transactions?)\b.{0,35}\b(failed|failure|unsuccessful|declined|rejected)\b",
        q,
    ))
    if failed_payment_intent:
        return {
            "status": "unsupported",
            "reason": (
                "I can't calculate the percentage of failed payments from this dataset. "
                "The Olist payment table contains payment amount and payment type, but "
                "does not record whether a payment succeeded or failed. Canceled orders "
                "are not a reliable substitute for failed payments."
            ),
        }
    # "Top sellers" does not specify what makes a seller top-ranked.
    # Ask whether to rank by revenue or order volume instead of guessing.
    seller_ranking_intent = bool(
        re.search(r"\b(top|highest|best|leading|rank(?:ed|ing)?)\b", q)
        and re.search(r"\b(sellers?|vendors?)\b", q)
        and not re.search(r"\b(orders?|sales|revenue|turnover|earnings)\b", q)
    )
    if seller_ranking_intent:
        options = []
        for name in ("sales_per_seller", "seller_order_count"):
            definition = metric_definition(metric_catalog, name)
            if definition:
                options.append({"metric_name": name, "label": definition["description"]})
        if len(options) == 2:
            return {
                "status": "clarification_required",
                "reason": "Seller ranking needs a measure.",
                "clarification_question": "How should I rank the sellers: by total revenue or by number of orders?",
                "options": options,
            }

    seller_order_intent = (
        re.search(r"\b(sellers?|vendors?)\b", q)
        and re.search(r"\borders?\b", q)
        and not re.search(r"\b(sales|revenue|turnover|earnings)\b", q)
    )
    if seller_order_intent and metric_definition(metric_catalog, "seller_order_count"):
        return {
            "status": "clear",
            "selected_metric": "seller_order_count",
            "reason": "Seller order-ranking intent; count distinct orders per seller.",
        }
    # Best-selling / most-purchased product questions mean purchase frequency,
    # not monetary product revenue. Resolve them before semantic retrieval.
    top_selling_products_intent = (
        ("selling product" in q and ("top" in q or "best" in q or "highest" in q or "most" in q))
        or ("most purchased product" in q)
        or ("products sold most" in q)
        or ("best seller" in q and "product" in q)
    )
    if top_selling_products_intent and metric_definition(metric_catalog, "top_selling_products"):
        return {
            "status": "clear",
            "selected_metric": "top_selling_products",
            "reason": "Best-selling products are ranked by purchase frequency, not revenue.",
        }

    # Resolve clear unique-customer questions before FAISS top-k retrieval.
    # Otherwise the correct metric can be absent from the candidate set and Qwen may abstain.
    unique_customer_intent = bool(re.search(
        r"\b(unique|distinct)\s+customers?\b|\b(customers?\s+who\s+(?:have\s+)?placed\s+orders?)\b",
        q,
    ))
    if unique_customer_intent and metric_definition(metric_catalog, "unique_customer_count"):
        return {
            "status": "clear",
            "selected_metric": "unique_customer_count",
            "reason": "Unambiguous unique-customer count intent.",
        }

    # Explicit seller-revenue ranking must not depend on semantic retrieval.
    if re.search(r"\b(sellers?|vendors?)\b", q) and re.search(r"\b(sales|revenue|turnover|earnings)\b", q):
        if metric_definition(metric_catalog, "sales_per_seller"):
            return {"status": "clear", "selected_metric": "sales_per_seller",
                    "reason": "Seller revenue ranking; sum item prices per seller."}

    # Average order value is a distinct per-order average, not average item price.
    if re.search(r"\b(average order value|average order amount|average basket value|mean order value|aov)\b", q):
        if metric_definition(metric_catalog, "average_order_value"):
            return {"status": "clear", "selected_metric": "average_order_value",
                    "reason": "Average the item-plus-freight total for each distinct order."}

    # Most-used payment type means transaction frequency, not payment amount.
    if re.search(r"\b(payment types?|types? of payment)\b", q) and re.search(r"\b(most|frequent|often|popular|used)\b", q):
        if metric_definition(metric_catalog, "payment_type_frequency"):
            return {"status": "clear", "selected_metric": "payment_type_frequency",
                    "reason": "Count payment records by payment type and rank by frequency."}

    # Deterministic business metrics must not depend on a small LLM classifier.
    cancellation_rate_intent = bool(
        re.search(
            r"\b(cancellation|canceled|cancelled)\s+(rate|percentage|percent)\b"
            r"|\b(percentage|percent|share|proportion)\s+of\s+(the\s+)?(canceled|cancelled)\s+orders?\b"
            r"|\b(percentage|percent|share|proportion)\s+of\s+(all\s+)?orders?\s+(that\s+)?(were\s+)?(canceled|cancelled)\b"
            r"|\bwhat\s+(is|was)\s+the\s+(percentage|percent|share)\s+of\s+(the\s+)?(canceled|cancelled)\s+orders?\b",
            q,
        )
    )
    if cancellation_rate_intent and metric_definition(metric_catalog, "order_cancellation_rate"):
        return {"status": "clear", "selected_metric": "order_cancellation_rate",
                "reason": "Explicit cancellation-rate intent."}
    if re.search(r"\b(recorded payments|total payments|payment transactions|payments received)\b", q):
        if metric_definition(metric_catalog, "recorded_payments"):
            return {"status": "clear", "selected_metric": "recorded_payments",
                    "reason": "Explicit recorded-payment total intent."}

    q = question.lower()
    sales_intent = bool(re.search(r"\b(sales|revenue|turnover|earnings)\b", q))
    explicit = explicit_sales_metric(question)
    # Explicit freight/item-price wording is sufficient to identify the
    # intended sales metric even when the question does not contain the word
    # "sales" or "revenue" (for example, "value of items sold excluding freight").
    freight_or_item_value_intent = bool(re.search(
        r"\b(freight|item prices?|items sold|product sales)\b", q
    ))
    if explicit and (sales_intent or freight_or_item_value_intent):
        if metric_definition(metric_catalog, explicit):
            return {"status": "clear", "selected_metric": explicit, "reason": "Explicit business definition."}
    if sales_intent and explicit is None:
        definitions = [metric_definition(metric_catalog, name) for name in SALES_METRICS]
        definitions = [x for x in definitions if x]
        return {
            "status": "clarification_required", "reason": "Multiple sales definitions are possible.",
            "clarification_question": "What do you mean by sales?",
            "options": [{"metric_name": x["metric_name"], "label": x["description"]} for x in definitions],
        }

    # Resolve common, unambiguous order-count questions directly. These are
    # exact business-intent matches and should not depend on an LLM classifier.
    if re.search(r"\b(how many orders|number of orders|total orders|orders placed)\b", q):
        if metric_definition(metric_catalog, "order_count"):
            return {
                "status": "clear",
                "selected_metric": "order_count",
                "reason": "Unambiguous order-count intent.",
            }

    if index is None or embedding_model is None or not metric_mapping:
        return {
            "status": "insufficient_information",
            "reason": "I need the metric retrieval model to interpret this question. Please try again after EvoQuery finishes initializing.",
        }
    try:
        candidates = search_metrics(question, index, metric_mapping, embedding_model, 5)
    except Exception as exc:
        print(f"[EvoQuery intent] metric retrieval failed: {type(exc).__name__}: {exc}", flush=True)
        return {
            "status": "insufficient_information",
            "reason": "Metric retrieval is temporarily unavailable. Please try again in a moment.",
        }
    ranked = rerank_metrics(question, candidates)
    # Compact retrieval trace for locating failures in the deployed pipeline.
    try:
        retrieval_trace = [
            {"metric": str(row.metric_name), "similarity": round(float(row.similarity_score), 4),
             "rerank": round(float(row.rerank_score), 4)}
            for row in ranked.itertuples()
        ]
        print("[EvoQuery intent] retrieval candidates=" + json.dumps(retrieval_trace), flush=True)
    except Exception:
        pass
    context = []
    for row in ranked.itertuples():
        definition = metric_definition(metric_catalog, row.metric_name)
        if definition: context.append(definition | {"similarity_score": float(row.similarity_score), "rerank_score": float(row.rerank_score)})
    if not context:
        return {"status": "insufficient_information", "reason": "No metric candidates were retrieved."}



    prompt = f"""Evaluate the user's business question using only these candidate metrics.\nQuestion: {question}\nCandidates: {json.dumps(context)}\nReturn JSON with keys status, selected_metric, reason, clarification_question, options. status must be clear, clarification_required, or insufficient_information. For clear, selected_metric must exactly match one candidate. For clarification_required, provide at least two candidate options with metric_name and label. Do not invent metrics."""
    try:
        decision = qwen_json(prompt, tokenizer, llm_model, 300,
                             "You are a careful business-intent classifier. Return JSON only.")
        print("[EvoQuery intent] LLM decision=" + json.dumps({
            "status": decision.get("status"),
            "selected_metric": decision.get("selected_metric"),
            "reason": decision.get("reason"),
        }, ensure_ascii=False), flush=True)
        allowed = {x["metric_name"] for x in context}
        if decision.get("status") == "clear" and decision.get("selected_metric") in allowed:
            return decision
        if decision.get("status") == "clarification_required":
            opts = [o for o in decision.get("options", []) if isinstance(o, dict) and o.get("metric_name") in allowed]
            if len(opts) >= 2:
                decision["options"] = opts
                return decision
    except Exception as exc:
        print(f"[EvoQuery intent] LLM classification failed: {type(exc).__name__}: {exc}", flush=True)
    return {"status": "insufficient_information", "reason": "I could not confidently map the question to one metric. Please rephrase it or specify the metric."}


def resolve_metric_choice(answer: str, options: list[dict], tokenizer=None, llm_model=None):
    text = answer.strip().lower()
    for i, option in enumerate(options, 1):
        name = option["metric_name"].lower()
        label = option.get("label", "").lower()
        if text == str(i) or text == name or name.replace("_", " ") in text:
            return option["metric_name"]
        # match distinctive terms from option labels
        terms = [t for t in re.findall(r"[a-z]+", label) if len(t) > 4]
        if terms and sum(t in text for t in terms) >= min(2, len(terms)):
            return option["metric_name"]
    if tokenizer is not None and llm_model is not None:
        prompt = f"User clarification: {answer}\nOptions: {json.dumps(options)}\nReturn JSON only: {{\"metric_name\": \"exact option metric_name\"}}. Choose only an exact listed option."
        try:
            choice = qwen_json(prompt, tokenizer, llm_model, 100)
            valid = {o["metric_name"] for o in options}
            if choice.get("metric_name") in valid: return choice["metric_name"]
        except Exception:
            pass
    return None


def _build_deterministic_time_series_sql(question: str, plan: dict, conn):
    """Build predictable time-series SQL from the plan, preserving explicit filters."""
    time_group = next(
        (item for item in plan.get("group_by", []) if item.startswith("DATE_TRUNC(")),
        None,
    )
    if not time_group:
        return None
    unit_match = re.search(r"DATE_TRUNC\('([^']+)'", time_group)
    if not unit_match:
        return None
    unit = unit_match.group(1)
    if unit not in {"day", "week", "month", "quarter", "year"}:
        return None

    metric_expression = str(plan.get("metric_expression", "")).strip()
    if not re.fullmatch(
        r"(?:SUM|AVG|COUNT)\s*\([A-Za-z_]\w*\.[A-Za-z_]\w*(?:\s*\+\s*[A-Za-z_]\w*\.[A-Za-z_]\w*)?\)",
        metric_expression,
        flags=re.IGNORECASE,
    ):
        return None

    category_grouped = any(
        "product_category_name_english" in item for item in plan.get("group_by", [])
    )
    # Reuse the shared category resolver so umbrella terms such as
    # "electronics" include all matching Olist categories, not just exact labels.
    category_filters = _match_category_filters(question, conn)
    projections = []
    group_by = []
    if category_grouped:
        projections.append("ct.product_category_name_english AS category")
        group_by.append("ct.product_category_name_english")
    projections.append(f"DATE_TRUNC('{unit}', o.order_purchase_timestamp) AS period")
    projections.append(f"{metric_expression} AS metric_value")

    joins = [
        "FROM orders o",
        "JOIN order_items oi ON o.order_id = oi.order_id",
    ]
    where = []
    params = []
    if category_grouped or category_filters:
        joins.extend([
            "JOIN products p ON oi.product_id = p.product_id",
            "JOIN category_translation ct ON p.product_category_name = ct.product_category_name",
        ])
    if category_filters:
        marks = ", ".join(["?"] * len(category_filters))
        where.append(f"LOWER(TRIM(ct.product_category_name_english)) IN ({marks})")
        params.extend(category_filters)

    year_match = re.search(r"\b(?:in\s+)?(20\d{2})\b", question.lower())
    if year_match:
        year = int(year_match.group(1))
        where.append("o.order_purchase_timestamp >= ? AND o.order_purchase_timestamp < ?")
        params.extend([date(year, 1, 1).isoformat(), date(year + 1, 1, 1).isoformat()])

    # Group by the time bucket (and category when selected), never by the
    # aggregate projection. SQL positional references are 1-based.
    group_positions = ["1", "2"] if category_grouped else ["1"]
    sql = (
        "SELECT " + ", ".join(projections) + "\n"
        + "\n".join(joins)
        + ("\nWHERE " + " AND ".join(where) if where else "")
        + "\nGROUP BY " + ", ".join(group_positions)
        + "\nORDER BY period"
    )
    return sql, params


def _build_deterministic_simple_aggregate_sql(question: str, plan: dict):
    """Build safe, unfiltered overall totals without asking the small LLM to invent filters."""
    if plan.get("metric") != "gross_item_sales" or plan.get("group_by"):
        return None
    q = question.lower().strip()
    simple_total_intent = bool(re.search(
        r"\b(total|overall|all)\b.*\b(item\s+sales|sales\s+from\s+items|gross\s+product\s+sales)\b"
        r"|\b(item\s+sales|gross\s+product\s+sales)\b.*\b(total|overall)\b",
        q,
    ))
    # Do not bypass SQL generation when the user asks for a slice, grouping, or filter.
    has_scope = bool(re.search(
        r"\b(by|per|each|where|for|from|during|between|after|before|in\s+\d{4}|"
        r"seller|vendor|product|category|customer|delivered|cancelled|canceled|"
        r"electronics?|furniture|beauty|sports?|toys?|books?|fashion)\b",
        q,
    ))
    if not simple_total_intent or has_scope:
        return None
    return (
        "SELECT SUM(oi.price) AS gross_item_sales FROM order_items AS oi",
        [],
    )



def _match_category_filters(question: str, conn):
    """Resolve exact Olist categories and a small, explicit electronics umbrella."""
    exact = _match_category_filter(question, conn)
    if exact:
        return [exact]
    q = re.sub(r"[_-]+", " ", question.lower())
    if re.search(r"\belectronics?\b", q):
        rows = conn.execute(
            "SELECT DISTINCT product_category_name_english FROM category_translation"
        ).fetchall()
        electronic_terms = (
            "computer", "audio", "telephony", "tablet", "pc_gamer",
            "console", "electronics",
        )
        return sorted({
            str(row[0]) for row in rows
            if row[0] and any(term in str(row[0]).lower() for term in electronic_terms)
        })
    return []


def _build_deterministic_core_sql(question: str, plan: dict, conn):
    """Generate SQL from fixed, reviewed templates for common Olist analytics."""
    metric = plan.get("metric")
    supported = {
        "gross_item_sales", "order_value", "recorded_payments",
        "delivered_item_sales", "order_cancellation_rate",
        "product_sales", "top_selling_products",
        "average_order_value", "payment_type_frequency",
    }
    if metric not in supported:
        return None

    # Average order value: aggregate line-item price plus freight per order,
    # then average those order totals. This avoids averaging individual items.
    if metric == "average_order_value":
        if plan.get("group_by"):
            return None
        return (
            "SELECT AVG(order_total) AS average_order_value FROM ("
            "SELECT oi.order_id, SUM(oi.price + oi.freight_value) AS order_total "
            "FROM order_items oi GROUP BY oi.order_id) order_totals",
            [],
        )

    # Payment type popularity is based on transaction-row frequency.
    if metric == "payment_type_frequency":
        limit = int(plan.get("limit") or 10)
        return (
            "SELECT payment_type, COUNT(*) AS payment_count "
            "FROM order_payments GROUP BY payment_type "
            "ORDER BY payment_count DESC LIMIT ?",
            [limit],
        )

    groups = plan.get("group_by", [])
    category_grouped = any("product_category_name_english" in str(x) for x in groups)
    product_grouped = any(str(x).startswith("products.product_id") for x in groups)
    if groups and not (category_grouped or product_grouped):
        return None
    category_filters = _match_category_filters(question, conn)
    has_category_scope = bool(category_filters)

    if metric == "order_cancellation_rate":
        if groups or has_category_scope:
            return None
        return (
            "SELECT 100.0 * COUNT(DISTINCT CASE WHEN order_status = 'canceled' "
            "THEN order_id END) / NULLIF(COUNT(DISTINCT order_id), 0) "
            "AS cancellation_rate_percent FROM orders",
            [],
        )

    if metric == "recorded_payments":
        if category_grouped or product_grouped:
            return None
        if has_category_scope:
            marks = ", ".join(["?"] * len(category_filters))
            sql = (
                "SELECT SUM(op.payment_value) AS recorded_payments "
                "FROM order_payments op WHERE EXISTS ("
                "SELECT 1 FROM order_items oi "
                "JOIN products p ON oi.product_id = p.product_id "
                "JOIN category_translation ct "
                "ON p.product_category_name = ct.product_category_name "
                f"WHERE oi.order_id = op.order_id AND ct.product_category_name_english IN ({marks}))"
            )
            return sql, category_filters
        return "SELECT SUM(payment_value) AS recorded_payments FROM order_payments", []

    if metric == "top_selling_products":
        return (
            "SELECT p.product_id, COUNT(oi.order_item_id) AS units_sold "
            "FROM order_items oi JOIN products p ON oi.product_id = p.product_id "
            "GROUP BY p.product_id ORDER BY units_sold DESC "
            f"LIMIT {int(plan.get('limit') or 10)}",
            [],
        )

    expression = {
        "gross_item_sales": "SUM(oi.price)",
        "order_value": "SUM(oi.price + oi.freight_value)",
        "delivered_item_sales": (
            "SUM(CASE WHEN o.order_status = 'delivered' THEN oi.price ELSE 0 END)"
        ),
        "product_sales": "SUM(oi.price)",
    }[metric]
    joins = ["FROM order_items oi"]
    if metric == "delivered_item_sales":
        joins.append("JOIN orders o ON oi.order_id = o.order_id")
    if category_grouped or has_category_scope:
        joins.extend([
            "JOIN products p ON oi.product_id = p.product_id",
            "JOIN category_translation ct "
            "ON p.product_category_name = ct.product_category_name",
        ])

    projections = []
    group_sql = ""
    if category_grouped:
        projections.append("ct.product_category_name_english AS product_category")
        group_sql = " GROUP BY ct.product_category_name_english"
    if product_grouped:
        projections.append("p.product_id")
        joins.extend(["JOIN products p ON oi.product_id = p.product_id"])
        group_sql = " GROUP BY p.product_id"
    projections.append(f"{expression} AS total_value")
    where_sql, params = "", []
    if has_category_scope:
        marks = ", ".join(["?"] * len(category_filters))
        where_sql = f" WHERE ct.product_category_name_english IN ({marks})"
        params.extend(category_filters)
    sql = "SELECT " + ", ".join(projections) + " " + " ".join(joins) + where_sql + group_sql
    if category_grouped:
        sql += " ORDER BY total_value DESC"
    return sql, params

def _build_deterministic_seller_revenue_sql(question: str, plan: dict):
    """Rank sellers by item-price revenue without selecting ungrouped seller attributes."""
    if plan.get("metric") != "sales_per_seller":
        return None
    sql = """
        SELECT
            s.seller_id,
            s.seller_city,
            s.seller_state,
            SUM(oi.price) AS seller_revenue
        FROM sellers s
        JOIN order_items oi ON s.seller_id = oi.seller_id
        GROUP BY s.seller_id, s.seller_city, s.seller_state
        ORDER BY seller_revenue DESC
        LIMIT ?
    """
    return sql, [int(plan.get("limit") or 10)]


def _build_deterministic_seller_order_sql(question: str, plan: dict):
    """Rank sellers by distinct orders; one order can contain multiple items in that order."""
    if plan.get("metric") != "seller_order_count":
        return None
    limit = plan.get("limit") or 10
    sql = """
        SELECT
            s.seller_id,
            s.seller_city,
            s.seller_state,
            COUNT(DISTINCT oi.order_id) AS order_count
        FROM sellers s
        JOIN order_items oi ON s.seller_id = oi.seller_id
        GROUP BY s.seller_id, s.seller_city, s.seller_state
        ORDER BY order_count DESC
        LIMIT ?
    """
    return sql, [int(limit)]


def execute_question(question: str, metric_name: str, conn, metric_catalog, schema_catalog,
                     relationship_catalog, tokenizer, llm_model):
    plan = build_sql_plan(question, metric_name, metric_catalog, schema_catalog, relationship_catalog)
    print(
        "[EvoQuery SQL debug] execute_question entry: "
        + f"requested_metric={metric_name!r}, plan_metric={plan.get('metric')!r}, "
        + f"group_by={plan.get('group_by')!r}, question={question!r}",
        flush=True,
    )
    schema_context = retrieve_schema_for_plan(plan, schema_catalog)
    deterministic = _build_deterministic_seller_revenue_sql(question, plan)
    route = "seller_revenue" if deterministic is not None else None
    if deterministic is None:
        deterministic = _build_deterministic_seller_order_sql(question, plan)
        if deterministic is not None:
            route = "seller_order"
    if deterministic is None:
        deterministic = _build_deterministic_time_series_sql(question, plan, conn)
        if deterministic is not None:
            route = "time_series"
    if deterministic is None:
        deterministic = _build_deterministic_core_sql(question, plan, conn)
        if deterministic is not None:
            route = "core_metric"
    if deterministic is None:
        deterministic = _build_deterministic_simple_aggregate_sql(question, plan)
        if deterministic is not None:
            route = "simple_aggregate"

    used_llm = deterministic is None
    repair_attempted = False
    if deterministic is not None:
        sql, sql_params = deterministic
        print(f"[EvoQuery SQL debug] deterministic route={route}; sql={sql!r}", flush=True)
    else:
        print("[EvoQuery SQL debug] no deterministic route matched; calling Qwen SQL generator", flush=True)
        sql = generate_sql_with_llm(question, plan, schema_context, tokenizer, llm_model)
        sql_params = []
        sql = re.sub(r"\*\*(SUM|AVG|COUNT|MIN|MAX)\*\*", r"\1", sql, flags=re.IGNORECASE)

    validation = validate_sql(sql, schema_catalog)
    if not validation["valid"] and used_llm and llm_model is not None:
        repair_attempted = True
        print("[EvoQuery SQL debug] validation failed; attempting one bounded SQL repair", flush=True)
        try:
            repaired_sql = repair_sql_with_llm(
                question, plan, schema_context, sql,
                "; ".join(validation["errors"]), tokenizer, llm_model,
            )
            validation = validate_sql(repaired_sql, schema_catalog)
            sql = repaired_sql
        except Exception as exc:
            return {
                "status": "validation_failed", "sql": sql,
                "errors": validation["errors"] + [
                    f"One SQL repair attempt failed: {type(exc).__name__}: {exc}"
                ], "metric": metric_name,
            }

    if not validation["valid"]:
        return {"status": "validation_failed", "sql": sql,
                "errors": validation["errors"], "metric": metric_name}

    try:
        result = conn.execute(validation["validated_sql"], sql_params).fetchdf()
    except Exception as exc:
        if not used_llm or llm_model is None or repair_attempted:
            return {
                "status": "execution_failed", "sql": validation["validated_sql"],
                "errors": [f"DuckDB execution failed: {type(exc).__name__}: {exc}"],
                "metric": metric_name,
            }
        repair_attempted = True
        print("[EvoQuery SQL debug] execution failed; attempting one bounded SQL repair", flush=True)
        try:
            repaired_sql = repair_sql_with_llm(
                question, plan, schema_context, validation["validated_sql"],
                f"DuckDB execution error: {type(exc).__name__}: {exc}",
                tokenizer, llm_model,
            )
            repaired_validation = validate_sql(repaired_sql, schema_catalog)
            if not repaired_validation["valid"]:
                return {
                    "status": "validation_failed", "sql": repaired_sql,
                    "errors": repaired_validation["errors"], "metric": metric_name,
                }
            validation = repaired_validation
            result = conn.execute(validation["validated_sql"], sql_params).fetchdf()
        except Exception as repair_exc:
            return {
                "status": "execution_failed", "sql": repaired_sql if "repaired_sql" in locals() else sql,
                "errors": [
                    f"Initial DuckDB execution failed: {type(exc).__name__}: {exc}",
                    f"One SQL repair attempt failed: {type(repair_exc).__name__}: {repair_exc}",
                ], "metric": metric_name,
            }

    return {"status": "success", "sql": validation["validated_sql"], "metric": metric_name,
            "result": result, "plan": plan, "warnings": validation["warnings"]}

def is_comparison_question(question: str) -> bool:
    q = question.lower()
    has_compare_intent = bool(re.search(r"\b(compare|comparison|increased|decreased|growth|grew|change|difference|higher|lower)\b", q))
    has_two_periods = bool(re.search(r"\b(between|from)\b", q) and re.search(r"\b(and|to|versus|vs\.?)\b", q))
    return has_compare_intent and has_two_periods


def _match_category_filter(question: str, conn):
    """Return an exact known English Olist category mentioned in the question."""
    try:
        rows = conn.execute(
            "SELECT DISTINCT product_category_name_english FROM category_translation"
        ).fetchall()
    except Exception:
        return None
    question_text = re.sub(r"[_-]+", " ", question.lower())
    categories = []
    for row in rows:
        value = str(row[0] or "").strip()
        if not value:
            continue
        normalized = re.sub(r"[_-]+", " ", value.lower()).strip()
        if re.search(rf"(?<![a-z0-9]){re.escape(normalized)}(?![a-z0-9])", question_text):
            categories.append((len(normalized), value))
    return max(categories, default=(0, None))[1]


def extract_comparison_request(question: str, tokenizer, llm_model, conn=None):
    prompt = f"""Extract a two-period database comparison request.\\nUser question: {question}\\nAllowed metrics: gross_item_sales, order_value, recorded_payments, delivered_item_sales, product_sales.\\nReturn one JSON object with keys metric, period1_start, period1_end, period2_start, period2_end. Use ISO dates YYYY-MM-DD. Use null for any missing or ambiguous field. Infer full month/year date boundaries only when the user clearly names the month/year. For '2017' use 2017-01-01 through 2017-12-31. For 'January 2017' use 2017-01-01 through 2017-01-31. Do not invent periods."""
    try:
        details = qwen_json(prompt, tokenizer, llm_model, 180,
                            "Extract dates and a metric. Return only valid JSON.")
    except Exception as exc:
        return {"status": "error", "message": f"Could not interpret the comparison request: {exc}"}
    fields = ["period1_start", "period1_end", "period2_start", "period2_end"]
    if not all(details.get(k) for k in fields):
        return {"status": "missing_dates", "message": "Please include both date ranges, for example: compare sales from January 2017 to January 2018."}
    try:
        for key in fields:
            date.fromisoformat(str(details[key]))
        if date.fromisoformat(details["period1_start"]) > date.fromisoformat(details["period1_end"]): raise ValueError()
        if date.fromisoformat(details["period2_start"]) > date.fromisoformat(details["period2_end"]): raise ValueError()
    except Exception:
        return {"status": "invalid_dates", "message": "I couldn't validate those date ranges. Please provide dates such as January 2017 and January 2018."}
    # Never let Qwen silently choose a meaning for generic "sales".
    # An explicit definition in the user's wording takes precedence.
    metric = explicit_sales_metric(question)
    sales_words = bool(re.search(r"\b(sales|revenue|turnover|earnings)\b", question.lower()))
    if metric is None and sales_words:
        if conn is not None:
            category_filter = _match_category_filter(question, conn)
            if category_filter:
                details["category_filter"] = category_filter
        catalog = load_metric_catalog()
        return {"status": "clarification_required", "details": details,
                "options": [{"metric_name": n, "label": metric_definition(catalog, n)["description"]} for n in SALES_METRICS]}
    if metric is None:
        metric = details.get("metric")
    if metric not in COMPARISON_EXPRESSIONS:
        return {"status": "error", "message": "This comparison currently supports sales, order value, delivered sales, product sales, or recorded payments. Please specify one of these metrics."}
    details["metric"] = metric
    if conn is not None:
        category_filter = _match_category_filter(question, conn)
        if category_filter:
            details["category_filter"] = category_filter
    return {"status": "ready", "details": details}

def run_comparison(details: dict, conn):
    metric = details["metric"]
    expression, source_table = COMPARISON_EXPRESSIONS[metric]
    category_filter = details.get("category_filter")
    if source_table == "order_payments":
        join = "JOIN order_payments op ON o.order_id = op.order_id"
        category_condition = ""
        if category_filter:
            # Payments are order-level: use EXISTS so multi-item orders do not multiply payment values.
            category_condition = """
              AND EXISTS (
                SELECT 1
                FROM order_items oi_filter
                JOIN products p_filter ON oi_filter.product_id = p_filter.product_id
                JOIN category_translation ct_filter
                  ON p_filter.product_category_name = ct_filter.product_category_name
                WHERE oi_filter.order_id = o.order_id
                  AND LOWER(TRIM(ct_filter.product_category_name_english)) = LOWER(?)
              )
            """
    else:
        join = "JOIN order_items oi ON o.order_id = oi.order_id"
        category_condition = ""
        if category_filter:
            join += """
                JOIN products p ON oi.product_id = p.product_id
                JOIN category_translation ct
                  ON p.product_category_name = ct.product_category_name
            """
            category_condition = "AND LOWER(TRIM(ct.product_category_name_english)) = LOWER(?)"

    starts_ends = []
    for prefix in ["period1", "period2"]:
        start = date.fromisoformat(details[f"{prefix}_start"])
        end = date.fromisoformat(details[f"{prefix}_end"]) + timedelta(days=1)
        starts_ends.extend([start.isoformat(), end.isoformat()])
    query = f"""
        SELECT
          SUM(CASE WHEN o.order_purchase_timestamp >= ? AND o.order_purchase_timestamp < ? THEN {expression} ELSE 0 END) AS period1_value,
          SUM(CASE WHEN o.order_purchase_timestamp >= ? AND o.order_purchase_timestamp < ? THEN {expression} ELSE 0 END) AS period2_value
        FROM orders o
        {join}
        WHERE ((o.order_purchase_timestamp >= ? AND o.order_purchase_timestamp < ?)
           OR (o.order_purchase_timestamp >= ? AND o.order_purchase_timestamp < ?))
           {category_condition}
    """
    params = starts_ends + starts_ends
    if category_filter:
        params.append(category_filter)
    row = conn.execute(query, params).fetchone()
    first, second = float(row[0] or 0), float(row[1] or 0)
    change = second - first
    pct = (change / first * 100.0) if first else None
    labels = [
        f"{details['period1_start']} to {details['period1_end']}",
        f"{details['period2_start']} to {details['period2_end']}",
    ]
    return {
        "status": "success", "metric": metric, "labels": labels,
        "values": [first, second], "absolute_change": change,
        "percentage_change": pct, "category_filter": category_filter,
    }
