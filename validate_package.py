from pathlib import Path
import ast, json, zipfile

root = Path(__file__).resolve().parent
required = [
    "olist_sellers_dataset.csv", "product_category_name_translation.csv",
    "olist_customers_dataset.csv", "olist_geolocation_dataset.csv",
    "olist_orders_dataset.csv", "olist_order_items_dataset.csv",
    "olist_order_payments_dataset.csv", "olist_order_reviews_dataset.csv",
    "olist_products_dataset.csv",
]
archive = root.parent / "EvoQuery_Dataset_Repo" / "olist_dataset.zip"
assert archive.is_file(), f"Dataset archive missing: {archive}"
with zipfile.ZipFile(archive) as z:
    names = {Path(n).name for n in z.namelist() if not n.endswith("/")}
    missing = sorted(set(required) - names)
    assert not missing, f"Archive missing CSVs: {missing}"
with open(root / "metric_catalog.json", encoding="utf-8") as f:
    metrics = json.load(f)
assert len(metrics) == 22, f"Expected 22 metrics, found {len(metrics)}"
for filename in ["app.py", "evoquery.py"]:
    ast.parse((root / filename).read_text(encoding="utf-8"), filename=filename)
print("Package validation passed: 9 dataset CSVs, 22 metrics, Python syntax OK.")
