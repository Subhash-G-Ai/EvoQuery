import sys
import types
import unittest

# Keep model/runtime dependencies out of unit tests; these tests exercise SQL logic only.
faiss = types.ModuleType("faiss")
sys.modules.setdefault("faiss", faiss)
st = types.ModuleType("sentence_transformers")
st.SentenceTransformer = object
sys.modules.setdefault("sentence_transformers", st)
hf = types.ModuleType("huggingface_hub")
hf.hf_hub_download = lambda **kwargs: ""
sys.modules.setdefault("huggingface_hub", hf)
llama = types.ModuleType("llama_cpp")
llama.Llama = object
sys.modules.setdefault("llama_cpp", llama)

import duckdb
import pandas as pd
import evoquery


class DeterministicCoreSQLTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.conn = duckdb.connect(":memory:")
        cls.conn.execute("""
            CREATE TABLE orders (
                order_id VARCHAR, order_status VARCHAR
            );
            CREATE TABLE order_items (
                order_id VARCHAR, order_item_id INTEGER, product_id VARCHAR,
                price DOUBLE, freight_value DOUBLE
            );
            CREATE TABLE order_payments (
                order_id VARCHAR, payment_value DOUBLE
            );
            CREATE TABLE products (
                product_id VARCHAR, product_category_name VARCHAR
            );
            CREATE TABLE category_translation (
                product_category_name VARCHAR,
                product_category_name_english VARCHAR
            );
            INSERT INTO orders VALUES
                ('o1', 'delivered'), ('o2', 'canceled'), ('o3', 'delivered');
            INSERT INTO order_items VALUES
                ('o1', 1, 'p1', 100, 10),
                ('o2', 2, 'p2', 50, 5),
                ('o3', 3, 'p3', 30, 3);
            INSERT INTO order_payments VALUES
                ('o1', 110), ('o2', 55), ('o3', 33);
            INSERT INTO products VALUES
                ('p1', 'computers_accessories'),
                ('p2', 'audio'),
                ('p3', 'bed_bath_table');
            INSERT INTO category_translation VALUES
                ('computers_accessories', 'computers_accessories'),
                ('audio', 'audio'),
                ('bed_bath_table', 'bed_bath_table');
        """)
        rows = []
        for table in ("orders", "order_items", "order_payments", "products", "category_translation"):
            for row in cls.conn.execute(f"DESCRIBE {table}").fetchall():
                rows.append({"table_name": table, "column_name": row[0], "data_type": row[1]})
        cls.schema = pd.DataFrame(rows)

    def run_plan(self, question, metric, groups=None):
        plan = {"metric": metric, "group_by": groups or [], "limit": 10}
        sql, params = evoquery._build_deterministic_core_sql(question, plan, self.conn)
        self.assertIsNotNone(sql, f"No deterministic SQL route for {question!r}")
        validation = evoquery.validate_sql(sql, self.schema)
        self.assertTrue(validation["valid"], validation["errors"])
        return self.conn.execute(validation["validated_sql"], params).fetchdf(), sql

    def test_order_value_has_no_invented_seller_filter(self):
        frame, sql = self.run_plan("What is the total order value including freight?", "order_value")
        self.assertAlmostEqual(frame.iloc[0, 0], 198.0)
        self.assertNotIn("your_seller_id", sql)

    def test_recorded_payments_has_no_payment_type_filter(self):
        frame, sql = self.run_plan("What are the total recorded payments?", "recorded_payments")
        self.assertAlmostEqual(frame.iloc[0, 0], 198.0)
        self.assertNotIn("payment_type", sql)

    def test_cancellation_rate_is_deterministically_routed(self):
        catalog = evoquery.load_metric_catalog()
        decision = evoquery.understand_query(
            "What is the cancellation rate?", catalog, None, None, None, None, None
        )
        self.assertEqual(decision["selected_metric"], "order_cancellation_rate")
        frame, _ = self.run_plan("What is the cancellation rate?", "order_cancellation_rate")
        self.assertAlmostEqual(frame.iloc[0, 0], 100.0 / 3.0)

    def test_sales_by_category_uses_real_product_category_join(self):
        frame, sql = self.run_plan(
            "Show sales by product category",
            "product_sales",
            ["category_translation.product_category_name_english"],
        )
        self.assertEqual(len(frame), 3)
        self.assertIn("p.product_id = oi.product_id", sql)
        self.assertIn("ct.product_category_name = p.product_category_name", sql)

    def test_electronics_filter_uses_category_values_and_correct_join(self):
        frame, sql = self.run_plan("Show total order value for electronics", "order_value")
        self.assertAlmostEqual(frame.iloc[0, 0], 165.0)
        self.assertIn("category_translation", sql)
        self.assertNotIn("product_category_name = 'Electronics'", sql)


if __name__ == "__main__":
    unittest.main()
