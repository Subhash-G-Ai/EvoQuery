import sys
import types
import unittest
from unittest import mock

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
                order_id VARCHAR, order_status VARCHAR,
                order_purchase_timestamp TIMESTAMP
            );
            CREATE TABLE sellers (
                seller_id VARCHAR, seller_city VARCHAR, seller_state VARCHAR,
                seller_zip_code_prefix VARCHAR
            );
            CREATE TABLE order_items (
                order_id VARCHAR, order_item_id INTEGER, product_id VARCHAR,
                seller_id VARCHAR, price DOUBLE, freight_value DOUBLE
            );
            CREATE TABLE order_payments (
                order_id VARCHAR, payment_value DOUBLE, payment_type VARCHAR
            );
            CREATE TABLE products (
                product_id VARCHAR, product_category_name VARCHAR
            );
            CREATE TABLE category_translation (
                product_category_name VARCHAR,
                product_category_name_english VARCHAR
            );
            CREATE TABLE order_reviews (review_id VARCHAR, order_id VARCHAR, review_score INTEGER);
            INSERT INTO orders VALUES
                ('o1', 'delivered', TIMESTAMP '2018-01-15 10:00:00'),
                ('o2', 'canceled', TIMESTAMP '2018-01-20 10:00:00'),
                ('o3', 'delivered', TIMESTAMP '2018-02-10 10:00:00');
            INSERT INTO sellers VALUES
                ('s1', 'city_a', 'ST', '10001'),
                ('s2', 'city_b', 'ST', '10002');
            INSERT INTO order_items VALUES
                ('o1', 1, 'p1', 's1', 100, 10),
                ('o2', 2, 'p2', 's1', 50, 5),
                ('o3', 3, 'p3', 's2', 30, 3);
            INSERT INTO order_payments VALUES
                ('o1', 110, 'credit_card'),
                ('o2', 55, 'boleto'),
                ('o3', 33, 'credit_card');
            INSERT INTO products VALUES
                ('p1', 'computers_accessories'),
                ('p2', 'audio'),
                ('p3', 'bed_bath_table');
            INSERT INTO category_translation VALUES
                ('computers_accessories', 'computers_accessories'),
                ('audio', 'audio'),
                ('bed_bath_table', 'bed_bath_table');
            INSERT INTO order_reviews VALUES
                ('r1', 'o1', 5), ('r2', 'o2', 3), ('r3', 'o3', 4);
        """)
        rows = []
        for table in ("orders", "order_items", "order_payments", "products", "category_translation", "sellers", "order_reviews"):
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

    def test_failed_payment_status_is_reported_as_unavailable(self):
        decision = evoquery.understand_query(
            "give me the percentage of payments that are failed",
            pd.DataFrame(columns=["metric_name", "description", "sql_expression"]),
            None, None, None, None, None,
        )
        self.assertEqual(decision["status"], "unsupported")
        self.assertIn("does not record whether a payment succeeded or failed", decision["reason"])
        self.assertIn("not a reliable substitute", decision["reason"])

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
        questions = [
            "What is the cancellation rate?",
            "what is the percentage of cancelled orders",
            "What percentage of orders were canceled?",
            "Show the share of orders that were cancelled",
            "Give me the cancellation percentage",
        ]
        for question in questions:
            with self.subTest(question=question):
                decision = evoquery.understand_query(
                    question, catalog, None, None, None, None, None
                )
                self.assertEqual(decision["selected_metric"], "order_cancellation_rate")
        frame, _ = self.run_plan("What is the percentage of cancelled orders?", "order_cancellation_rate")
        self.assertAlmostEqual(frame.iloc[0, 0], 100.0 / 3.0)

    def test_sales_by_category_uses_real_product_category_join(self):
        frame, sql = self.run_plan(
            "Show sales by product category",
            "product_sales",
            ["category_translation.product_category_name_english"],
        )
        self.assertEqual(len(frame), 3)
        self.assertIn("oi.product_id = p.product_id", sql)
        self.assertIn("p.product_category_name = ct.product_category_name", sql)

    def test_average_order_value_averages_per_order_totals(self):
        catalog = evoquery.load_metric_catalog()
        decision = evoquery.understand_query(
            "What is the average order value?", catalog, None, None, None, None, None
        )
        self.assertEqual(decision["selected_metric"], "average_order_value")
        frame, sql = self.run_plan("What is the average order value?", "average_order_value")
        self.assertAlmostEqual(frame.iloc[0, 0], 66.0)
        self.assertIn("GROUP BY oi.order_id", sql)

    def test_payment_type_frequency_routes_and_ranks_transaction_counts(self):
        catalog = evoquery.load_metric_catalog()
        decision = evoquery.understand_query(
            "Which payment type was used most frequently?", catalog, None, None, None, None, None
        )
        self.assertEqual(decision["selected_metric"], "payment_type_frequency")
        frame, sql = self.run_plan(
            "Which payment type was used most frequently?", "payment_type_frequency"
        )
        self.assertEqual(frame.iloc[0]["payment_type"], "credit_card")
        self.assertEqual(frame.iloc[0]["payment_count"], 2)
        self.assertIn("GROUP BY payment_type", sql)

    def test_ambiguous_top_sellers_requests_ranking_measure(self):
        catalog = evoquery.load_metric_catalog()
        for question in ("give me the top 5 sellers", "Show the best sellers"):
            with self.subTest(question=question):
                decision = evoquery.understand_query(
                    question, catalog, None, None, None, None, None
                )
                self.assertEqual(decision["status"], "clarification_required")
                self.assertIn("revenue or by number of orders", decision["clarification_question"])
                self.assertEqual(
                    {option["metric_name"] for option in decision["options"]},
                    {"sales_per_seller", "seller_order_count"},
                )

    def test_unknown_question_without_embedding_returns_controlled_message(self):
        catalog = evoquery.load_metric_catalog()
        decision = evoquery.understand_query(
            "Tell me something unrelated to the available analytics",
            catalog, None, None, None, None, None,
        )
        self.assertEqual(decision["status"], "insufficient_information")
        self.assertIn("retrieval model", decision["reason"])

    def test_metric_resolver_covers_common_business_intents(self):
        catalog = evoquery.load_metric_catalog()
        cases = {
            "Show total item sales": ("clear", "gross_item_sales"),
            "Show delivered sales": ("clear", "delivered_item_sales"),
            "Show revenue by product category": ("clear", "product_sales"),
            "Show the top 10 selling products": ("clear", "top_selling_products"),
            "Show the top sellers by revenue": ("clear", "sales_per_seller"),
            "Which sellers have the most orders?": ("clear", "seller_order_count"),
            "What is the average order value?": ("clear", "average_order_value"),
            "Which payment type is most popular?": ("clear", "payment_type_frequency"),
            "Show total sales": ("clarification_required", None),
        }
        for question, expected in cases.items():
            with self.subTest(question=question):
                decision = evoquery.understand_query(
                    question, catalog, None, None, None, None, None
                )
                self.assertEqual(decision["status"], expected[0], decision)
                if expected[1]:
                    self.assertEqual(decision["selected_metric"], expected[1])

    def test_llm_sql_validation_failure_gets_one_bounded_repair(self):
        catalog = evoquery.load_metric_catalog()
        relationships = pd.DataFrame([
            {
                "child_table": child,
                "child_column": f"{child}.{child_col}",
                "parent_table": parent,
                "parent_column": f"{parent}.{parent_col}",
                "join_condition": f"{child}.{child_col} = {parent}.{parent_col}",
            }
            for child, child_col, parent, parent_col in evoquery.RELATIONSHIPS
        ])
        with mock.patch.object(
            evoquery, "generate_sql_with_llm",
            return_value="SELECT missing_column FROM order_reviews",
        ), mock.patch.object(
            evoquery, "repair_sql_with_llm",
            return_value="SELECT COUNT(*) AS review_count FROM order_reviews",
        ) as repair:
            result = evoquery.execute_question(
                "How many reviews are there?", "review_count",
                self.conn, catalog, self.schema, relationships, None, object(),
            )
        self.assertEqual(result["status"], "success", result)
        self.assertEqual(int(result["result"].iloc[0]["review_count"]), 3)
        repair.assert_called_once()

    def test_execute_question_runs_seller_queries_end_to_end_without_llm(self):
        catalog = evoquery.load_metric_catalog()
        relationships = pd.DataFrame([
            {
                "child_table": child,
                "child_column": f"{child}.{child_col}",
                "parent_table": parent,
                "parent_column": f"{parent}.{parent_col}",
                "join_condition": f"{child}.{child_col} = {parent}.{parent_col}",
            }
            for child, child_col, parent, parent_col in evoquery.RELATIONSHIPS
        ])

        revenue = evoquery.execute_question(
            "Show the top 5 sellers by revenue", "sales_per_seller",
            self.conn, catalog, self.schema, relationships, None, None,
        )
        self.assertEqual(revenue["status"], "success", revenue)
        self.assertEqual(revenue["result"].iloc[0]["seller_id"], "s1")
        self.assertAlmostEqual(revenue["result"].iloc[0]["seller_revenue"], 150.0)

        order_volume = evoquery.execute_question(
            "Show the top 5 sellers by number of orders", "seller_order_count",
            self.conn, catalog, self.schema, relationships, None, None,
        )
        self.assertEqual(order_volume["status"], "success", order_volume)
        self.assertEqual(order_volume["result"].iloc[0]["seller_id"], "s1")
        self.assertEqual(order_volume["result"].iloc[0]["order_count"], 2)
        self.assertEqual(order_volume["plan"]["group_by"], ["sellers.seller_id"])

    def test_resolver_handles_common_seller_question_paraphrases(self):
        catalog = evoquery.load_metric_catalog()
        questions = [
            "Who are the highest revenue sellers?",
            "Rank vendors by sales",
            "Which sellers processed the most orders?",
            "Show vendors with the highest order volume",
        ]
        for question in questions:
            with self.subTest(question=question):
                decision = evoquery.understand_query(
                    question, catalog, None, None, None, None, None
                )
                self.assertEqual(decision["status"], "clear", decision)
                expected = (
                    "seller_order_count"
                    if "order" in question.lower() or "volume" in question.lower()
                    else "sales_per_seller"
                )
                self.assertEqual(decision["selected_metric"], expected)

    def test_top_sellers_by_revenue_uses_valid_grouping(self):
        catalog = evoquery.load_metric_catalog()
        decision = evoquery.understand_query(
            "Show the top 10 sellers by revenue", catalog, None, None, None, None, None
        )
        self.assertEqual(decision["selected_metric"], "sales_per_seller")
        sql, params = evoquery._build_deterministic_seller_revenue_sql(
            "Show the top 10 sellers by revenue",
            {"metric": "sales_per_seller", "limit": 10},
        )
        validation = evoquery.validate_sql(sql, self.schema)
        self.assertTrue(validation["valid"], validation["errors"])
        frame = self.conn.execute(validation["validated_sql"], params).fetchdf()
        self.assertEqual(frame.iloc[0]["seller_id"], "s1")
        self.assertAlmostEqual(frame.iloc[0]["seller_revenue"], 150.0)
        self.assertIn("GROUP BY s.seller_id, s.seller_city, s.seller_state", sql)
        self.assertNotIn("seller_zip_code_prefix", sql)

    def test_electronics_filter_uses_category_values_and_correct_join(self):
        frame, sql = self.run_plan("Show total order value for electronics", "order_value")
        self.assertAlmostEqual(frame.iloc[0, 0], 165.0)
        self.assertIn("category_translation", sql)
        self.assertNotIn("product_category_name = 'Electronics'", sql)

    def test_monthly_time_series_groups_by_period_not_aggregate(self):
        plan = {
            "metric": "gross_item_sales",
            "metric_expression": "SUM(oi.price)",
            "group_by": ["DATE_TRUNC('month', orders.order_purchase_timestamp)"],
        }
        built = evoquery._build_deterministic_time_series_sql(
            "Show monthly electronics sales in 2018", plan, self.conn
        )
        self.assertIsNotNone(built)
        sql, params = built
        validation = evoquery.validate_sql(sql, self.schema)
        self.assertTrue(validation["valid"], validation["errors"])
        frame = self.conn.execute(validation["validated_sql"], params).fetchdf()
        self.assertEqual(len(frame), 1)
        self.assertEqual(list(frame["metric_value"]), [150.0])
        self.assertIn("IN (?, ?)", sql)
        self.assertIn("GROUP BY 1", sql)
        self.assertNotIn("GROUP BY 2", sql)

    def test_category_month_time_series_groups_by_both_dimensions(self):
        plan = {
            "metric": "product_sales",
            "metric_expression": "SUM(oi.price)",
            "group_by": [
                "category_translation.product_category_name_english",
                "DATE_TRUNC('month', orders.order_purchase_timestamp)",
            ],
        }
        built = evoquery._build_deterministic_time_series_sql(
            "Show monthly sales by category in 2018", plan, self.conn
        )
        self.assertIsNotNone(built)
        sql, params = built
        validation = evoquery.validate_sql(sql, self.schema)
        self.assertTrue(validation["valid"], validation["errors"])
        frame = self.conn.execute(validation["validated_sql"], params).fetchdf()
        self.assertEqual(len(frame), 3)
        self.assertIn("GROUP BY 1, 2", sql)


if __name__ == "__main__":
    unittest.main()
