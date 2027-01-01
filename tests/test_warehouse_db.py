from pathlib import Path
import sys
import tempfile
import unittest

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from etl_agent.tools.warehouse_db import (
    init_warehouse_db,
    list_tables_and_schema,
    run_readonly_sql,
    validate_readonly_sql,
)


class TestWarehouseDb(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "test_warehouse.db"
        init_warehouse_db(self.db_path, reset=True)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_list_tables_and_schema(self) -> None:
        schema = list_tables_and_schema(str(self.db_path))
        table_names = [t["table_name"] for t in schema["tables"]]
        self.assertEqual(table_names, ["dim_store", "dwd_orders"])
        counts = {t["table_name"]: t["row_count"] for t in schema["tables"]}
        self.assertEqual(counts["dim_store"], 4)
        self.assertEqual(counts["dwd_orders"], 12)

    def test_official_gmv_and_channel_breakdown(self) -> None:
        sql = """
        -- 2026-12-19 官方净 GMV 按渠道拆分
        SELECT
            s.channel,
            COUNT(DISTINCT o.order_id) AS valid_orders,
            ROUND(SUM(o.amount), 2) AS net_gmv
        FROM dwd_orders AS o
        JOIN dim_store AS s ON o.store_id = s.store_id
        WHERE o.order_date = '2026-12-19'
          AND o.is_test = 0
          AND o.status = 'paid'
        GROUP BY s.channel
        ORDER BY net_gmv DESC;
        """
        res = run_readonly_sql(sql, db_path=str(self.db_path))
        self.assertTrue(res["ok"])
        self.assertFalse(res["truncated"])
        self.assertEqual(
            res["rows"],
            [
                {"channel": "MiniProgram", "valid_orders": 2, "net_gmv": 430.0},
                {"channel": "APP", "valid_orders": 1, "net_gmv": 420.5},
                {"channel": "Offline", "valid_orders": 1, "net_gmv": 150.0},
            ],
        )
        total_gmv = round(sum(r["net_gmv"] for r in res["rows"]), 2)
        self.assertEqual(total_gmv, 1000.5)

    def test_with_cte_query_allowed(self) -> None:
        sql = """
        WITH daily AS (
            SELECT order_date, ROUND(SUM(amount), 2) AS net_gmv
            FROM dwd_orders
            WHERE is_test = 0 AND status = 'paid'
            GROUP BY order_date
        )
        SELECT order_date, net_gmv FROM daily ORDER BY order_date
        """
        res = run_readonly_sql(sql, db_path=str(self.db_path))
        self.assertTrue(res["ok"])
        self.assertEqual(
            res["rows"],
            [
                {"order_date": "2026-12-18", "net_gmv": 500.0},
                {"order_date": "2026-12-19", "net_gmv": 1000.5},
            ],
        )

    def test_security_blocks_write_and_multi_statement_sql(self) -> None:
        dangerous_queries = [
            "",
            "   ",
            "DROP TABLE dwd_orders",
            "DELETE FROM dwd_orders WHERE is_test = 1",
            "UPDATE dwd_orders SET amount = 0",
            "INSERT INTO dim_store VALUES ('S99', 'x', 'x', 'APP')",
            "PRAGMA table_info(dwd_orders)",
            "SELECT * FROM dwd_orders; DROP TABLE dwd_orders;",
            "WITH x AS (SELECT 1) DELETE FROM dwd_orders",
        ]
        for sql in dangerous_queries:
            with self.assertRaises(ValueError, msg=f"Should block: {sql}"):
                validate_readonly_sql(sql)
            res = run_readonly_sql(sql, db_path=str(self.db_path))
            self.assertFalse(res["ok"])

    def test_max_rows_truncation(self) -> None:
        res = run_readonly_sql(
            "SELECT order_id FROM dwd_orders ORDER BY order_id",
            db_path=str(self.db_path),
            max_rows=3,
        )
        self.assertTrue(res["ok"])
        self.assertTrue(res["truncated"])
        self.assertEqual(res["row_count"], 3)


if __name__ == "__main__":
    unittest.main()
