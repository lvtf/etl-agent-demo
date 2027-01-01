from pathlib import Path
import sys
import unittest

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from etl_agent.tools.clean_orders import clean_orders, load_csv, summarize_daily_gmv


class TestCleanOrders(unittest.TestCase):
    def test_clean_orders_normal_records(self):
        raw = [
            {"order_id": "O001", "user_id": "U101", "amount": "100.5", "order_date": "2026-12-19"},
            {"order_id": "O002", "user_id": "U102", "amount": "200.0", "order_date": "2026-12-19"},
        ]

        cleaned = clean_orders(raw)

        self.assertEqual(len(cleaned), 2)
        self.assertEqual(cleaned[0]["amount"], 100.5)
        self.assertEqual(cleaned[1]["order_date"], "2026-12-19")

    def test_clean_orders_filters_invalid_amounts(self):
        raw = [
            {"order_id": "O001", "user_id": "U101", "amount": "120.50", "order_date": "2026-12-19"},
            {"order_id": "O002", "user_id": "U102", "amount": "-35.00", "order_date": "2026-12-19"},
            {"order_id": "O003", "user_id": "U103", "amount": "", "order_date": "2026-12-19"},
            {"order_id": "O004", "user_id": "U104", "amount": "   ", "order_date": "2026-12-19"},
            {"order_id": "O005", "user_id": "U105", "amount": "0", "order_date": "2026-12-19"},
            {"order_id": "O006", "user_id": "U106", "amount": "0.00", "order_date": "2026-12-19"},
            {"order_id": "O007", "user_id": "U107", "amount": "abc", "order_date": "2026-12-19"},
            {"order_id": "O008", "user_id": "U108", "amount": "nan", "order_date": "2026-12-19"},
            {"order_id": "O009", "user_id": "U109", "amount": "inf", "order_date": "2026-12-19"},
        ]

        cleaned = clean_orders(raw)

        self.assertEqual(len(cleaned), 1)
        self.assertEqual(cleaned[0]["order_id"], "O001")
        self.assertEqual(cleaned[0]["amount"], 120.5)

    def test_clean_orders_normalizes_date_format(self):
        raw = [
            {"order_id": "O001", "user_id": "U101", "amount": "120.50", "order_date": "2026-12-19"},
            {"order_id": "O002", "user_id": "U102", "amount": "88.00", "order_date": "2026/12/19"},
            {"order_id": "O003", "user_id": "U103", "amount": "15.00", "order_date": " 2026/1/5 "},
            {"order_id": "O004", "user_id": "U104", "amount": "20.00", "order_date": "invalid-date"},
            {"order_id": "O005", "user_id": "U105", "amount": "30.00", "order_date": ""},
        ]

        cleaned = clean_orders(raw)

        self.assertEqual(len(cleaned), 3)
        self.assertEqual([r["order_date"] for r in cleaned], ["2026-12-19", "2026-12-19", "2026-01-05"])
        self.assertEqual(summarize_daily_gmv(cleaned), {"2026-12-19": 208.5, "2026-01-05": 15.0})

    def test_sample_orders_csv_clean_and_summarize(self):
        sample_path = Path(__file__).resolve().parent.parent / "data" / "sample_orders.csv"
        raw = load_csv(sample_path)

        cleaned = clean_orders(raw)
        daily_gmv = summarize_daily_gmv(cleaned)

        self.assertEqual([r["order_id"] for r in cleaned], ["O001", "O005", "O006"])
        self.assertEqual(daily_gmv, {"2026-12-19": 208.5, "2026-12-20": 45.25})

    def test_summarize_daily_gmv(self):
        cleaned = [
            {"order_id": "O001", "user_id": "U101", "amount": 100.5, "order_date": "2026-12-19"},
            {"order_id": "O002", "user_id": "U102", "amount": 200.0, "order_date": "2026-12-19"},
        ]

        self.assertEqual(summarize_daily_gmv(cleaned), {"2026-12-19": 300.5})


if __name__ == "__main__":
    unittest.main()
