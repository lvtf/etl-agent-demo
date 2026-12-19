import unittest

from clean_orders import clean_orders, summarize_daily_gmv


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

    def test_summarize_daily_gmv(self):
        cleaned = [
            {"order_id": "O001", "user_id": "U101", "amount": 100.5, "order_date": "2026-12-19"},
            {"order_id": "O002", "user_id": "U102", "amount": 200.0, "order_date": "2026-12-19"},
        ]

        self.assertEqual(summarize_daily_gmv(cleaned), {"2026-12-19": 300.5})


if __name__ == "__main__":
    unittest.main()
