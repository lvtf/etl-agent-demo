import csv
import math
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Union


def _normalize_date(raw_date: str) -> Optional[str]:
    """将日期字符串标准化为 YYYY-MM-DD 格式，无法解析时返回 None。"""
    value = raw_date.strip()
    if not value:
        return None
    for fmt in ("%Y-%m-%d", "%Y/%m/%d"):
        try:
            return datetime.strptime(value, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


def clean_orders(records: List[Dict[str, str]]) -> List[Dict[str, object]]:
    """清洗订单记录并返回标准化后的有效订单列表。"""
    cleaned = []
    for row in records:
        raw_amount = (row.get("amount") or "").strip()
        if not raw_amount:
            continue
        try:
            amount = float(raw_amount)
        except ValueError:
            continue
        if not math.isfinite(amount) or amount <= 0:
            continue

        order_date = _normalize_date(row.get("order_date") or "")
        if order_date is None:
            continue

        cleaned.append(
            {
                "order_id": (row.get("order_id") or "").strip(),
                "user_id": (row.get("user_id") or "").strip(),
                "amount": round(amount, 2),
                "order_date": order_date,
            }
        )
    return cleaned


def summarize_daily_gmv(cleaned_records: List[Dict[str, object]]) -> Dict[str, float]:
    """按日期汇总 GMV。"""
    summary: Dict[str, float] = {}
    for row in cleaned_records:
        dt = str(row["order_date"])
        summary[dt] = round(summary.get(dt, 0.0) + float(row["amount"]), 2)
    return summary


def load_csv(csv_path: Union[str, Path]) -> List[Dict[str, str]]:
    with open(csv_path, mode="r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


if __name__ == "__main__":
    sample_path = Path(__file__).resolve().parents[3] / "data" / "sample_orders.csv"
    raw_records = load_csv(sample_path)
    result = clean_orders(raw_records)
    print("Cleaned orders:", result)
    print("Daily GMV:", summarize_daily_gmv(result))
