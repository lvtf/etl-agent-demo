import csv
from pathlib import Path
from typing import Dict, List, Union


def clean_orders(records: List[Dict[str, str]]) -> List[Dict[str, object]]:
    """清洗订单记录并返回标准化后的有效订单列表。"""
    cleaned = []
    for row in records:
        cleaned.append(
            {
                "order_id": row["order_id"].strip(),
                "user_id": row["user_id"].strip(),
                "amount": round(float(row["amount"]), 2),
                "order_date": row["order_date"].strip(),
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
    sample_path = Path(__file__).parent / "data" / "sample_orders.csv"
    raw_records = load_csv(sample_path)
    result = clean_orders(raw_records)
    print("Cleaned orders:", result)
    print("Daily GMV:", summarize_daily_gmv(result))
