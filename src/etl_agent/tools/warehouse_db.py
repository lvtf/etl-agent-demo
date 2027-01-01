"""迷你本地数仓（SQLite）与安全只读 SQL 查询工具模块。

用途:
    1. 初始化本地 SQLite 数仓 data/warehouse.db（包含订单事实表 dwd_orders 与门店维度表 dim_store）；
    2. 提供给 Text-to-SQL Agent 调用的两个只读工具函数:
       - list_tables_and_schema(): 查看数仓表清单、字段定义与样例行；
       - run_readonly_sql(sql): 只读安全执行单条 SELECT/WITH 查询（拦截写操作与多语句，并限制最大返回行数）。
"""

import re
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "warehouse.db"
MAX_RETURN_ROWS = 50

_FORBIDDEN_SQL_PATTERN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|DETACH|PRAGMA|VACUUM|REINDEX)\b",
    re.IGNORECASE,
)

DIM_STORE_SEED: List[Tuple[str, str, str, str]] = [
    ("S01", "北京朝阳旗舰店", "北京", "APP"),
    ("S02", "上海静安小程序店", "上海", "MiniProgram"),
    ("S03", "北京海淀线下店", "北京", "Offline"),
    ("S04", "深圳南山小程序店", "深圳", "MiniProgram"),
]

DWD_ORDERS_SEED: List[Tuple[str, str, str, str, float, str, int]] = [
    # 2026-12-18（用于环比对比，净 GMV = 500.00，退款额 = 100.00）
    ("ORD1001", "2026-12-18", "U01", "S01", 300.00, "paid", 0),
    ("ORD1002", "2026-12-18", "U02", "S02", 200.00, "paid", 0),
    ("ORD1003", "2026-12-18", "U03", "S03", 100.00, "refunded", 0),
    ("ORD1004", "2026-12-18", "U99", "S01", 9999.00, "paid", 1),  # 测试单，口径要求排除
    # 2026-12-19（主力验证日，净 GMV = 1000.50，退款额 = 120.00）
    ("ORD2001", "2026-12-19", "U01", "S01", 420.50, "paid", 0),
    ("ORD2002", "2026-12-19", "U04", "S02", 180.00, "paid", 0),
    ("ORD2003", "2026-12-19", "U05", "S04", 250.00, "paid", 0),
    ("ORD2004", "2026-12-19", "U02", "S03", 150.00, "paid", 0),
    ("ORD2005", "2026-12-19", "U06", "S01", 120.00, "refunded", 0),
    ("ORD2006", "2026-12-19", "U07", "S02", 88.00, "cancelled", 0),
    ("ORD2007", "2026-12-19", "U08", "S04", 60.00, "unpaid", 0),
    ("ORD2008", "2026-12-19", "U99", "S01", 8888.00, "paid", 1),  # 压测测试单，口径要求排除
]


def init_warehouse_db(db_path: Union[str, Path] = DEFAULT_DB_PATH, reset: bool = True) -> Path:
    """创建并填充本地 SQLite 迷你数仓（幂等）。"""
    path = Path(db_path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(path))
    try:
        cur = conn.cursor()
        if reset:
            cur.execute("DROP TABLE IF EXISTS dwd_orders")
            cur.execute("DROP TABLE IF EXISTS dim_store")

        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS dim_store (
                store_id TEXT PRIMARY KEY,
                store_name TEXT NOT NULL,
                city TEXT NOT NULL,
                channel TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS dwd_orders (
                order_id TEXT PRIMARY KEY,
                order_date TEXT NOT NULL,
                user_id TEXT NOT NULL,
                store_id TEXT NOT NULL,
                amount REAL NOT NULL,
                status TEXT NOT NULL,
                is_test INTEGER NOT NULL,
                FOREIGN KEY (store_id) REFERENCES dim_store(store_id)
            )
            """
        )

        if reset:
            cur.executemany(
                "INSERT INTO dim_store (store_id, store_name, city, channel) VALUES (?, ?, ?, ?)",
                DIM_STORE_SEED,
            )
            cur.executemany(
                """
                INSERT INTO dwd_orders (order_id, order_date, user_id, store_id, amount, status, is_test)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                DWD_ORDERS_SEED,
            )
        conn.commit()
    finally:
        conn.close()

    return path


def _strip_sql_comments(sql: str) -> str:
    """移除 SQL 中的单行与多行注释，用于安全关键字检查。"""
    no_block = re.sub(r"/\*.*?\*/", " ", sql, flags=re.DOTALL)
    no_line = re.sub(r"--[^\n]*", " ", no_block)
    return no_line.strip()


def validate_readonly_sql(sql: str) -> str:
    """校验 SQL 必须为单条只读 SELECT/WITH 查询，不合规则抛出 ValueError。"""
    if not isinstance(sql, str) or not sql.strip():
        raise ValueError("SQL 语句不能为空。")

    cleaned = _strip_sql_comments(sql)
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()

    if not cleaned:
        raise ValueError("SQL 语句不能为空。")

    if ";" in cleaned:
        raise ValueError("安全拦截：禁止一次执行多条 SQL 语句（检测到多余分号）。")

    if not re.match(r"^(SELECT|WITH)\b", cleaned, re.IGNORECASE):
        raise ValueError("安全拦截：只允许执行 SELECT 或 WITH 开头的只读查询语句。")

    forbidden_match = _FORBIDDEN_SQL_PATTERN.search(cleaned)
    if forbidden_match:
        raise ValueError(
            f"安全拦截：检测到禁止的写操作或管理关键字 `{forbidden_match.group(1).upper()}`。"
        )

    return sql.strip().rstrip(";").strip()


def _connect_readonly(db_path: Union[str, Path]) -> sqlite3.Connection:
    path = Path(db_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"数仓数据库文件不存在: {path}，请先运行 warehouse_db.py 初始化。")
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def list_tables_and_schema(db_path: Optional[str] = None) -> Dict[str, Any]:
    """查看本地迷你数仓中的所有表名、字段定义、总行数以及前 3 条样例数据。

    Args:
        db_path: 可选数据库路径，默认使用项目内置的 data/warehouse.db。
    """
    target_path = Path(db_path).resolve() if db_path else DEFAULT_DB_PATH
    conn = _connect_readonly(target_path)
    try:
        cur = conn.cursor()
        tables_rows = cur.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        tables: List[Dict[str, Any]] = []
        for row in tables_rows:
            table_name = row["name"]
            cols = [
                {
                    "name": col["name"],
                    "type": col["type"],
                    "notnull": bool(col["notnull"]),
                    "primary_key": bool(col["pk"]),
                }
                for col in cur.execute(f'PRAGMA table_info("{table_name}")').fetchall()
            ]
            row_count = cur.execute(f'SELECT COUNT(*) AS cnt FROM "{table_name}"').fetchone()["cnt"]
            sample_rows = [
                dict(r)
                for r in cur.execute(f'SELECT * FROM "{table_name}" LIMIT 3').fetchall()
            ]
            tables.append(
                {
                    "table_name": table_name,
                    "row_count": row_count,
                    "columns": cols,
                    "sample_rows": sample_rows,
                }
            )
        return {
            "db_path": str(target_path),
            "table_count": len(tables),
            "tables": tables,
        }
    finally:
        conn.close()


def run_readonly_sql(
    sql: str,
    db_path: Optional[str] = None,
    max_rows: int = MAX_RETURN_ROWS,
) -> Dict[str, Any]:
    """以只读模式安全执行单条 SELECT/WITH SQL 查询，返回字段列表与结果行。

    Args:
        sql: 要执行的 SQLite SELECT 或 WITH 只读查询语句。
        db_path: 可选数据库路径，默认使用项目内置的 data/warehouse.db。
        max_rows: 最大返回行数（默认 50，防止大结果集撑爆上下文）。
    """
    try:
        safe_sql = validate_readonly_sql(sql)
    except ValueError as exc:
        return {"ok": False, "error": str(exc), "executed_sql": sql}

    target_path = Path(db_path).resolve() if db_path else DEFAULT_DB_PATH
    conn = _connect_readonly(target_path)
    try:
        cur = conn.cursor()
        cur.execute(safe_sql)
        columns = [desc[0] for desc in (cur.description or [])]
        fetched = cur.fetchmany(max_rows + 1)
        truncated = len(fetched) > max_rows
        rows = [dict(r) for r in fetched[:max_rows]]
        return {
            "ok": True,
            "executed_sql": safe_sql,
            "columns": columns,
            "row_count": len(rows),
            "truncated": truncated,
            "rows": rows,
        }
    except sqlite3.Error as exc:
        return {
            "ok": False,
            "error": f"SQL 执行错误: {exc}",
            "executed_sql": safe_sql,
        }
    finally:
        conn.close()


if __name__ == "__main__":
    created = init_warehouse_db(reset=True)
    print(f"✅ 迷你数仓初始化完成: {created}")
    schema = list_tables_and_schema()
    for t in schema["tables"]:
        print(f"- {t['table_name']} ({t['row_count']} 行)")
