#!/usr/bin/env python3
"""独立极简学习实验（进阶版）：本机 Ollama (bge-m3) + SQLite FTS5 + sqlite-vec 混合检索（Hybrid Search + RRF）。

设计目标（数仓视角）:
    1. 不改动现有 DE/DA 服务代码，在独立脚本里完整对比 3 种检索方式：
       - 路径 A：纯向量语义召回（sqlite-vec 余弦距离）—— 擅长“换种说法/大白话”理解意思；
       - 路径 B：纯关键词全文检索（SQLite FTS5 + BM25）—— 擅长精确表名、字段名、订单号、术语；
       - 路径 C：混合检索（RRF 倒数排名融合）—— 同时融合两张榜单，消除余弦距离与 BM25 量纲差异。
    2. 三张表分工清晰（全部在一个 SQLite 文件/内存库里，事务原子写入）：
       - knowledge_docs（业务主表）：存原文、分类、表名、标题、业务别名（类似 ODS/DWD 明细表）。
       - vec_knowledge（sqlite-vec 虚拟表）：存 1024 维向量索引（语义检索层）。
       - fts_knowledge（SQLite FTS5 虚拟表）：存倒排分词索引（关键词检索层）。
       三张表通过相同的 rowid = knowledge_docs.id 强绑定！

运行方式:
    .venv/bin/python demo_sqlite_vec.py
    .venv/bin/python demo_sqlite_vec.py --query "is_test 字段怎么用？"
"""

import argparse
import hashlib
import json
import math
import os
import re
import sqlite3
import struct
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

import sqlite_vec

OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
DEFAULT_EMBED_MODEL = os.environ.get("OLLAMA_EMBED_MODEL", "bge-m3")
MOCK_VECTOR_DIM = 16
RRF_K = 60  # 工业界常用的 RRF 平滑常数（防止 Top-1 权重过度垄断）


# ---------------------------------------------------------------------------
# 1. 预置 5 条贴近本项目的数仓 / ETL 实战经验记录（新增 aliases 业务别名字段）
# ---------------------------------------------------------------------------
SAMPLE_KNOWLEDGE_DOCS: List[Dict[str, str]] = [
    {
        "category": "指标口径",
        "table_name": "dwd_orders",
        "title": "成交净 GMV 官方统计口径",
        "aliases": "营业额 销售额 成交额 净GMV 内部测试单 压测单 刷单 假单 过滤 剔除 is_test",
        "content": (
            "官方默认 GMV 指成交净 GMV，基于 dwd_orders 计算 ROUND(SUM(amount), 2)，"
            "必须严格排除 is_test = 1 的内部测试/压测单，并剔除 amount <= 0 的异常或退款记录。"
        ),
        "created_at": "2026-12-19",
    },
    {
        "category": "ETL质检",
        "table_name": "raw_orders",
        "title": "2026-12-19 批次脏数据告警与可用性结论",
        "aliases": "脏数据 异常订单 负金额 空金额 0元订单 数据可信 可用性 O002 O003 O004 clean_orders.py",
        "content": (
            "2026-12-19 批次 raw_orders 共 6 条订单中出现 3 条脏数据（占比 50%：负金额 O002、"
            "空金额 O003、0 元 O004），已核验 clean_orders.py 清洗脚本安全拦截，下游 dwd_orders "
            "净 GMV（1000.50 元）依然准确可信，业务可正常使用。"
        ),
        "created_at": "2026-12-19",
    },
    {
        "category": "表规范",
        "table_name": "raw_orders -> dwd_orders",
        "title": "order_date 日期格式不统一导致分区漏数风险",
        "aliases": "日期格式 斜杠日期 YYYY-MM-DD 按天筛选 分区过滤 漏数 少查数据 order_date",
        "content": (
            "上游 raw_orders 的 order_date 字段偶发混入斜杠格式（如 2026/12/19），"
            "入库 dwd_orders 前必须在清洗层统一标准化为 YYYY-MM-DD 字符串，"
            "否则下游按 order_date = '2026-12-19' 等值过滤会悄悄漏掉记录。"
        ),
        "created_at": "2026-12-20",
    },
    {
        "category": "调度排障",
        "table_name": "dws_channel_gmv_di",
        "title": "T+1 凌晨汇总任务结果偏低排查手册",
        "aliases": "T+1 调度任务 汇总偏低 延迟产出 空跑 半跑 重跑 补数 分区完成标记 dws_channel_gmv_di",
        "content": (
            "若每日 T+1 凌晨汇总表数据显著偏低，优先检查上游明细表是否延迟产出导致任务空跑或半跑；"
            "补数重跑前需先核对上游分区完成标记，切忌直接覆盖历史分区。"
        ),
        "created_at": "2026-12-21",
    },
    {
        "category": "渠道归因",
        "table_name": "dwd_orders",
        "title": "渠道维表关联缺失导致大盘总额对不上",
        "aliases": "渠道拆解 未打标渠道 自然流量 organic LEFT JOIN INNER JOIN 大盘对不上 总额偏小",
        "content": (
            "按渠道拆解指标时，dwd_orders 与渠道维表必须使用 LEFT JOIN 并将空值 COALESCE 为 organic，"
            "严禁直接 INNER JOIN，否则未打标订单会被静默丢弃，导致分渠道加总小于大盘总额。"
        ),
        "created_at": "2026-12-22",
    },
]

# 4 个典型测试问题：覆盖“跨词语义 / 大白话+业务别名 / 规范问法 / 精确字段与订单号”
DEFAULT_DEMO_QUERIES: List[str] = [
    "昨天大盘交易额突然少了一半，是不是数据脏了不能用？",
    "怎么把内部刷的假单从营业额报表里过滤掉？",
    "日期写法不规范会不会让按天筛选少查出数据？",
    "O002 这笔异常单在哪个批次被拦截了？",
]


# ---------------------------------------------------------------------------
# 2. 轻量中英文分词（零外部依赖，给 SQLite FTS5 用）
# ---------------------------------------------------------------------------
_ASCII_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")


def tokenize_for_fts(text: str) -> List[str]:
    """生成 FTS5 检索词：保留完整英文/数字/SQL 标识符，同时对中文按 2-gram 切分。

    为什么这么做？
        SQLite 内置的 unicode61 分词器只按空格/标点切词，无法直接切分连续中文句子；
        使用“英文/字段原词 + 中文二元组 (Bigram)”无需安装 jieba 等额外包，
        就能让 FTS5 同时精准匹配 `dwd_orders` / `O002` / `is_test` 和 `假单` / `刷单` / `漏数`。
    """
    tokens: List[str] = []
    seen = set()

    # 1) 提取完整英文/数字/下划线标识符（转小写，便于大小写不敏感匹配）
    for m in _ASCII_TOKEN_RE.findall(text):
        tok = m.lower()
        if tok and tok not in seen:
            seen.add(tok)
            tokens.append(tok)

    # 2) 对连续中文做 2-gram 切分（例如“刷的假单” -> “刷的”、“的假”、“假单”）
    for run in _CJK_RUN_RE.findall(text):
        if len(run) == 1:
            if run not in seen:
                seen.add(run)
                tokens.append(run)
        else:
            for i in range(len(run) - 1):
                bg = run[i : i + 2]
                if bg not in seen:
                    seen.add(bg)
                    tokens.append(bg)
    return tokens


# ---------------------------------------------------------------------------
# 3. 本机直连 Ollama 工具（绕过系统代理）与独立 embed(text) 函数
# ---------------------------------------------------------------------------
def _direct_http_opener() -> urllib.request.OpenerDirector:
    """绕过系统代理，确保 127.0.0.1 本机请求直连 Ollama。"""
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def is_ollama_model_ready(model_name: str = DEFAULT_EMBED_MODEL, timeout_sec: float = 3.0) -> Tuple[bool, List[str]]:
    """探测本机 Ollama 是否在线，以及指定向量模型是否已下载完成。"""
    url = f"{OLLAMA_BASE_URL}/api/tags"
    req = urllib.request.Request(url, method="GET")
    try:
        with _direct_http_opener().open(req, timeout=timeout_sec) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return False, []

    installed = [str(m.get("name", "")) for m in payload.get("models", []) if isinstance(m, dict)]
    target_base = model_name.split(":")[0]
    ready = any(name == model_name or name.split(":")[0] == target_base for name in installed)
    return ready, installed


def _mock_embed(text: str, dim: int = MOCK_VECTOR_DIM) -> List[float]:
    """本地确定性占位向量（仅在 bge-m3 未就绪或 --mock 时使用）。"""
    vec = [0.0] * dim
    for ch in text.strip():
        digest = hashlib.sha256(ch.encode("utf-8")).digest()
        idx = digest[0] % dim
        sign = 1.0 if (digest[1] % 2 == 0) else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [round(v / norm, 6) for v in vec]


def _ollama_embed(text: str, model_name: str = DEFAULT_EMBED_MODEL, timeout_sec: float = 60.0) -> List[float]:
    """调用本机 Ollama /api/embed 接口，将中文文本转为真实语义浮点向量。"""
    url = f"{OLLAMA_BASE_URL}/api/embed"
    body = json.dumps({"model": model_name, "input": text}, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with _direct_http_opener().open(req, timeout=timeout_sec) as resp:
        payload = json.loads(resp.read().decode("utf-8"))

    embeddings = payload.get("embeddings")
    if isinstance(embeddings, list) and embeddings and isinstance(embeddings[0], list):
        return [float(x) for x in embeddings[0]]
    raise RuntimeError(f"Ollama /api/embed 返回格式异常: {payload}")


def embed(text: str, mode: str = "ollama", model_name: str = DEFAULT_EMBED_MODEL) -> List[float]:
    """统一的文本转向量入口。"""
    if mode == "ollama":
        return _ollama_embed(text, model_name=model_name)
    return _mock_embed(text)


def serialize_f32(vector: List[float]) -> bytes:
    """将 float 列表打包为紧凑的 float32 二进制字节流，供 sqlite-vec 写入与检索。"""
    return struct.pack(f"<{len(vector)}f", *vector)


# ---------------------------------------------------------------------------
# 4. SQLite + sqlite-vec + FTS5 三表建模与事务入库
# ---------------------------------------------------------------------------
def init_hybrid_db(db_path: str, vector_dim: int) -> sqlite3.Connection:
    """初始化 SQLite，创建主表 (knowledge_docs) + 向量索引表 (vec_knowledge) + 全文索引表 (fts_knowledge)。"""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row

    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)

    conn.execute("DROP TABLE IF EXISTS vec_knowledge")
    conn.execute("DROP TABLE IF EXISTS fts_knowledge")
    conn.execute("DROP TABLE IF EXISTS knowledge_docs")

    # 表 1：业务主表（存完整原文、结构化标签和业务别名）
    conn.execute(
        """
        CREATE TABLE knowledge_docs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            category TEXT NOT NULL,
            table_name TEXT NOT NULL,
            title TEXT NOT NULL,
            aliases TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )

    # 表 2：sqlite-vec 向量虚拟表（负责语义相似度召回）
    conn.execute(
        f"""
        CREATE VIRTUAL TABLE vec_knowledge USING vec0(
            embedding float[{vector_dim}] distance_metric=cosine
        )
        """
    )

    # 表 3：SQLite FTS5 全文检索虚拟表（负责关键词 / 字段名 / 订单号精确召回）
    conn.execute(
        """
        CREATE VIRTUAL TABLE fts_knowledge USING fts5(
            search_tokens
        )
        """
    )
    conn.commit()
    return conn


def ingest_knowledge_docs(
    conn: sqlite3.Connection,
    docs: List[Dict[str, str]],
    mode: str,
    model_name: str,
) -> List[float]:
    """离线 ETL 事务入库：1 次事务原子写入 3 张表，三表共享同一个 doc_id / rowid。"""
    sample_vector: List[float] = []
    with conn:
        for doc in docs:
            # 向量化文本把“分类 + 表名 + 标题 + 业务别名 + 正文”拼在一起
            full_text = (
                f"[{doc['category']}] 表:{doc['table_name']} | {doc['title']} | "
                f"别名:{doc['aliases']} | {doc['content']}"
            )
            vector = embed(full_text, mode=mode, model_name=model_name)
            if not sample_vector:
                sample_vector = vector

            cursor = conn.execute(
                """
                INSERT INTO knowledge_docs (category, table_name, title, aliases, content, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    doc["category"],
                    doc["table_name"],
                    doc["title"],
                    doc["aliases"],
                    doc["content"],
                    doc["created_at"],
                ),
            )
            doc_id = cursor.lastrowid

            # 写入向量虚拟表（共享 rowid）
            conn.execute(
                "INSERT INTO vec_knowledge (rowid, embedding) VALUES (?, ?)",
                (doc_id, serialize_f32(vector)),
            )

            # 写入 FTS5 全文虚拟表（同样共享 rowid）
            fts_tokens = " ".join(tokenize_for_fts(full_text))
            conn.execute(
                "INSERT INTO fts_knowledge (rowid, search_tokens) VALUES (?, ?)",
                (doc_id, fts_tokens),
            )
    return sample_vector


# ---------------------------------------------------------------------------
# 5. 三路检索实现：纯向量 / 纯 FTS5 / RRF 混合融合
# ---------------------------------------------------------------------------
def search_by_vector(
    conn: sqlite3.Connection,
    query: str,
    mode: str,
    model_name: str,
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """路径 A：纯 sqlite-vec 向量余弦距离检索。"""
    query_vec = embed(query, mode=mode, model_name=model_name)
    rows = conn.execute(
        """
        SELECT
            v.rowid AS doc_id,
            v.distance AS cosine_distance,
            d.category,
            d.table_name,
            d.title,
            d.content
        FROM vec_knowledge AS v
        INNER JOIN knowledge_docs AS d ON d.id = v.rowid
        WHERE v.embedding MATCH ?
          AND k = ?
        ORDER BY v.distance ASC
        """,
        (serialize_f32(query_vec), top_k),
    ).fetchall()

    return [
        {
            "doc_id": int(r["doc_id"]),
            "vec_rank": idx,
            "cosine_distance": float(r["cosine_distance"]),
            "cosine_similarity": 1.0 - float(r["cosine_distance"]),
            "category": r["category"],
            "table_name": r["table_name"],
            "title": r["title"],
            "content": r["content"],
        }
        for idx, r in enumerate(rows, start=1)
    ]


def search_by_fts(
    conn: sqlite3.Connection,
    query: str,
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """路径 B：纯 SQLite FTS5 全文关键词检索（BM25 相关性打分，值越小/越负代表越相关）。"""
    tokens = tokenize_for_fts(query)
    if not tokens:
        return []

    # 用双引号包裹每个 token 并用 OR 连接，防止特殊字符触发 FTS5 语法错误
    fts_expr = " OR ".join(f'"{tok}"' for tok in tokens)
    rows = conn.execute(
        """
        SELECT
            f.rowid AS doc_id,
            bm25(fts_knowledge) AS bm25_score,
            d.category,
            d.table_name,
            d.title,
            d.content
        FROM fts_knowledge AS f
        INNER JOIN knowledge_docs AS d ON d.id = f.rowid
        WHERE fts_knowledge MATCH ?
        ORDER BY bm25_score ASC
        LIMIT ?
        """,
        (fts_expr, top_k),
    ).fetchall()

    return [
        {
            "doc_id": int(r["doc_id"]),
            "fts_rank": idx,
            "bm25_score": float(r["bm25_score"]),
            "category": r["category"],
            "table_name": r["table_name"],
            "title": r["title"],
            "content": r["content"],
        }
        for idx, r in enumerate(rows, start=1)
    ]


def fuse_with_rrf(
    vec_hits: List[Dict[str, Any]],
    fts_hits: List[Dict[str, Any]],
    top_k: int = 3,
    rrf_k: int = RRF_K,
) -> List[Dict[str, Any]]:
    """路径 C：RRF（Reciprocal Rank Fusion 倒数排名融合）。

    核心公式：
        rrf_score(doc) = 1 / (k + vec_rank) + 1 / (k + fts_rank)
    优点：
        余弦距离（0~2）与 BM25（负实数）量纲完全不同，不能直接相加；
        RRF 只看各路榜单的排名位置（Rank），天然消除量纲差异，且两路都排靠前的文档得分最高。
    """
    merged: Dict[int, Dict[str, Any]] = {}

    for item in vec_hits:
        doc_id = item["doc_id"]
        entry = merged.setdefault(
            doc_id,
            {
                "doc_id": doc_id,
                "category": item["category"],
                "table_name": item["table_name"],
                "title": item["title"],
                "content": item["content"],
                "vec_rank": None,
                "cosine_distance": None,
                "fts_rank": None,
                "bm25_score": None,
                "rrf_score": 0.0,
            },
        )
        entry["vec_rank"] = item["vec_rank"]
        entry["cosine_distance"] = item["cosine_distance"]
        entry["rrf_score"] += 1.0 / (rrf_k + item["vec_rank"])

    for item in fts_hits:
        doc_id = item["doc_id"]
        entry = merged.setdefault(
            doc_id,
            {
                "doc_id": doc_id,
                "category": item["category"],
                "table_name": item["table_name"],
                "title": item["title"],
                "content": item["content"],
                "vec_rank": None,
                "cosine_distance": None,
                "fts_rank": None,
                "bm25_score": None,
                "rrf_score": 0.0,
            },
        )
        entry["fts_rank"] = item["fts_rank"]
        entry["bm25_score"] = item["bm25_score"]
        entry["rrf_score"] += 1.0 / (rrf_k + item["fts_rank"])

    ranked = sorted(merged.values(), key=lambda x: x["rrf_score"], reverse=True)
    return ranked[:top_k]


# ---------------------------------------------------------------------------
# 6. 命令行入口：直观对比 纯向量 vs 纯 FTS5 vs RRF 混合检索
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Ollama + sqlite-vec + FTS5 混合检索 (RRF) 极简学习实验")
    parser.add_argument("--db", default=":memory:", help="SQLite 数据库路径（默认 :memory:）")
    parser.add_argument("--model", default=DEFAULT_EMBED_MODEL, help="Ollama 向量模型名（默认 bge-m3）")
    parser.add_argument("--mock", action="store_true", help="强制使用本地占位向量模式")
    parser.add_argument("--top-k", type=int, default=3, help="最终展示 Top-K 条（默认 3）")
    parser.add_argument("--query", action="append", help="自定义测试问题（可重复传入多次）")
    args = parser.parse_args()

    if args.mock:
        mode = "mock"
    else:
        ready, _ = is_ollama_model_ready(args.model)
        mode = "ollama" if ready else "mock"

    probe_vec = embed("维度探测", mode=mode, model_name=args.model)
    vector_dim = len(probe_vec)

    conn = init_hybrid_db(args.db, vector_dim=vector_dim)
    vec_version = conn.execute("SELECT vec_version()").fetchone()[0]
    ingest_knowledge_docs(conn, SAMPLE_KNOWLEDGE_DOCS, mode=mode, model_name=args.model)

    print("=" * 76)
    print("🧪 SQLite 混合检索实验：sqlite-vec (语义) + FTS5 (关键词) + RRF (融合排序)")
    print("=" * 76)
    engine_label = f"Ollama {args.model} ({vector_dim} 维)" if mode == "ollama" else f"MOCK 占位 ({vector_dim} 维)"
    print(f"✅ 向量引擎: {engine_label} | sqlite-vec: {vec_version} | 已入库: {len(SAMPLE_KNOWLEDGE_DOCS)} 条")
    print("=" * 76)

    queries = args.query if args.query else DEFAULT_DEMO_QUERIES
    for idx, query in enumerate(queries, start=1):
        vec_hits = search_by_vector(conn, query, mode=mode, model_name=args.model, top_k=5)
        fts_hits = search_by_fts(conn, query, top_k=5)
        hybrid_hits = fuse_with_rrf(vec_hits, fts_hits, top_k=args.top_k)

        print(f"\n🔎 [测试问题 {idx}] {query}")

        # 一行速览：纯向量 Top-3 vs 纯 FTS5 Top-3
        vec_summary = ", ".join(f"doc#{h['doc_id']}(dist={h['cosine_distance']:.3f})" for h in vec_hits[:3])
        fts_summary = (
            ", ".join(f"doc#{h['doc_id']}(bm25={h['bm25_score']:.2f})" for h in fts_hits[:3])
            if fts_hits
            else "无关键词命中"
        )
        print(f"   ├─ 仅向量榜 (sqlite-vec): {vec_summary}")
        print(f"   ├─ 仅词法榜 (SQLite FTS5): {fts_summary}")
        print("   └─ 融合终榜 (RRF Hybrid):")

        for rank, item in enumerate(hybrid_hits, start=1):
            v_str = f"向量第{item['vec_rank']}名(dist={item['cosine_distance']:.3f})" if item["vec_rank"] else "向量未入榜"
            f_str = f"词法第{item['fts_rank']}名(bm25={item['bm25_score']:.2f})" if item["fts_rank"] else "词法未入榜"
            print(
                f"      Top-{rank} | doc_id={item['doc_id']} | RRF={item['rrf_score']:.5f} | {v_str} + {f_str}"
            )
            print(f"             [{item['category']}] ({item['table_name']}) {item['title']}")

    conn.close()


if __name__ == "__main__":
    main()
