"""第二层长期记忆（L2 精简版）：SQLite + sqlite-vec + FTS5 + RRF 混合语义记忆库。

架构特点（数仓视角）:
    1. 继承 FileMemoryStore，100% 向下兼容 L1 的 ODS 按天日志（logs/*.jsonl）与个人画像（profile.md）；
    2. 在 memory_data/memory.db 内维护 4 张表（主表 + 向量虚表 + 全文虚表 + 元数据表），
       主表与两张检索虚表通过 rowid 强绑定、同事务原子写入；
    3. 读取走混合检索（Hybrid Search）：sqlite-vec 余弦语义召回 + FTS5 BM25 关键词召回 + RRF 融合排序，
       并按业务域（de / da / global）与距离阈值（默认 <= 0.55）精准过滤；
    4. 优雅降级：若本机未安装 sqlite-vec 或 Ollama 未启动，自动降级为纯 FTS5 检索，绝不报错或阻塞主对话。
"""

from datetime import datetime
import os
from pathlib import Path
import re
import sqlite3
import struct
import threading
from typing import Any, Callable, Dict, List, Optional, Tuple

from etl_agent.memory.archive import FileMemoryStore
from etl_agent.memory.ollama_client import (
    embed_text_via_ollama,
    get_embed_model_name,
    tokenize_for_fts,
)

try:
    import sqlite_vec  # type: ignore

    HAS_SQLITE_VEC = True
except ImportError:
    sqlite_vec = None
    HAS_SQLITE_VEC = False

DEFAULT_MAX_DISTANCE = 0.55
DEFAULT_DEDUP_DISTANCE = 0.12
DEFAULT_RRF_K = 60
_MAX_FACT_LEN = 400
_VALID_SCOPES = {"de", "da", "global"}
_VALID_CATEGORIES = {"metric", "pitfall", "preference", "project", "fact"}


_SCHEMA_COMMENTS: List[Tuple[str, str, str]] = [
    ("memory_facts", "*", "L2 长期记忆原子事实主表（类比数仓 DWS 事实表，与向量表/全文表共享 rowid）"),
    ("memory_facts", "id", "主键 ID（自增，与 vec_memory_facts.rowid、fts_memory_facts.rowid 一一对应）"),
    ("memory_facts", "content", "提炼后的单条原子事实或业务口径正文（单条限长 400 字符）"),
    ("memory_facts", "scope", "业务域标签：de（数开专属）| da（数分专属）| global（全局共享）"),
    ("memory_facts", "category", "记忆分类：metric（口径）| pitfall（踩坑）| preference（偏好）| project（项目）| fact（通用事实）"),
    ("memory_facts", "importance", "重要度评分（1~5，数值越高排序权重越高）"),
    ("memory_facts", "source_session", "来源会话 ID（用于追溯该记忆由哪次会话沉淀）"),
    ("memory_facts", "source_agent", "来源角色（de / da / supervisor）"),
    ("memory_facts", "created_at", "首次入库时间（ISO-8601 本地时间）"),
    ("memory_facts", "updated_at", "最近刷新时间（精确或余弦去重命中时自动更新）"),
    ("memory_facts", "is_active", "是否有效（1=有效，0=软删除/已归并，预留给 L3 Memory Sleep）"),
    ("vec_memory_facts", "*", "sqlite-vec 向量索引虚拟表（存储 float32 语义向量并计算余弦距离，rowid 绑定 memory_facts.id）"),
    ("vec_memory_facts", "embedding", "文本语义浮点向量（Ollama bge-m3 为 1024 维，distance_metric=cosine）"),
    ("fts_memory_facts", "*", "SQLite FTS5 全文倒排索引虚拟表（负责表名/单号/关键词 BM25 检索，rowid 绑定 memory_facts.id）"),
    ("fts_memory_facts", "search_tokens", "预处理分词文本（英文/SQL 标识符原词 + 中文 2-gram，空格分隔）"),
    ("memory_meta", "*", "向量索引元数据配置表（记录向量模型与维度，防止换模型维度冲突）"),
    ("memory_meta", "key", "元数据配置键（如 embed_model、vector_dim）"),
    ("memory_meta", "value", "元数据配置值（如 bge-m3、1024）"),
    ("memory_schema_comments", "*", "数据库表与字段中文注释字典表（弥补 SQLite 原生无 COMMENT 语法）"),
    ("memory_schema_comments", "table_name", "表名"),
    ("memory_schema_comments", "column_name", "字段名（* 表示表级注释）"),
    ("memory_schema_comments", "comment", "中文注释说明"),
]


def _serialize_f32(vector: List[float]) -> bytes:
    """将浮点列表打包为紧凑的 float32 二进制流，供 sqlite-vec 写入与检索。"""
    return struct.pack(f"<{len(vector)}f", *vector)


def _sanitize_fact_text(text: str, max_len: int = _MAX_FACT_LEN) -> str:
    collapsed = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(collapsed) > max_len:
        collapsed = collapsed[:max_len].rstrip()
    return collapsed


def _normalize_scope(scope: Optional[str]) -> str:
    raw = str(scope or "global").strip().lower()
    return raw if raw in _VALID_SCOPES else "global"


def _normalize_category(category: Optional[str]) -> str:
    raw = str(category or "fact").strip().lower()
    return raw if raw in _VALID_CATEGORIES else "fact"


def get_default_max_distance() -> float:
    raw = os.environ.get("ETL_MEMORY_MAX_DISTANCE", "").strip()
    if raw:
        try:
            val = float(raw)
            if 0.0 < val <= 2.0:
                return val
        except ValueError:
            pass
    return DEFAULT_MAX_DISTANCE


class HybridMemoryStore(FileMemoryStore):
    """L2 混合记忆存储实现：向下兼容 L1 文件归档，叠加 SQLite 语义 + FTS5 混合检索。"""

    def __init__(
        self,
        data_dir: Optional[Path] = None,
        db_path: Optional[Path] = None,
        embed_fn: Optional[Callable[[str], List[float]]] = None,
        embed_model: Optional[str] = None,
        max_distance: Optional[float] = None,
        enable_vector: bool = True,
        auto_extract: bool = False,
        extract_fn: Optional[Callable[[str, str, str], List[Dict[str, Any]]]] = None,
        extract_model: Optional[str] = None,
    ) -> None:
        super().__init__(data_dir=data_dir)
        self.db_path = Path(db_path).resolve() if db_path is not None else (self.data_dir / "memory.db")
        self.embed_model = get_embed_model_name(embed_model)
        self._embed_fn: Callable[[str], List[float]] = embed_fn or (
            lambda text: embed_text_via_ollama(text, model_name=self.embed_model)
        )
        self.max_distance = float(max_distance) if max_distance is not None else get_default_max_distance()
        self._enable_vector = bool(enable_vector and HAS_SQLITE_VEC)
        self.auto_extract = bool(auto_extract)
        self._extract_fn = extract_fn
        self._extract_model = extract_model
        self._extractor: Any = None
        self._extractor_lock = threading.Lock()
        self._db_lock = threading.Lock()
        self._init_base_tables()

    def supports_semantic_memory(self) -> bool:
        return True

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        if self._enable_vector and sqlite_vec is not None and hasattr(conn, "enable_load_extension"):
            try:
                conn.enable_load_extension(True)
                sqlite_vec.load(conn)
                conn.enable_load_extension(False)
            except Exception:
                self._enable_vector = False
        return conn

    def _init_base_tables(self) -> None:
        with self._db_lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS memory_facts (
                        -- L2 长期记忆原子事实主表（与 vec_memory_facts / fts_memory_facts 共享 rowid）
                        id INTEGER PRIMARY KEY AUTOINCREMENT,       -- 主键 ID（与向量表、全文表 rowid 1:1 绑定）
                        content TEXT NOT NULL,                      -- 单条原子事实 / 业务口径 / 排错经验正文
                        scope TEXT NOT NULL DEFAULT 'global',       -- 业务域：de | da | global
                        category TEXT NOT NULL DEFAULT 'fact',      -- 分类：metric | pitfall | preference | project | fact
                        importance INTEGER NOT NULL DEFAULT 3,      -- 重要度（1~5，越大越重要）
                        source_session TEXT NOT NULL DEFAULT '',    -- 来源会话 ID
                        source_agent TEXT NOT NULL DEFAULT '',      -- 来源角色（de / da）
                        created_at TEXT NOT NULL,                   -- 首次入库时间（ISO-8601）
                        updated_at TEXT NOT NULL,                   -- 最近更新时间（去重命中时刷新）
                        is_active INTEGER NOT NULL DEFAULT 1        -- 有效标记（1=有效，0=软删除/已归并）
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS fts_memory_facts USING fts5(
                        -- SQLite FTS5 全文倒排索引虚拟表（英文/SQL 原词 + 中文 2-gram）
                        search_tokens
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS memory_meta (
                        -- 向量索引元数据表（记录 embed_model 与 vector_dim，防换模型维度冲突）
                        key TEXT PRIMARY KEY,                       -- 元数据键（embed_model / vector_dim）
                        value TEXT NOT NULL                         -- 元数据值（如 bge-m3 / 1024）
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS memory_schema_comments (
                        -- 表与字段中文注释字典表（弥补 SQLite 原生无 COMMENT 语法）
                        table_name TEXT NOT NULL,                   -- 表名
                        column_name TEXT NOT NULL,                  -- 字段名（* 表示表级注释）
                        comment TEXT NOT NULL,                      -- 中文注释说明
                        PRIMARY KEY (table_name, column_name)
                    )
                    """
                )
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO memory_schema_comments (table_name, column_name, comment)
                    VALUES (?, ?, ?)
                    """,
                    _SCHEMA_COMMENTS,
                )
                conn.commit()
            finally:
                conn.close()

    def _get_meta(self, conn: sqlite3.Connection, key: str) -> Optional[str]:
        row = conn.execute("SELECT value FROM memory_meta WHERE key = ?", (key,)).fetchone()
        return str(row["value"]) if row is not None else None

    def _has_vec_table(self, conn: sqlite3.Connection) -> bool:
        row = conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'vec_memory_facts'"
        ).fetchone()
        return row is not None

    def _ensure_vec_table(self, conn: sqlite3.Connection, vector_dim: int) -> bool:
        """按首次写入的向量维度延迟建表，并校验维度一致性防止换模型冲突。"""
        if not self._enable_vector or vector_dim <= 0:
            return False

        stored_dim = self._get_meta(conn, "vector_dim")
        if stored_dim is not None and int(stored_dim) != vector_dim:
            return False

        if not self._has_vec_table(conn):
            conn.execute(
                f"""
                CREATE VIRTUAL TABLE IF NOT EXISTS vec_memory_facts USING vec0(
                    -- sqlite-vec 向量索引虚拟表（与 memory_facts.id 共享 rowid，按余弦距离检索）
                    embedding float[{vector_dim}] distance_metric=cosine
                )
                """
            )
            conn.execute(
                "INSERT OR REPLACE INTO memory_meta (key, value) VALUES (?, ?)",
                ("vector_dim", str(vector_dim)),
            )
            conn.execute(
                "INSERT OR REPLACE INTO memory_meta (key, value) VALUES (?, ?)",
                ("embed_model", self.embed_model),
            )
        return True

    def _try_embed(self, text: str) -> Optional[List[float]]:
        """安全尝试向量化；若 Ollama 离线或异常则静默返回 None，触发 FTS5 降级。"""
        if not self._enable_vector:
            return None
        try:
            vec = self._embed_fn(text)
            if isinstance(vec, list) and vec:
                return [float(x) for x in vec]
        except Exception as exc:
            print(f"  [L2 Memory] 向量化不可用，自动降级为 FTS5 模式: {exc}", flush=True)
        return None

    # ------------------------------------------------------------------
    # 写入链路：事务落盘 memory_facts + fts_memory_facts + vec_memory_facts（含去重）
    # ------------------------------------------------------------------
    def save_memory_fact(
        self,
        content: str,
        scope: str = "global",
        category: str = "fact",
        importance: int = 3,
        source_session: str = "",
        source_agent: str = "",
    ) -> Dict[str, Any]:
        """写入一条原子事实/经验卡片，支持精确去重与余弦语义去重。"""
        clean_content = _sanitize_fact_text(content, max_len=_MAX_FACT_LEN)
        if not clean_content:
            return {"ok": False, "error": "记忆内容不能为空"}

        norm_scope = _normalize_scope(scope)
        norm_cat = _normalize_category(category)
        safe_imp = max(1, min(5, int(importance)))
        now_iso = datetime.now().isoformat(timespec="seconds")

        embed_input = f"[{norm_cat}] ({norm_scope}) {clean_content}"
        vector = self._try_embed(embed_input)

        with self._db_lock:
            conn = self._connect()
            try:
                # 1) 精确文本去重
                exact_row = conn.execute(
                    """
                    SELECT id, importance FROM memory_facts
                    WHERE is_active = 1 AND scope = ? AND content = ?
                    LIMIT 1
                    """,
                    (norm_scope, clean_content),
                ).fetchone()
                if exact_row is not None:
                    fact_id = int(exact_row["id"])
                    new_imp = max(int(exact_row["importance"]), safe_imp)
                    conn.execute(
                        "UPDATE memory_facts SET updated_at = ?, importance = ? WHERE id = ?",
                        (now_iso, new_imp, fact_id),
                    )
                    conn.commit()
                    return {
                        "ok": True,
                        "deduplicated": True,
                        "reason": "exact_match",
                        "fact_id": fact_id,
                        "scope": norm_scope,
                        "category": norm_cat,
                        "content": clean_content,
                        "vector_indexed": vector is not None,
                    }

                # 2) 余弦语义去重（仅当向量可用且已有向量表时检查）
                vec_ready = False
                if vector is not None:
                    vec_ready = self._ensure_vec_table(conn, len(vector))
                if vec_ready and vector is not None:
                    dup_rows = conn.execute(
                        """
                        SELECT v.rowid AS fact_id, v.distance AS cosine_distance, f.scope, f.importance
                        FROM vec_memory_facts AS v
                        INNER JOIN memory_facts AS f ON f.id = v.rowid
                        WHERE v.embedding MATCH ? AND k = 3
                        ORDER BY v.distance ASC
                        """,
                        (_serialize_f32(vector),),
                    ).fetchall()
                    for dup in dup_rows:
                        if (
                            float(dup["cosine_distance"]) < DEFAULT_DEDUP_DISTANCE
                            and str(dup["scope"]) == norm_scope
                        ):
                            fact_id = int(dup["fact_id"])
                            new_imp = max(int(dup["importance"]), safe_imp)
                            conn.execute(
                                "UPDATE memory_facts SET updated_at = ?, importance = ? WHERE id = ?",
                                (now_iso, new_imp, fact_id),
                            )
                            conn.commit()
                            return {
                                "ok": True,
                                "deduplicated": True,
                                "reason": "semantic_duplicate",
                                "fact_id": fact_id,
                                "distance": round(float(dup["cosine_distance"]), 4),
                                "scope": norm_scope,
                                "category": norm_cat,
                                "content": clean_content,
                                "vector_indexed": True,
                            }

                # 3) 原子事务写入三张表（共享 rowid = fact_id）
                cursor = conn.execute(
                    """
                    INSERT INTO memory_facts
                        (content, scope, category, importance, source_session, source_agent, created_at, updated_at, is_active)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1)
                    """,
                    (
                        clean_content,
                        norm_scope,
                        norm_cat,
                        safe_imp,
                        str(source_session or "").strip(),
                        str(source_agent or "").strip().lower(),
                        now_iso,
                        now_iso,
                    ),
                )
                fact_id = int(cursor.lastrowid)

                fts_tokens = " ".join(tokenize_for_fts(embed_input))
                conn.execute(
                    "INSERT INTO fts_memory_facts (rowid, search_tokens) VALUES (?, ?)",
                    (fact_id, fts_tokens),
                )

                vector_indexed = False
                if vec_ready and vector is not None:
                    conn.execute(
                        "INSERT INTO vec_memory_facts (rowid, embedding) VALUES (?, ?)",
                        (fact_id, _serialize_f32(vector)),
                    )
                    vector_indexed = True

                conn.commit()
                return {
                    "ok": True,
                    "deduplicated": False,
                    "fact_id": fact_id,
                    "scope": norm_scope,
                    "category": norm_cat,
                    "importance": safe_imp,
                    "content": clean_content,
                    "vector_indexed": vector_indexed,
                }
            finally:
                conn.close()

    # ------------------------------------------------------------------
    # 读取链路：sqlite-vec 余弦检索 + FTS5 BM25 检索 + RRF 融合排序 + 阈值过滤
    # ------------------------------------------------------------------
    def _allowed_scopes(self, scope: Optional[str]) -> Optional[Tuple[str, ...]]:
        if scope is None:
            return None
        cleaned = str(scope).strip().lower()
        if not cleaned or cleaned == "all":
            return None
        if cleaned in ("de", "da"):
            return ("global", cleaned)
        if cleaned == "global":
            return ("global",)
        return None

    def recall_memories(
        self,
        query: str,
        scope: Optional[str] = None,
        top_k: int = 5,
        max_distance: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """执行混合检索（sqlite-vec + FTS5 + RRF），缺向量环境自动降级为纯 FTS5。"""
        clean_query = str(query or "").strip()
        if not clean_query:
            return []

        safe_top_k = max(1, min(int(top_k), 20))
        dist_threshold = float(max_distance) if max_distance is not None else self.max_distance
        allowed_scopes = self._allowed_scopes(scope)
        query_vec = self._try_embed(clean_query)

        with self._db_lock:
            conn = self._connect()
            try:
                vec_hits: List[Dict[str, Any]] = []
                fts_hits: List[Dict[str, Any]] = []
                used_vector = False

                # 路径 A：sqlite-vec 余弦语义召回
                if query_vec is not None and self._has_vec_table(conn):
                    stored_dim = self._get_meta(conn, "vector_dim")
                    if stored_dim is None or int(stored_dim) == len(query_vec):
                        used_vector = True
                        vec_k = min(max(safe_top_k * 4, 10), 50)
                        rows = conn.execute(
                            """
                            SELECT
                                v.rowid AS fact_id,
                                v.distance AS cosine_distance,
                                f.content,
                                f.scope,
                                f.category,
                                f.importance,
                                f.updated_at
                            FROM vec_memory_facts AS v
                            INNER JOIN memory_facts AS f ON f.id = v.rowid
                            WHERE v.embedding MATCH ? AND k = ?
                            ORDER BY v.distance ASC
                            """,
                            (_serialize_f32(query_vec), vec_k),
                        ).fetchall()
                        rank = 0
                        for row in rows:
                            dist = float(row["cosine_distance"])
                            if dist > dist_threshold:
                                continue
                            if allowed_scopes is not None and str(row["scope"]) not in allowed_scopes:
                                continue
                            rank += 1
                            vec_hits.append(
                                {
                                    "fact_id": int(row["fact_id"]),
                                    "vec_rank": rank,
                                    "cosine_distance": round(dist, 4),
                                    "cosine_similarity": round(1.0 - dist, 4),
                                    "content": str(row["content"]),
                                    "scope": str(row["scope"]),
                                    "category": str(row["category"]),
                                    "importance": int(row["importance"]),
                                    "updated_at": str(row["updated_at"]),
                                }
                            )

                # 路径 B：SQLite FTS5 BM25 全文倒排召回
                tokens = tokenize_for_fts(clean_query)
                if tokens:
                    fts_expr = " OR ".join(f'"{tok}"' for tok in tokens)
                    fts_limit = min(max(safe_top_k * 4, 10), 50)
                    try:
                        rows = conn.execute(
                            """
                            SELECT
                                fts.rowid AS fact_id,
                                bm25(fts_memory_facts) AS bm25_score,
                                f.content,
                                f.scope,
                                f.category,
                                f.importance,
                                f.updated_at
                            FROM fts_memory_facts AS fts
                            INNER JOIN memory_facts AS f ON f.id = fts.rowid
                            WHERE fts_memory_facts MATCH ?
                              AND f.is_active = 1
                            ORDER BY bm25_score ASC
                            LIMIT ?
                            """,
                            (fts_expr, fts_limit),
                        ).fetchall()
                    except sqlite3.OperationalError:
                        rows = []

                    rank = 0
                    for row in rows:
                        if allowed_scopes is not None and str(row["scope"]) not in allowed_scopes:
                            continue
                        rank += 1
                        fts_hits.append(
                            {
                                "fact_id": int(row["fact_id"]),
                                "fts_rank": rank,
                                "bm25_score": round(float(row["bm25_score"]), 4),
                                "content": str(row["content"]),
                                "scope": str(row["scope"]),
                                "category": str(row["category"]),
                                "importance": int(row["importance"]),
                                "updated_at": str(row["updated_at"]),
                            }
                        )

                # 路径 C：RRF 倒数排名融合
                merged: Dict[int, Dict[str, Any]] = {}
                retrieval_mode = "hybrid" if used_vector else "fts_only"

                for item in vec_hits:
                    fid = item["fact_id"]
                    entry = merged.setdefault(
                        fid,
                        {
                            "fact_id": fid,
                            "content": item["content"],
                            "scope": item["scope"],
                            "category": item["category"],
                            "importance": item["importance"],
                            "updated_at": item["updated_at"],
                            "cosine_distance": None,
                            "cosine_similarity": None,
                            "bm25_score": None,
                            "rrf_score": 0.0,
                            "retrieval_mode": retrieval_mode,
                        },
                    )
                    entry["cosine_distance"] = item["cosine_distance"]
                    entry["cosine_similarity"] = item["cosine_similarity"]
                    entry["rrf_score"] += 1.0 / (DEFAULT_RRF_K + item["vec_rank"])

                for item in fts_hits:
                    fid = item["fact_id"]
                    entry = merged.setdefault(
                        fid,
                        {
                            "fact_id": fid,
                            "content": item["content"],
                            "scope": item["scope"],
                            "category": item["category"],
                            "importance": item["importance"],
                            "updated_at": item["updated_at"],
                            "cosine_distance": None,
                            "cosine_similarity": None,
                            "bm25_score": None,
                            "rrf_score": 0.0,
                            "retrieval_mode": retrieval_mode,
                        },
                    )
                    entry["bm25_score"] = item["bm25_score"]
                    entry["rrf_score"] += 1.0 / (DEFAULT_RRF_K + item["fts_rank"])

                ranked = sorted(
                    merged.values(),
                    key=lambda x: (x["rrf_score"], x["importance"]),
                    reverse=True,
                )
                for r in ranked:
                    r["rrf_score"] = round(float(r["rrf_score"]), 6)
                return ranked[:safe_top_k]
            finally:
                conn.close()

    def count_memory_facts(self) -> int:
        with self._db_lock:
            conn = self._connect()
            try:
                row = conn.execute("SELECT COUNT(*) AS cnt FROM memory_facts WHERE is_active = 1").fetchone()
                return int(row["cnt"]) if row is not None else 0
            finally:
                conn.close()

    # ------------------------------------------------------------------
    # L3-1：后台异步小模型自动提炼（仅 auto_extract=True 时延迟启动守护线程）
    # ------------------------------------------------------------------
    def _get_or_start_extractor(self) -> Any:
        if not self.auto_extract:
            return None
        with self._extractor_lock:
            if self._extractor is None:
                from etl_agent.memory.extractor import AsyncFactExtractor

                self._extractor = AsyncFactExtractor(
                    memory_store=self,
                    extract_fn=self._extract_fn,
                    extract_model=self._extract_model,
                )
            return self._extractor

    def schedule_fact_extraction(
        self,
        agent: str,
        session_id: str,
        user_text: str,
        assistant_text: str,
    ) -> bool:
        """非阻塞投递本轮问答到后台异步提炼队列（L2 模式下直接返回 False）。"""
        extractor = self._get_or_start_extractor()
        if extractor is None:
            return False
        return bool(
            extractor.enqueue(
                agent=agent,
                session_id=session_id,
                user_text=user_text,
                assistant_text=assistant_text,
            )
        )

    def wait_extraction_idle(self, timeout_sec: float = 5.0) -> bool:
        """等待后台异步提炼队列清空（供单测与优雅停机使用）。"""
        with self._extractor_lock:
            extractor = self._extractor
        if extractor is None:
            return True
        return bool(extractor.wait_idle(timeout_sec=timeout_sec))

    def get_extraction_stats(self) -> Dict[str, int]:
        with self._extractor_lock:
            extractor = self._extractor
        if extractor is None:
            return {}
        return dict(extractor.get_stats())

    def close(self) -> None:
        with self._extractor_lock:
            extractor = self._extractor
            self._extractor = None
        if extractor is not None:
            extractor.close()
