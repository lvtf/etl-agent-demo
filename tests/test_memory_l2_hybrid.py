"""第二层长期记忆（L2 精简版：HybridMemoryStore = sqlite-vec + FTS5 + RRF + 预召回）单元测试。"""

import asyncio
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from etl_agent.memory import (
    FileMemoryStore,
    HAS_SQLITE_VEC,
    HybridMemoryStore,
    build_memory_tools,
    get_default_memory_store,
    resolve_memory_mode,
)
from etl_agent.runtime.acp_backend import AgentChatResult

try:
    import fastapi  # noqa: F401

    HAS_FASTAPI = True
except ImportError:
    HAS_FASTAPI = False


def _semantic_mock_embed(text: str):
    """4 维可控语义向量：让同义表达落在极近方向，用于确定性验证跨词召回与余弦去重。"""
    t = text.lower()
    gmv_axis = 1.0 if any(k in t for k in ("gmv", "交易额", "营业额", "is_test", "假单", "测试单")) else 0.0
    dirty_axis = 1.0 if any(k in t for k in ("脏数据", "o002", "负金额", "拦截", "clean_orders")) else 0.0
    date_axis = 1.0 if any(k in t for k in ("order_date", "斜杠", "日期格式", "漏数")) else 0.0
    channel_axis = 1.0 if any(k in t for k in ("渠道", "organic", "left join", "自然流量")) else 0.0
    vec = [gmv_axis, dirty_axis, date_axis, channel_axis]
    if all(v == 0.0 for v in vec):
        return [0.0, 0.0, 0.0, 1.0]
    norm = sum(v * v for v in vec) ** 0.5
    return [v / norm for v in vec]


class TestHybridMemoryStoreL2(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.data_dir = Path(self._tmpdir.name) / "memory_data"

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_memory_mode_resolution_and_factory(self) -> None:
        self.assertEqual(resolve_memory_mode("off"), "off")
        self.assertEqual(resolve_memory_mode("v0"), "off")
        self.assertEqual(resolve_memory_mode("l1"), "l1")
        self.assertEqual(resolve_memory_mode("l2"), "l2")
        self.assertEqual(resolve_memory_mode("l3"), "l3")
        self.assertEqual(resolve_memory_mode(""), "l3")

        l1_store = get_default_memory_store(data_dir=self.data_dir, mode="l1")
        l2_store = get_default_memory_store(data_dir=self.data_dir, mode="l2")
        self.assertIsInstance(l1_store, FileMemoryStore)
        self.assertFalse(l1_store.supports_semantic_memory())
        self.assertIsInstance(l2_store, HybridMemoryStore)
        self.assertTrue(l2_store.supports_semantic_memory())

    def test_save_dedup_hybrid_recall_and_scope_filtering(self) -> None:
        store = HybridMemoryStore(
            data_dir=self.data_dir,
            embed_fn=_semantic_mock_embed,
            max_distance=0.45,
        )

        # 写入 3 条不同业务域的原子事实
        r1 = store.save_memory_fact(
            "官方默认 GMV 指成交净 GMV，必须排除 is_test = 1 的内部测试单",
            scope="da",
            category="metric",
            importance=5,
        )
        r2 = store.save_memory_fact(
            "2026-12-19 批次 O002 负金额脏数据已被 clean_orders.py 拦截",
            scope="de",
            category="pitfall",
            importance=4,
        )
        r3 = store.save_memory_fact(
            "按渠道拆解必须 LEFT JOIN 维表并将空值归入 organic 自然流量",
            scope="global",
            category="metric",
            importance=4,
        )
        self.assertTrue(r1["ok"] and not r1["deduplicated"])
        self.assertTrue(r2["ok"] and not r2["deduplicated"])
        self.assertTrue(r3["ok"] and not r3["deduplicated"])
        self.assertEqual(store.count_memory_facts(), 3)

        # 1) 精确重复写入自动去重
        r1_exact = store.save_memory_fact(
            "官方默认 GMV 指成交净 GMV，必须排除 is_test = 1 的内部测试单",
            scope="da",
            category="metric",
        )
        self.assertTrue(r1_exact["ok"] and r1_exact["deduplicated"])
        self.assertEqual(r1_exact["reason"], "exact_match")
        self.assertEqual(store.count_memory_facts(), 3)

        # 2) 语义近义重复（有 sqlite-vec 时触发余弦去重）
        if HAS_SQLITE_VEC:
            r1_sem = store.save_memory_fact(
                "营业额统计里要把内部假单过滤掉",
                scope="da",
                category="metric",
            )
            self.assertTrue(r1_sem["ok"] and r1_sem["deduplicated"])
            self.assertEqual(r1_sem["reason"], "semantic_duplicate")
            self.assertEqual(store.count_memory_facts(), 3)

            # 3) 跨词语义召回：问题用“大盘交易额 / 假单”，原文是“GMV / is_test = 1”
            hits_da = store.recall_memories("大盘交易额怎么把假单去掉？", scope="da", top_k=3)
            self.assertGreaterEqual(len(hits_da), 1)
            self.assertEqual(hits_da[0]["fact_id"], r1["fact_id"])
            self.assertEqual(hits_da[0]["retrieval_mode"], "hybrid")

        # 4) 业务域隔离：scope="da" 只能看到 da + global，看不到 de 专属记录
        hits_o002_from_da = store.recall_memories("O002 脏数据", scope="da", top_k=5)
        self.assertTrue(all(h["scope"] in ("da", "global") for h in hits_o002_from_da))

        hits_o002_from_de = store.recall_memories("O002 脏数据", scope="de", top_k=5)
        self.assertEqual(len(hits_o002_from_de), 1)
        self.assertEqual(hits_o002_from_de[0]["fact_id"], r2["fact_id"])

        # 5) 向下兼容 L1 ODS 日志与 profile.md
        store.append_profile("回答先给结论")
        self.assertIn("回答先给结论", store.load_profile())
        store.append_log("da", "s1", "hello", "hi", timestamp="2027-01-01T10:00:00")
        self.assertEqual(len(store.search_history(keyword="hello")), 1)

        # 6) 校验表与字段中文注释字典表已自动写入
        import sqlite3

        conn = sqlite3.connect(str(store.db_path))
        try:
            comment_count = conn.execute("SELECT COUNT(*) FROM memory_schema_comments").fetchone()[0]
            ddl_sql = conn.execute(
                "SELECT sql FROM sqlite_master WHERE type='table' AND name='memory_facts'"
            ).fetchone()[0]
        finally:
            conn.close()
        self.assertGreaterEqual(comment_count, 20)
        self.assertIn("业务域：de | da | global", ddl_sql)

    def test_graceful_degradation_when_ollama_offline(self) -> None:
        def broken_embed(text: str):
            raise ConnectionRefusedError("Ollama service down")

        store = HybridMemoryStore(
            data_dir=self.data_dir,
            embed_fn=broken_embed,
        )
        saved = store.save_memory_fact(
            "dwd_orders 的 order_date 必须统一为 YYYY-MM-DD 防止分区漏数",
            scope="de",
            category="pitfall",
        )
        self.assertTrue(saved["ok"])
        self.assertFalse(saved["vector_indexed"])

        # Ollama 离线时自动降级走 FTS5，不报错且依然能按字段名精准召回
        hits = store.recall_memories("order_date 分区漏数", scope="de", top_k=3)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["retrieval_mode"], "fts_only")
        self.assertIn("order_date", hits[0]["content"])

    def test_l2_mcp_tools_save_and_search(self) -> None:
        store = HybridMemoryStore(data_dir=self.data_dir, embed_fn=_semantic_mock_embed)
        trace_sink = []
        tools = build_memory_tools(store, trace_sink, agent_name="da")
        tool_map = {t.__name__: t for t in tools}
        self.assertEqual(set(tool_map.keys()), {"search_history", "update_profile", "search_memories", "save_memory"})

        res_save = tool_map["save_memory"](content="成交净 GMV 必须排除 is_test = 1 测试单", category="metric")
        self.assertTrue(res_save["ok"])

        res_search = tool_map["search_memories"](query="is_test GMV")
        self.assertTrue(res_search["ok"])
        self.assertGreaterEqual(res_search["count"], 1)
        self.assertEqual(len(trace_sink), 2)


@unittest.skipUnless(HAS_FASTAPI, "系统 Python 未安装 fastapi，跳过 L2 服务集成测试")
class TestL2ServicePreRecallIntegration(unittest.TestCase):
    def test_da_pre_recall_injects_memory_and_keeps_ods_log_clean(self) -> None:
        from etl_agent.api.da_service import DAAgentRunner

        with tempfile.TemporaryDirectory() as tmp_dir:
            store = HybridMemoryStore(
                data_dir=Path(tmp_dir) / "memory_data",
                embed_fn=_semantic_mock_embed,
            )
            store.save_memory_fact(
                "官方默认 GMV 指成交净 GMV，必须排除 is_test = 1 的内部测试单",
                scope="da",
                category="metric",
                importance=5,
            )

            received_prompts = []

            class FakeUnifiedAgent:
                async def __aenter__(self):
                    return self

                async def __aexit__(self, exc_type, exc, tb):
                    return None

                async def ask(self, prompt: str) -> AgentChatResult:
                    received_prompts.append(prompt)
                    return AgentChatResult(text="净 GMV 需排除 is_test = 1。", model="mock", backend="acp")

            async def _run() -> None:
                with mock.patch("etl_agent.api.da_service.create_unified_agent", return_value=FakeUnifiedAgent()):
                    da = DAAgentRunner(backend="acp", memory_store=store, memory_mode="l2")
                    query_text = "大盘交易额怎么排除假单？" if HAS_SQLITE_VEC else "GMV 怎么排除 is_test 测试单？"
                    res = await da.ask(query_text, session_id="l2-sess")
                    self.assertTrue(res["ok"])
                    self.assertTrue(any(t["tool"] == "pre_recall_memories" for t in res["trace"]))
                    await da.close()

            asyncio.run(_run())

            # 1) 验证发给大模型的本轮输入已自动注入 L2 预召回记忆
            self.assertEqual(len(received_prompts), 1)
            self.assertIn("系统自动召回的长期记忆参考", received_prompts[0])
            self.assertIn("is_test = 1", received_prompts[0])

            # 2) 验证落盘到 ODS 日志的 user_text 仍是干净的原始提问（不含系统注入块）
            logs = store.search_history(limit=5)
            self.assertEqual(len(logs), 1)
            self.assertNotIn("系统自动召回的长期记忆参考", logs[0]["user_text"])


if __name__ == "__main__":
    unittest.main()
