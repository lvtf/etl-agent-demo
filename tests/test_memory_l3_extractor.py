"""第三层长期记忆（L3-1：后台异步小模型自动提炼守护队列）单元测试与端到端集成测试。"""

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
    HAS_SQLITE_VEC,
    HybridMemoryStore,
    get_default_memory_store,
    is_trivial_turn,
    parse_extracted_facts_json,
    resolve_memory_mode,
)
from etl_agent.runtime.acp_backend import AgentChatResult

try:
    import fastapi  # noqa: F401

    HAS_FASTAPI = True
except ImportError:
    HAS_FASTAPI = False


def _semantic_mock_embed(text: str):
    t = text.lower()
    gmv_axis = 1.0 if any(k in t for k in ("gmv", "交易额", "营业额", "is_test", "假单", "测试单")) else 0.0
    channel_axis = 1.0 if any(k in t for k in ("渠道", "organic", "left join", "自然流量")) else 0.0
    vec = [gmv_axis, channel_axis, 0.1]
    norm = sum(v * v for v in vec) ** 0.5
    return [v / norm for v in vec]


class TestL3AsyncExtractor(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.data_dir = Path(self._tmpdir.name) / "memory_data"

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_parse_extracted_facts_json_handles_fences_caps_and_errors(self) -> None:
        raw = """```json
        {
          "facts": [
            {"content": "官方默认 GMV 需排除 is_test = 1 内部测试单", "scope": "da", "category": "metric", "importance": 5},
            {"content": "短", "scope": "da"},
            {"content": "渠道维表关联必须用 LEFT JOIN 防止漏掉未打标订单", "scope": "INVALID", "category": "unknown", "importance": 99},
            {"content": "2026-12-19 批次 O002 负金额已被清洗脚本拦截", "scope": "de", "category": "pitfall", "importance": 4},
            {"content": "超过单轮上限 3 条的第 4 条应被自动截断", "scope": "global", "category": "fact", "importance": 2}
          ]
        }
        ```"""
        facts = parse_extracted_facts_json(raw, default_scope="da")
        self.assertEqual(len(facts), 3)
        self.assertEqual(facts[0]["scope"], "da")
        self.assertEqual(facts[0]["importance"], 5)
        self.assertEqual(facts[1]["scope"], "da")  # INVALID 回落 default_scope
        self.assertEqual(facts[1]["category"], "fact")  # unknown 回落 fact
        self.assertEqual(facts[1]["importance"], 5)  # 99 限幅为 5
        self.assertEqual(parse_extracted_facts_json("not json at all"), [])

    def test_trivial_turn_filter_and_mode_factory(self) -> None:
        self.assertTrue(is_trivial_turn("你好！", "你好，请问有什么可以帮您？"))
        self.assertTrue(is_trivial_turn("/reset", "已重置"))
        self.assertTrue(is_trivial_turn("谢谢", "不客气"))
        self.assertFalse(is_trivial_turn("GMV 口径要不要排除 is_test=1？", "是的，必须排除 is_test=1 的测试单。"))

        self.assertEqual(resolve_memory_mode("l3"), "l3")
        l2_store = get_default_memory_store(data_dir=self.data_dir, mode="l2")
        l3_store = get_default_memory_store(data_dir=self.data_dir, mode="l3")
        self.assertFalse(getattr(l2_store, "auto_extract", False))
        self.assertTrue(getattr(l3_store, "auto_extract", False))
        l2_store.close()
        l3_store.close()

    def test_extract_provider_auto_routing(self) -> None:
        from etl_agent.memory.ollama_client import get_extract_model_name, resolve_extract_provider

        self.assertEqual(get_extract_model_name(None), "gemini-3.5-flash-lite")
        with mock.patch.dict("os.environ", {"GEMINI_API_KEY": "fake-key"}, clear=False):
            self.assertEqual(resolve_extract_provider("auto"), "gemini")
            self.assertEqual(resolve_extract_provider("ollama"), "ollama")
        with mock.patch.dict("os.environ", {"GEMINI_API_KEY": "", "GOOGLE_API_KEY": ""}, clear=False):
            self.assertEqual(resolve_extract_provider("auto"), "ollama")
            self.assertEqual(resolve_extract_provider("gemini"), "gemini")

    def test_async_extractor_saves_dedups_and_isolates_errors(self) -> None:
        call_count = {"n": 0}

        def fake_extract(user_text: str, assistant_text: str, scope: str):
            call_count["n"] += 1
            if "报错" in user_text:
                raise ConnectionRefusedError("Ollama offline")
            return [
                {
                    "content": "官方默认 GMV 必须排除 is_test = 1 的内部测试单",
                    "scope": scope,
                    "category": "metric",
                    "importance": 5,
                }
            ]

        store = HybridMemoryStore(
            data_dir=self.data_dir,
            embed_fn=_semantic_mock_embed,
            auto_extract=True,
            extract_fn=fake_extract,
        )
        try:
            # 1) 寒暄被前置跳过，不触发小模型
            self.assertFalse(store.schedule_fact_extraction("da", "s1", "你好啊！", "你好！"))
            # 2) 正常业务问答非阻塞入队并自动落库
            self.assertTrue(
                store.schedule_fact_extraction(
                    "da",
                    "s1",
                    "2026-12-19 的 GMV 口径要过滤测试单吗？",
                    "是的，官方默认净 GMV 必须排除 is_test = 1 的内部测试单。",
                )
            )
            # 3) 重复语义问答再次入队 -> 自动去重，不增重复行
            self.assertTrue(
                store.schedule_fact_extraction(
                    "da",
                    "s2",
                    "再确认下 GMV 是不是要排除 is_test = 1",
                    "确认，必须排除 is_test = 1。",
                )
            )
            # 4) 模拟 Ollama 离线异常 -> 故障隔离不崩溃
            self.assertTrue(store.schedule_fact_extraction("da", "s3", "触发一下报错测试", "收到测试"))

            self.assertTrue(store.wait_extraction_idle(timeout_sec=5.0))
            stats = store.get_extraction_stats()
            self.assertEqual(stats["skipped"], 1)
            self.assertEqual(stats["enqueued"], 3)
            self.assertEqual(stats["saved"], 1)
            self.assertEqual(stats["deduplicated"], 1)
            self.assertEqual(stats["errors"], 1)
            self.assertEqual(store.count_memory_facts(), 1)
            self.assertEqual(call_count["n"], 3)
        finally:
            store.close()


@unittest.skipUnless(HAS_FASTAPI, "系统 Python 未安装 fastapi，跳过 L3 端到端集成测试")
class TestL3EndToEndAutoMemory(unittest.TestCase):
    def test_da_auto_extracts_without_save_memory_and_recalls_after_reset(self) -> None:
        from etl_agent.api.da_service import DAAgentRunner

        with tempfile.TemporaryDirectory() as tmp_dir:
            def fake_extract(user_text: str, assistant_text: str, scope: str):
                if "is_test" in assistant_text:
                    return [
                        {
                            "content": "官方成交净 GMV 必须排除 is_test = 1 的内部测试单和刷单",
                            "scope": scope,
                            "category": "metric",
                            "importance": 5,
                        }
                    ]
                return []

            store = HybridMemoryStore(
                data_dir=Path(tmp_dir) / "memory_data",
                embed_fn=_semantic_mock_embed,
                auto_extract=True,
                extract_fn=fake_extract,
            )
            received_prompts = []

            class FakeUnifiedAgent:
                async def __aenter__(self):
                    return self

                async def __aexit__(self, exc_type, exc, tb):
                    return None

                async def ask(self, prompt: str) -> AgentChatResult:
                    received_prompts.append(prompt)
                    if "口径" in prompt:
                        return AgentChatResult(
                            text="官方成交净 GMV 必须排除 is_test = 1 的内部测试单。",
                            model="mock",
                            backend="acp",
                        )
                    return AgentChatResult(text="已参考预召回记忆作答。", model="mock", backend="acp")

            async def _run() -> None:
                with mock.patch("etl_agent.api.da_service.create_unified_agent", return_value=FakeUnifiedAgent()):
                    da = DAAgentRunner(backend="acp", memory_store=store, memory_mode="l3")

                    # 第 1 轮：普通聊天（全程未手动调用 save_memory），触发后台异步提炼
                    await da.ask("请告诉我 GMV 的官方口径", session_id="l3-s1")
                    self.assertTrue(store.wait_extraction_idle(timeout_sec=5.0))
                    self.assertEqual(store.count_memory_facts(), 1)

                    # 模拟 /reset 清空短期会话
                    self.assertTrue(await da.reset_session("l3-s1"))

                    # 第 2 轮：新会话换种问法，验证 L2 预召回自动把后台提炼的记忆注入进来！
                    q2 = "大盘交易额怎么把假单过滤掉？" if HAS_SQLITE_VEC else "GMV 怎么排除 is_test 内部测试单？"
                    res2 = await da.ask(q2, session_id="l3-s2")
                    self.assertTrue(any(t["tool"] == "pre_recall_memories" for t in res2["trace"]))
                    await da.close()

            asyncio.run(_run())
            self.assertEqual(len(received_prompts), 2)
            self.assertIn("系统自动召回的长期记忆参考", received_prompts[1])
            self.assertIn("is_test = 1", received_prompts[1])


if __name__ == "__main__":
    unittest.main()
