"""第一层长期记忆（L1：MemoryStore 抽象接口 + FileMemoryStore ODS 归档与 profile.md）单元测试。"""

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
    ChatLogEntry,
    FileMemoryStore,
    MemoryStore,
    build_memory_system_prompt_addon,
    build_memory_tools,
)
from etl_agent.runtime.acp_backend import AgentChatResult

try:
    import fastapi  # noqa: F401

    HAS_FASTAPI = True
except ImportError:
    HAS_FASTAPI = False


class TestFileMemoryStore(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.data_dir = Path(self._tmpdir.name) / "memory_data"
        self.store = FileMemoryStore(data_dir=self.data_dir)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_implements_memory_store_protocol(self) -> None:
        self.assertIsInstance(self.store, MemoryStore)

    def test_append_log_and_search_history_cross_days(self) -> None:
        e1 = self.store.append_log(
            agent="da",
            session_id="feishu-da-1",
            user_text="2026-12-19 的净 GMV 是多少？",
            assistant_text="净 GMV 为 1000.50 元，已排除 is_test = 1 测试单。",
            timestamp="2026-12-19T10:00:00",
        )
        e2 = self.store.append_log(
            agent="de",
            session_id="feishu-de-1",
            user_text="查一下 O002 为什么被拦截",
            assistant_text="O002 金额为 -35.00，已被 clean_orders.py 拦截。",
            timestamp="2026-12-20T09:30:00",
        )
        self.assertIsInstance(e1, ChatLogEntry)
        self.assertEqual(e1.date, "2026-12-19")
        self.assertEqual(e2.date, "2026-12-20")
        self.assertEqual(self.store.list_log_dates(), ["2026-12-20", "2026-12-19"])

        # 按关键词跨天检索（忽略大小写）
        hits_o002 = self.store.search_history(keyword="o002 拦截")
        self.assertEqual(len(hits_o002), 1)
        self.assertEqual(hits_o002[0]["agent"], "de")
        self.assertIn("clean_orders.py", hits_o002[0]["assistant_text"])

        # 按日期与角色过滤
        hits_da = self.store.search_history(date="2026-12-19", agent="da")
        self.assertEqual(len(hits_da), 1)
        self.assertIn("1000.50", hits_da[0]["assistant_text"])
        self.assertEqual(self.store.search_history(date="2026-12-19", agent="de"), [])

        # 空关键词按时间倒序返回最近对话
        recent = self.store.search_history(limit=2)
        self.assertEqual([r["date"] for r in recent], ["2026-12-20", "2026-12-19"])

    def test_search_history_handles_empty_dir_bad_lines_and_path_traversal(self) -> None:
        # 空目录不报错
        self.assertEqual(self.store.search_history(keyword="GMV"), [])
        self.assertEqual(self.store.list_log_dates(), [])

        # 阻断非法日期 / 路径穿越
        with self.assertRaises(ValueError):
            self.store.search_history(date="../../.env")
        with self.assertRaises(ValueError):
            self.store.search_history(date="2026/12/19")

        # 容忍损坏的 JSONL 行，不中断正常记录检索
        self.store.append_log(
            agent="da",
            session_id="s1",
            user_text="正常记录测试",
            assistant_text="正常返回",
            timestamp="2027-01-01T12:00:00",
        )
        log_file = self.data_dir / "logs" / "2027-01-01.jsonl"
        with open(log_file, mode="a", encoding="utf-8") as f:
            f.write("{broken json line\n\n")

        hits = self.store.search_history(keyword="正常记录")
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["user_text"], "正常记录测试")

    def test_profile_sandbox_append_sanitize_and_deduplicate(self) -> None:
        # 初始为空
        self.assertEqual(self.store.load_profile(), "")

        # 拒绝空内容
        empty_res = self.store.append_profile("   \n\t ")
        self.assertFalse(empty_res["ok"])

        # 正常追加 + 换行清洗
        res1 = self.store.append_profile("回答优先先给结论\n并结合数仓类比", category="style")
        self.assertTrue(res1["ok"])
        self.assertFalse(res1["deduplicated"])
        profile_text = self.store.load_profile()
        self.assertIn("回答优先先给结论 并结合数仓类比", profile_text)
        self.assertIn("(style)", profile_text)

        # 重复内容自动去重，不重复刷屏
        res2 = self.store.append_profile("回答优先先给结论 并结合数仓类比", category="style")
        self.assertTrue(res2["ok"])
        self.assertTrue(res2["deduplicated"])
        self.assertEqual(profile_text.count("回答优先先给结论 并结合数仓类比"), 1)

        # 超长内容自动截断至 300 字符以内
        long_note = "A" * 500
        res3 = self.store.append_profile(long_note)
        self.assertTrue(res3["ok"])
        self.assertLessEqual(len(res3["entry"]), 330)

    def test_memory_tools_and_prompt_addon(self) -> None:
        trace_sink = []
        search_tool, update_tool = build_memory_tools(self.store, trace_sink, agent_name="da")

        # 初始无画像时仅含能力指引
        addon_before = build_memory_system_prompt_addon(self.store)
        self.assertIn("search_history", addon_before)
        self.assertNotIn("已加载的用户长期画像", addon_before)

        # 通过 update_profile 工具写入偏好
        u_res = update_tool(note="偏好：先给结论再给 SQL", category="style")
        self.assertTrue(u_res["ok"])
        addon_after = build_memory_system_prompt_addon(self.store)
        self.assertIn("已加载的用户长期画像", addon_after)
        self.assertIn("偏好：先给结论再给 SQL", addon_after)

        # 通过 search_history 工具检索（含非法日期自愈报错）
        self.store.append_log(
            agent="da",
            session_id="s1",
            user_text="昨天渠道 organic GMV 是多少",
            assistant_text="organic 渠道净 GMV 为 500.00 元",
            timestamp="2027-01-01T15:00:00",
        )
        s_ok = search_tool(keyword="organic")
        self.assertTrue(s_ok["ok"])
        self.assertEqual(s_ok["count"], 1)

        s_bad = search_tool(date="../bad")
        self.assertFalse(s_bad["ok"])
        self.assertIn("日期格式非法", s_bad["error"])
        self.assertEqual(len(trace_sink), 3)


@unittest.skipUnless(HAS_FASTAPI, "系统 Python 未安装 fastapi，跳过 DE/DA 记忆集成测试")
class TestServiceMemoryIntegration(unittest.TestCase):
    def test_de_and_da_cross_session_memory_after_reset(self) -> None:
        from etl_agent.api.da_service import DAAgentRunner
        from etl_agent.api.de_service import DEAgentRunner

        with tempfile.TemporaryDirectory() as tmp_dir:
            store = FileMemoryStore(data_dir=Path(tmp_dir) / "memory_data")
            captured_prompts = []
            captured_tools = []

            class FakeUnifiedAgent:
                def __init__(self, system_instructions: str, tools: list) -> None:
                    self.system_instructions = system_instructions
                    self.tools = {t.__name__: t for t in tools}

                async def __aenter__(self):
                    return self

                async def __aexit__(self, exc_type, exc, tb):
                    return None

                async def ask(self, prompt: str) -> AgentChatResult:
                    if "记住" in prompt:
                        self.tools["update_profile"](note="用户背景：资深数仓开发，偏好先给结论", category="background")
                        return AgentChatResult(text="已帮你记住：资深数仓开发，偏好先给结论。", model="mock", backend="acp")
                    if "上次" in prompt:
                        hist = self.tools["search_history"](keyword="渠道自然流量")
                        return AgentChatResult(
                            text=f"查到 {hist['count']} 条历史记录：{hist['hits'][0]['user_text']}",
                            model="mock",
                            backend="acp",
                        )
                    return AgentChatResult(text="收到：明天复盘渠道自然流量。", model="mock", backend="acp")

            def fake_factory(**kwargs):
                captured_prompts.append(kwargs["system_instructions"])
                captured_tools.append([t.__name__ for t in kwargs["tools"]])
                return FakeUnifiedAgent(kwargs["system_instructions"], kwargs["tools"])

            async def _run() -> None:
                with mock.patch("etl_agent.api.de_service.create_unified_agent", side_effect=fake_factory), mock.patch(
                    "etl_agent.api.da_service.create_unified_agent", side_effect=fake_factory
                ):
                    de = DEAgentRunner(backend="acp", memory_store=store)
                    da = DAAgentRunner(backend="acp", memory_store=store)

                    # 1) 在 DE 会话 1 里聊业务 + 要求记住偏好
                    await de.chat("记住我的背景，明天还要复盘渠道自然流量", session_id="sess-1")
                    await de.chat("明天我要重点复盘渠道自然流量口径", session_id="sess-1")

                    # 2) 彻底清空 DE 会话 1（模拟 /reset 或重启服务）
                    self.assertTrue(await de.reset_session("sess-1"))

                    # 3) 在全新的 DA 会话 2 里验证：开机自动带入 profile.md + 跨角色翻出 DE 的 ODS 日志！
                    res = await da.ask("我上次说要复盘什么？", session_id="sess-2")
                    self.assertIn("渠道自然流量", res["answer"])

                    await de.close()
                    await da.close()

            asyncio.run(_run())

            # 验证挂载了记忆工具，且新建的 DA 会话 System Prompt 自动注入了 profile.md
            self.assertIn("search_history", captured_tools[0])
            self.assertIn("update_profile", captured_tools[0])
            self.assertIn("search_history", captured_tools[1])
            self.assertIn("update_profile", captured_tools[1])
            self.assertIn("资深数仓开发，偏好先给结论", captured_prompts[1])

            # 验证磁盘 ODS 日志已自动持久化 3 轮对话
            all_logs = store.search_history(limit=10)
            self.assertEqual(len(all_logs), 3)

    def test_memory_mode_off_disables_profile_tools_and_logging(self) -> None:
        from etl_agent.api.da_service import DAAgentRunner

        with tempfile.TemporaryDirectory() as tmp_dir:
            store = FileMemoryStore(data_dir=Path(tmp_dir) / "memory_data")
            store.append_profile("用户背景：数据开发")
            captured_prompts = []
            captured_tools = []

            class FakeUnifiedAgent:
                async def __aenter__(self):
                    return self

                async def __aexit__(self, exc_type, exc, tb):
                    return None

                async def ask(self, prompt: str) -> AgentChatResult:
                    return AgentChatResult(text="不记得上次聊过什么", model="mock", backend="acp")

            def fake_factory(**kwargs):
                captured_prompts.append(kwargs["system_instructions"])
                captured_tools.append([t.__name__ for t in kwargs["tools"]])
                return FakeUnifiedAgent()

            async def _run() -> None:
                with mock.patch("etl_agent.api.da_service.create_unified_agent", side_effect=fake_factory):
                    da_v0 = DAAgentRunner(backend="acp", memory_store=store, memory_mode="off")
                    self.assertEqual(da_v0.memory_mode, "off")
                    self.assertIsNone(da_v0.memory_store)
                    await da_v0.ask("我上次说要复盘什么？", session_id="s-v0")
                    await da_v0.close()

            asyncio.run(_run())

            self.assertNotIn("search_history", captured_tools[0])
            self.assertNotIn("update_profile", captured_tools[0])
            self.assertNotIn("数据开发", captured_prompts[0])
            self.assertEqual(store.search_history(limit=5), [])


if __name__ == "__main__":
    unittest.main()
