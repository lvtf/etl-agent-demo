"""Antigravity ACP 后端、进程内 HTTP MCP 桥接、安全审批门禁、.env 加载与 DE/DA 路由单元测试。"""

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import urllib.error
import urllib.request

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from etl_agent.api.feishu_adapter import (
    build_feishu_card_reply,
    clean_feishu_text,
    extract_feishu_message_text,
    route_da_command,
    route_de_command,
)
from etl_agent.context import RunContext
from etl_agent.policies.permission import decide_acp_permission
from etl_agent.runtime.acp_backend import (
    DEFAULT_ACP_MODEL,
    DEFAULT_SDK_MODEL,
    InProcessMCPServer,
    build_mcp_tool_schema,
    format_available_models_text,
    load_local_dotenv,
    normalize_model_name,
    resolve_agent_backend,
)
from etl_agent.tracing import append_trace

try:
    from fastapi.testclient import TestClient

    HAS_FASTAPI = True
except ImportError:
    HAS_FASTAPI = False


class TestACPBackendLogic(unittest.TestCase):
    def test_model_alias_normalization_for_acp(self) -> None:
        self.assertEqual(normalize_model_name("neon", "acp"), "gemini-4-neon-medium")
        self.assertEqual(normalize_model_name("opus", "acp"), "claude-opus-5-5-medium")
        self.assertEqual(normalize_model_name("sonnet-high", "acp"), "claude-sonnet-5-5-high")
        self.assertEqual(normalize_model_name("carbon", "acp"), "gemini-4-carbon-medium")
        self.assertEqual(normalize_model_name("orchestrator", "acp"), "gemini-pro-orchestrator-neon")
        self.assertEqual(normalize_model_name("claude-opus-5-5-high", "acp"), "claude-opus-5-5-high")
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(normalize_model_name(DEFAULT_SDK_MODEL, "acp"), DEFAULT_ACP_MODEL)
            self.assertEqual(normalize_model_name(None, "acp"), DEFAULT_ACP_MODEL)
            self.assertEqual(normalize_model_name(None, "sdk"), DEFAULT_SDK_MODEL)

    def test_backend_resolution_priority(self) -> None:
        with mock.patch.dict(os.environ, {"AGENT_BACKEND": "sdk"}, clear=False):
            self.assertEqual(resolve_agent_backend(), "sdk")
        with mock.patch.dict(os.environ, {"AGENT_BACKEND": "acp"}, clear=False):
            self.assertEqual(resolve_agent_backend(), "acp")
        with mock.patch.dict(os.environ, {"AGENT_BACKEND": "auto"}, clear=False):
            with mock.patch("etl_agent.runtime.acp_backend.find_agy_binary", return_value="/usr/local/bin/agy"):
                self.assertEqual(resolve_agent_backend(), "acp")
            with mock.patch("etl_agent.runtime.acp_backend.find_agy_binary", return_value=None):
                self.assertEqual(resolve_agent_backend(), "sdk")

    def test_mcp_tool_schema_and_in_process_server(self) -> None:
        called = []

        def sample_sql_tool(sql: str, limit: int = 10) -> dict:
            """执行只读 SQL 示例工具。"""
            called.append((sql, limit))
            return {"ok": True, "sql": sql, "limit": limit}

        schema = build_mcp_tool_schema(sample_sql_tool)
        self.assertEqual(schema["name"], "sample_sql_tool")
        self.assertEqual(schema["inputSchema"]["required"], ["sql"])
        self.assertEqual(schema["inputSchema"]["properties"]["limit"]["type"], "integer")
        self.assertEqual(schema["inputSchema"]["properties"]["limit"]["default"], 10)

        srv = InProcessMCPServer("etl_test_mcp", [sample_sql_tool])
        status, init_resp = srv.handle_jsonrpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        self.assertEqual(status, 200)
        self.assertEqual(init_resp["result"]["serverInfo"]["name"], "etl_test_mcp")

        status, notif_resp = srv.handle_jsonrpc({"jsonrpc": "2.0", "method": "notifications/initialized"})
        self.assertEqual(status, 202)
        self.assertIsNone(notif_resp)

        status, list_resp = srv.handle_jsonrpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        self.assertEqual(status, 200)
        self.assertEqual(len(list_resp["result"]["tools"]), 1)

        status, call_resp = srv.handle_jsonrpc(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "sample_sql_tool", "arguments": {"sql": "SELECT 1", "limit": 5}},
            }
        )
        self.assertEqual(status, 200)
        self.assertEqual(called, [("SELECT 1", 5)])
        body = json.loads(call_resp["result"]["content"][0]["text"])
        self.assertTrue(body["ok"])
        self.assertEqual(body["limit"], 5)

        status, err_resp = srv.handle_jsonrpc(
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "nonexistent"}}
        )
        self.assertEqual(status, 200)
        self.assertTrue(err_resp["result"]["isError"])

    def test_in_process_mcp_http_loopback(self) -> None:
        def ping_metric(date: str) -> dict:
            return {"date": date, "gmv": 910.5}

        srv = InProcessMCPServer("etl_http_test", [ping_metric])
        url = srv.start()
        try:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            req = urllib.request.Request(
                url,
                data=json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with opener.open(req, timeout=3.0) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["result"]["tools"][0]["name"], "ping_metric")

            with self.assertRaises(urllib.error.HTTPError) as ctx:
                opener.open(f"http://127.0.0.1:{srv.port}/.well-known/oauth-protected-resource", timeout=3.0)
            self.assertEqual(ctx.exception.code, 404)
        finally:
            srv.stop()

    def test_acp_permission_guardrail_whitelist(self) -> None:
        options = [
            {"optionId": "allow_once", "kind": "allow_once"},
            {"optionId": "reject_once", "kind": "reject_once"},
        ]
        dec_ok = decide_acp_permission(
            {
                "toolCall": {
                    "name": "call_mcp_tool",
                    "rawInput": {"ServerName": "etl_da_tools", "ToolName": "query_warehouse_sql"},
                },
                "options": options,
            },
            allowed_mcp_server="etl_da_tools",
            readonly_guard=True,
        )
        self.assertEqual(dec_ok["outcome"]["optionId"], "allow_once")

        dec_schema = decide_acp_permission(
            {
                "toolCall": {
                    "name": "read_file",
                    "kind": "read",
                    "rawInput": {"Path": "/Users/test/.gemini/antigravity-cli/mcp/etl_da_tools/query_warehouse_sql.json"},
                },
                "options": options,
            },
            allowed_mcp_server="etl_da_tools",
            readonly_guard=True,
        )
        self.assertEqual(dec_schema["outcome"]["optionId"], "allow_once")

        for bad_call in (
            {"name": "run_command", "rawInput": {"CommandLine": "rm -rf /"}},
            {"name": "write_file", "rawInput": {"Path": "/tmp/a.py"}},
            {"name": "edit_file", "rawInput": {"Path": "/tmp/a.py"}},
            {"name": "call_mcp_tool", "rawInput": {"ServerName": "qq-mail", "ToolName": "send_email"}},
            {"name": "read_file", "kind": "read", "rawInput": {"Path": "/etc/passwd"}},
        ):
            dec_bad = decide_acp_permission(
                {"toolCall": bad_call, "options": options},
                allowed_mcp_server="etl_da_tools",
                readonly_guard=True,
            )
            self.assertEqual(dec_bad["outcome"]["optionId"], "reject_once")

    def test_feishu_da_and_de_routes_and_card_footer(self) -> None:
        self.assertEqual(clean_feishu_text("@_user_1  你好 "), "你好")
        self.assertEqual(route_da_command("@_user_1 /models")["action"], "list_models")
        self.assertEqual(route_da_command("@_user_1 /model opus"), {"action": "set_model", "model": "opus"})
        self.assertEqual(route_da_command("@_user_1 切模型 sonnet"), {"action": "set_model", "model": "sonnet"})
        self.assertEqual(route_da_command("@_user_1 /model")["action"], "list_models")
        self.assertEqual(route_da_command("你好。")["action"], "ask")
        self.assertEqual(route_da_command("2026-12-19 的 GMV 是多少")["action"], "ask")

        self.assertEqual(route_de_command("你好。")["action"], "chat")
        self.assertEqual(route_de_command("帮我检查下脏数据情况")["action"], "chat")
        self.assertEqual(route_de_command("看明细")["action"], "dirty_rows")
        self.assertEqual(route_de_command("健康")["action"], "health")
        self.assertEqual(route_de_command("/reset")["action"], "reset")
        self.assertEqual(route_de_command("/model sonnet"), {"action": "set_model", "model": "sonnet"})

        card = build_feishu_card_reply(
            question="昨日 GMV",
            answer="1000.50 元",
            trace=[{"tool": "query_warehouse_sql"}],
            session_id="feishu-da-c1",
            model_name="gemini-4-neon-medium",
            backend="acp",
        )
        footer = card["card"]["body"]["elements"][-1]["content"]
        self.assertIn("acp", footer)
        self.assertIn("gemini-4-neon-medium", footer)

        help_txt = format_available_models_text("gemini-4-neon-medium", "acp")
        self.assertIn("/model opus", help_txt)
        self.assertIn("✅(当前)", help_txt)

    def test_load_local_dotenv_parses_and_preserves_existing_env(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            env_file = Path(tmpdir) / ".env"
            env_file.write_text(
                "# comment\n"
                "DE_FEISHU_APP_ID=cli_demo_de\n"
                'export DA_FEISHU_APP_ID="cli_demo_da"\n'
                "ACP_MODEL='claude-opus-5-5-medium'\n",
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {"ACP_MODEL": "gemini-4-neon-high"}, clear=True):
                loaded = load_local_dotenv(env_file)
                self.assertEqual(os.environ["DE_FEISHU_APP_ID"], "cli_demo_de")
                self.assertEqual(os.environ["DA_FEISHU_APP_ID"], "cli_demo_da")
                self.assertEqual(os.environ["ACP_MODEL"], "gemini-4-neon-high")
                self.assertNotIn("ACP_MODEL", loaded)

    def test_run_context_immutability_and_tracing_helper(self) -> None:
        ctx = RunContext(session_id="s1", user_id="u1", channel="feishu")
        ctx2 = ctx.with_session("s2")
        self.assertEqual(ctx.session_id, "s1")
        self.assertEqual(ctx2.session_id, "s2")
        self.assertEqual(ctx2.user_id, "u1")
        with self.assertRaises(Exception):
            ctx.user_id = "attacker"  # type: ignore[misc]

        sink = []
        append_trace(sink, "read_metrics_catalog", {}, "ok")
        self.assertEqual(len(sink), 1)
        self.assertEqual(sink[0]["tool"], "read_metrics_catalog")

    def test_extract_feishu_message_text_supports_text_and_rich_post(self) -> None:
        # 1) 普通 text 消息
        self.assertEqual(
            extract_feishu_message_text("text", json.dumps({"text": "@_user_1 查下 GMV"}, ensure_ascii=False)),
            "查下 GMV",
        )
        # 2) 飞书粘贴行内代码生成的 post 富文本（平铺结构）
        post_flat = json.dumps(
            {
                "title": "",
                "content": [
                    [{"tag": "at", "user_id": "ou_1"}, {"tag": "text", "text": "顺便同步一下，不要 INNER JOIN"}]
                ],
            },
            ensure_ascii=False,
        )
        self.assertEqual(extract_feishu_message_text("post", post_flat), "顺便同步一下，不要 INNER JOIN")
        # 3) 带 zh_cn 语言键的 post 富文本
        post_i18n = json.dumps(
            {
                "zh_cn": {
                    "title": "渠道口径",
                    "content": [[{"tag": "text", "text": "必须用 LEFT JOIN"}]],
                }
            },
            ensure_ascii=False,
        )
        self.assertEqual(extract_feishu_message_text("post", post_i18n), "渠道口径\n必须用 LEFT JOIN")
        # 4) 图片等不支持类型返回 None
        self.assertIsNone(extract_feishu_message_text("image", "{}"))


@unittest.skipUnless(HAS_FASTAPI, "系统 Python 未安装 fastapi/httpx，跳过服务接口测试")
class TestServiceEndpoints(unittest.TestCase):
    def test_de_and_da_independent_http_endpoints(self) -> None:
        from etl_agent.api.da_service import create_da_app
        from etl_agent.api.de_service import create_de_app

        class FakeRunner:
            def __init__(self) -> None:
                self.backend = "acp"
                self.model_name = "gemini-4-neon-medium"

            async def set_model(self, m: str) -> str:
                self.model_name = normalize_model_name(m, "acp")
                return self.model_name

            async def chat(self, message: str, session_id: str) -> dict:
                return {"ok": True, "session_id": session_id, "answer": f"DE: {message}", "model": self.model_name, "backend": self.backend, "trace": [], "tokens": 50}

            async def ask(self, question: str, session_id: str) -> dict:
                return {"ok": True, "session_id": session_id, "answer": f"DA: {question}", "model": self.model_name, "backend": self.backend, "trace": [], "tokens": 60}

            async def reset_session(self, session_id: str) -> bool:
                return True

            async def close(self) -> None:
                return

        de_client = TestClient(create_de_app(runner=FakeRunner()))
        self.assertEqual(de_client.get("/").status_code, 200)
        self.assertEqual(de_client.post("/api/model", json={"model": "opus"}).json()["model"], "claude-opus-5-5-medium")
        h1 = de_client.get("/health").json()
        self.assertEqual(h1["service"], "de-agent")
        self.assertEqual(h1["backend"], "acp")
        self.assertEqual(de_client.post("/api/chat", json={"message": "你好"}).json()["answer"], "DE: 你好")
        self.assertTrue(de_client.post("/api/sessions/s1/reset").json()["reset"])

        da_client = TestClient(create_da_app(runner=FakeRunner()))
        self.assertEqual(da_client.post("/api/model", json={"model": "sonnet"}).json()["model"], "claude-sonnet-5-5-medium")
        self.assertEqual(da_client.post("/api/ask", json={"question": "你好"}).json()["answer"], "DA: 你好")
        with mock.patch.dict(os.environ, {"FEISHU_APP_ID": "cli_old", "FEISHU_APP_SECRET": "old"}, clear=True):
            self.assertFalse(da_client.get("/health").json()["feishu_da_bot_configured"])
        with mock.patch.dict(os.environ, {"DA_FEISHU_APP_ID": "cli_da", "DA_FEISHU_APP_SECRET": "sec"}, clear=True):
            self.assertTrue(da_client.get("/health").json()["feishu_da_bot_configured"])


if __name__ == "__main__":
    unittest.main()
