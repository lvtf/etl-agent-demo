"""统一 Agent 运行时后端适配层: 支持 Antigravity ACP (`agy acp`) 与传统 Python SDK 双引擎切换。

核心价值（解决 Google AI Studio Free Tier 只能用低阶模型的问题）:
    1. 默认优先走 Antigravity ACP (`agy acp` + Google OAuth 登录态)，无需 `GEMINI_API_KEY`，
       直接解锁全系高阶旗舰模型（Gemini Neon / Gemini Carbon / Gemini Helium /
       Claude Opus 5.5 / Claude Sonnet 5.5 / Orchestrator）。
    2. 内置纯标准库进程内 Streamable HTTP MCP Server (`InProcessMCPServer`):
       将本地 Python 只读工具函数动态暴露为 `http://127.0.0.1:<port>/mcp`，
       由 `agy acp` 在 `session/new` 时挂载调用，工具仍在原 Python 进程内执行，
       完整保留 `trace_sink` 轨迹采集、只读 SQLite 门禁与业务状态。
    3. 确定性安全门禁（Permission Guardrail）:
       不传 `--dangerously-skip-permissions`，而是通过 ACP 的 `session/request_permission`
       回调实现白名单审批：仅自动放行本服务注册的只读 MCP 工具及其 Schema 读取，
       自动拒绝所有写文件、改代码、执行 Shell 命令或调用外部无关 MCP 的请求。
    4. 向后兼容:
       可通过环境变量 `AGENT_BACKEND=sdk` 随时切回传统 `google.antigravity` Python SDK，
       在无 `agy` 的 CI/容器环境中自动降级到 `sdk` 模式。
"""

import asyncio
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import inspect
import json
import os
from pathlib import Path
import shutil
import threading
import types
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Tuple, get_args, get_origin

PROJECT_ROOT = Path(__file__).resolve().parent
METRICS_CATALOG_PATH = PROJECT_ROOT / "docs" / "metrics_catalog.md"
DEFAULT_ACP_MODEL = "gemini-4-neon-medium"
DEFAULT_SDK_MODEL = "gemini-3.5-flash-lite"


def _direct_http_opener() -> urllib.request.OpenerDirector:
    """构造绕过系统代理的直连 Opener，确保本机 127.0.0.1 HTTP 调用不被代理劫持。"""
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def http_get_json(url: str, timeout_sec: float = 5.0) -> Dict[str, Any]:
    """发起普通本机直连 HTTP GET 请求并解析 JSON 响应。"""
    req = urllib.request.Request(url, method="GET")
    opener = _direct_http_opener()
    try:
        with opener.open(req, timeout=timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            if isinstance(data, dict):
                return {"ok": True, "url": url, "data": data}
            return {"ok": False, "url": url, "error": "服务端返回了非 JSON 对象"}
    except urllib.error.HTTPError as exc:
        try:
            detail = exc.read().decode("utf-8")
        except Exception:
            detail = str(exc)
        return {"ok": False, "url": url, "error": f"HTTP {exc.code}: {detail}"}
    except Exception as exc:
        return {"ok": False, "url": url, "error": str(exc)}


def http_post_json(
    url: str,
    payload: Optional[Dict[str, Any]] = None,
    timeout_sec: float = 120.0,
) -> Dict[str, Any]:
    """发起普通本机直连 HTTP POST JSON 请求并返回解析结果。"""
    raw = json.dumps(payload or {}, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=raw,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    opener = _direct_http_opener()
    try:
        with opener.open(req, timeout=timeout_sec) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            if isinstance(body, dict):
                return body
            return {"ok": False, "error": "服务端返回了非 JSON 对象"}
    except urllib.error.HTTPError as exc:
        try:
            detail = exc.read().decode("utf-8")
        except Exception:
            detail = str(exc)
        return {"ok": False, "error": f"HTTP {exc.code}: {detail}"}
    except Exception as exc:
        return {"ok": False, "error": f"无法连接服务 ({url}): {exc}"}


def configure_proxy_env() -> Optional[str]:
    """配置云端模型代理（HTTPS_PROXY）并放行本机回环地址（NO_PROXY）。"""
    https_proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
    if not https_proxy:
        fallback_proxy = (
            os.environ.get("HTTP_PROXY")
            or os.environ.get("http_proxy")
            or os.environ.get("ALL_PROXY")
            or os.environ.get("all_proxy")
        )
        if not fallback_proxy and hasattr(urllib.request, "getproxies_macosx_sysconf"):
            sys_proxies = urllib.request.getproxies_macosx_sysconf()
            if sys_proxies.get("https"):
                fallback_proxy = sys_proxies["https"]
            elif sys_proxies.get("http"):
                fallback_proxy = sys_proxies["http"]
            elif sys_proxies.get("socks"):
                socks_val = sys_proxies["socks"]
                if socks_val.startswith("http://"):
                    fallback_proxy = "socks5://" + socks_val[len("http://") :]
                else:
                    fallback_proxy = socks_val
        if fallback_proxy:
            normalized = fallback_proxy.replace("socks5h://", "socks5://")
            if normalized.startswith("socks://"):
                normalized = normalized.replace("socks://", "socks5://", 1)
            if "://" not in normalized:
                normalized = f"http://{normalized}"
            os.environ["HTTPS_PROXY"] = normalized
            os.environ["https_proxy"] = normalized
            os.environ["HTTP_PROXY"] = normalized
            os.environ["http_proxy"] = normalized
            https_proxy = normalized

    existing_no_proxy = os.environ.get("NO_PROXY") or os.environ.get("no_proxy") or ""
    no_proxy_entries = [x.strip() for x in existing_no_proxy.split(",") if x.strip()]
    for host in ("127.0.0.1", "localhost"):
        if host not in no_proxy_entries:
            no_proxy_entries.append(host)
    no_proxy_value = ",".join(no_proxy_entries)
    os.environ["NO_PROXY"] = no_proxy_value
    os.environ["no_proxy"] = no_proxy_value
    return https_proxy


def configure_feishu_and_gemini_proxy() -> Optional[str]:
    """双路分流: 云端模型走 HTTPS_PROXY，本机回环与飞书国内网关进 NO_PROXY 直连。"""
    https_proxy = configure_proxy_env()
    existing = os.environ.get("NO_PROXY") or os.environ.get("no_proxy") or ""
    entries = [x.strip() for x in existing.split(",") if x.strip()]
    for host in ("127.0.0.1", "localhost", "open.feishu.cn", ".feishu.cn", ".larksuite.com"):
        if host not in entries:
            entries.append(host)
    no_proxy_val = ",".join(entries)
    os.environ["NO_PROXY"] = no_proxy_val
    os.environ["no_proxy"] = no_proxy_val
    return https_proxy


def load_local_dotenv(env_path: Optional[Path] = None, override: bool = False) -> Dict[str, str]:
    """纯标准库读取项目根目录 `.env` 文件并注入进程环境变量（默认不覆盖终端已 export 的值）。"""
    target = Path(env_path) if env_path is not None else (Path(__file__).resolve().parent / ".env")
    loaded: Dict[str, str] = {}
    if not target.is_file():
        return loaded

    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if not key:
            continue
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if override or key not in os.environ:
            os.environ[key] = val
            loaded[key] = val
    return loaded

# 飞书群与环境变量可用的快捷别名 -> 真实 agy acp modelId
ACP_MODEL_ALIASES: Dict[str, str] = {
    "neon": "gemini-4-neon-medium",
    "neon-low": "gemini-4-neon-low",
    "neon-medium": "gemini-4-neon-medium",
    "neon-high": "gemini-4-neon-high",
    "neon-xhigh": "gemini-4-neon-xhigh",
    "carbon": "gemini-4-carbon-medium",
    "carbon-low": "gemini-4-carbon-low",
    "carbon-medium": "gemini-4-carbon-medium",
    "carbon-high": "gemini-4-carbon-high",
    "helium": "gemini-helium-medium",
    "helium-low": "gemini-helium-low",
    "helium-medium": "gemini-helium-medium",
    "helium-high": "gemini-helium-high",
    "hydrogen": "gemini-4-hydrogen-medium",
    "hydrogen-high": "gemini-4-hydrogen-high",
    "orchestrator": "gemini-pro-orchestrator-neon",
    "orchestrator-neon": "gemini-pro-orchestrator-neon",
    "orchestrator-carbon": "gemini-pro-orchestrator",
    "opus": "claude-opus-5-5-medium",
    "opus-low": "claude-opus-5-5-low",
    "opus-medium": "claude-opus-5-5-medium",
    "opus-high": "claude-opus-5-5-high",
    "sonnet": "claude-sonnet-5-5-medium",
    "sonnet-low": "claude-sonnet-5-5-low",
    "sonnet-medium": "claude-sonnet-5-5-medium",
    "sonnet-high": "claude-sonnet-5-5-high",
}

RECOMMENDED_ACP_MODELS: List[Dict[str, str]] = [
    {"alias": "neon", "model_id": "gemini-4-neon-medium", "desc": "Gemini Neon (Medium) · 旗舰默认主力"},
    {"alias": "neon-high", "model_id": "gemini-4-neon-high", "desc": "Gemini Neon (High) · 深度复杂归因"},
    {"alias": "opus", "model_id": "claude-opus-5-5-medium", "desc": "Claude Opus 5.5 (Medium) · 顶级推理与报告写作"},
    {"alias": "sonnet", "model_id": "claude-sonnet-5-5-medium", "desc": "Claude Sonnet 5.5 (Medium) · 均衡快速高质"},
    {"alias": "carbon", "model_id": "gemini-4-carbon-medium", "desc": "Gemini Carbon (Medium) · 前沿深度分析"},
    {"alias": "helium", "model_id": "gemini-helium-medium", "desc": "Gemini Helium (Medium) · 极速高性价比"},
    {"alias": "orchestrator", "model_id": "gemini-pro-orchestrator-neon", "desc": "Orchestrator (Neon) · 复杂多步编排"},
]


@dataclass
class AgentChatResult:
    """统一的一次对话返回结果（ACP 与 SDK 两套后端共用）。"""

    text: str
    usage: Dict[str, int] = field(default_factory=dict)
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    thoughts: List[str] = field(default_factory=list)
    model: str = ""
    backend: str = ""
    stop_reason: str = ""

    @property
    def total_tokens(self) -> int:
        return int(self.usage.get("total_token_count", 0) or 0)


def find_agy_binary() -> Optional[str]:
    """定位本机 Antigravity CLI (`agy`) 可执行文件路径。"""
    env_bin = os.environ.get("AGY_BIN", "").strip()
    if env_bin and os.path.isfile(env_bin) and os.access(env_bin, os.X_OK):
        return env_bin

    found = shutil.which("agy")
    if found:
        return found

    home_candidate = Path.home() / ".local" / "bin" / "agy"
    if home_candidate.is_file() and os.access(str(home_candidate), os.X_OK):
        return str(home_candidate)

    return None


def resolve_agent_backend(explicit_backend: Optional[str] = None) -> str:
    """解析运行时引擎: 'acp'（优先，复用本机 agy 登录态）或 'sdk'（兼容传统 GEMINI_API_KEY）。"""
    raw = (explicit_backend or os.environ.get("AGENT_BACKEND") or "auto").strip().lower()
    if raw in ("acp", "sdk"):
        return raw
    # auto 模式: 只要本机装了 agy 就优先走 ACP 高阶模型；否则回退 SDK
    return "acp" if find_agy_binary() else "sdk"


def normalize_model_name(model_name: Optional[str], backend: str) -> str:
    """将用户/飞书输入的模型别名归一化为目标引擎真实 Model ID。"""
    raw = (model_name or "").strip()
    if not raw:
        if backend == "acp":
            raw = (
                os.environ.get("ACP_MODEL")
                or os.environ.get("GEMINI_MODEL")
                or DEFAULT_ACP_MODEL
            ).strip()
        else:
            raw = (os.environ.get("GEMINI_MODEL") or DEFAULT_SDK_MODEL).strip()

    if backend == "acp":
        lowered = raw.lower()
        if lowered in ACP_MODEL_ALIASES:
            return ACP_MODEL_ALIASES[lowered]
        # 若用户传了旧的 Free Tier 低阶模型名且没有显式指定 ACP_MODEL，自动升级到默认旗舰模型
        if lowered == DEFAULT_SDK_MODEL and not os.environ.get("ACP_MODEL"):
            return DEFAULT_ACP_MODEL
        return raw

    return raw


def format_available_models_text(
    current_model: str,
    backend: str,
    live_models: Optional[List[Dict[str, str]]] = None,
) -> str:
    """格式化飞书/终端可读的模型清单与切换指令提示。"""
    lines = [
        f"🧠 当前运行引擎: `{backend}` | 当前模型: `{current_model}`",
        "",
        "推荐高阶模型快捷切换指令（直接发给机器人即可生效）：",
    ]
    for item in RECOMMENDED_ACP_MODELS:
        marker = " ✅(当前)" if item["model_id"] == current_model else ""
        lines.append(
            f"- `/model {item['alias']}` → `{item['model_id']}`（{item['desc']}）{marker}"
        )

    if live_models:
        all_ids = [m.get("modelId", "") for m in live_models if m.get("modelId")]
        if all_ids:
            lines.append("")
            lines.append(f"本机 `agy acp` 实时探测到 {len(all_ids)} 个可用模型，也可直接输入完整 ID，例如 `/model {all_ids[0]}`。")
    return "\n".join(lines)


def _python_type_to_json_schema(annotation: Any) -> Dict[str, Any]:
    """将 Python 类型标注转为标准 JSON Schema（兼容 Python 3.9+）。"""
    if annotation is inspect.Parameter.empty or annotation is Any:
        return {"type": "string"}
    if annotation is str:
        return {"type": "string"}
    if annotation is int:
        return {"type": "integer"}
    if annotation is float:
        return {"type": "number"}
    if annotation is bool:
        return {"type": "boolean"}
    if annotation is dict:
        return {"type": "object"}
    if annotation is list:
        return {"type": "array"}

    origin = get_origin(annotation)
    args = get_args(annotation)

    if origin in (list, tuple):
        item_schema = _python_type_to_json_schema(args[0]) if args else {"type": "string"}
        return {"type": "array", "items": item_schema}
    if origin is dict:
        return {"type": "object"}
    # Optional[T] / Union[T, None]
    union_types = (getattr(types, "UnionType", None),)
    if str(origin).endswith("Union") or (origin in union_types and origin is not None):
        non_none = [a for a in args if a is not type(None)]
        if len(non_none) == 1:
            return _python_type_to_json_schema(non_none[0])
    return {"type": "string"}


def build_mcp_tool_schema(func: Callable[..., Any]) -> Dict[str, Any]:
    """从 Python 函数的签名与 docstring 自动生成标准 MCP tool schema。"""
    sig = inspect.signature(func)
    properties: Dict[str, Any] = {}
    required: List[str] = []

    for param_name, param in sig.parameters.items():
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        prop = _python_type_to_json_schema(param.annotation)
        if param.default is inspect.Parameter.empty:
            required.append(param_name)
        else:
            if isinstance(param.default, (str, int, float, bool)):
                prop["default"] = param.default
        properties[param_name] = prop

    doc = inspect.getdoc(func) or f"执行本地只读工具 {func.__name__}"
    return {
        "name": func.__name__,
        "description": doc,
        "inputSchema": {
            "type": "object",
            "properties": properties,
            "required": required,
        },
    }


class InProcessMCPServer:
    """纯标准库进程内 Streamable HTTP MCP Server。

    将一组本地 Python 函数以标准 MCP 协议暴露在 `http://127.0.0.1:<ephemeral_port>/mcp`，
    供 `agy acp` 子进程直接回调执行，不产生额外工具子进程，且天然共享 `trace_sink` 等状态。
    """

    def __init__(self, server_name: str, tools: List[Callable[..., Any]]) -> None:
        self.server_name = server_name
        self._tool_map: Dict[str, Callable[..., Any]] = {fn.__name__: fn for fn in tools}
        self._tool_schemas: List[Dict[str, Any]] = [build_mcp_tool_schema(fn) for fn in tools]
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self.port: int = 0

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/mcp"

    def handle_jsonrpc(self, req: Dict[str, Any]) -> Tuple[int, Optional[Dict[str, Any]]]:
        """纯函数式 JSON-RPC 2.0 分发（方便单测直接调用验证，无需起端口）。"""
        method = str(req.get("method") or "")
        req_id = req.get("id")

        if method.startswith("notifications/"):
            return 202, None

        if method == "server/discover":
            return 200, {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "serverInfo": {"name": self.server_name, "version": "1.0.0"},
                    "capabilities": {"tools": {}},
                },
            }

        if method == "initialize":
            return 200, {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": self.server_name, "version": "1.0.0"},
                },
            }

        if method == "ping":
            return 200, {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return 200, {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": self._tool_schemas},
            }

        if method == "tools/call":
            params = req.get("params") or {}
            tool_name = str(params.get("name") or "")
            arguments = params.get("arguments") or {}
            fn = self._tool_map.get(tool_name)
            if fn is None:
                return 200, {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "isError": True,
                        "content": [{"type": "text", "text": f"未知工具: {tool_name}"}],
                    },
                }
            try:
                if not isinstance(arguments, dict):
                    arguments = {}
                raw_result = fn(**arguments)
                if isinstance(raw_result, str):
                    text_out = raw_result
                else:
                    text_out = json.dumps(raw_result, ensure_ascii=False)
                return 200, {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": text_out}],
                    },
                }
            except Exception as exc:
                return 200, {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "isError": True,
                        "content": [{"type": "text", "text": f"工具执行失败 ({tool_name}): {exc}"}],
                    },
                }

        return 200, {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def start(self) -> str:
        if self._httpd is not None:
            return self.url

        mcp_server = self

        class _MCPHTTPHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                # agy 会探测 /.well-known/oauth-protected-resource，返回 404 表示免 OAuth 本地服务
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_DELETE(self) -> None:  # noqa: N802
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_POST(self) -> None:  # noqa: N802
                try:
                    content_length = int(self.headers.get("Content-Length", "0") or "0")
                    body_bytes = self.rfile.read(content_length)
                    payload = json.loads(body_bytes.decode("utf-8"))
                except Exception as exc:
                    err = json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": None,
                            "error": {"code": -32700, "message": f"Parse error: {exc}"},
                        }
                    ).encode("utf-8")
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)
                    return

                status, resp = mcp_server.handle_jsonrpc(payload)
                if resp is None:
                    self.send_response(status)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return

                raw = json.dumps(resp, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _MCPHTTPHandler)
        self._httpd.daemon_threads = True
        self.port = int(self._httpd.server_address[1])
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            name=f"inproc-mcp-{self.server_name}",
            daemon=True,
        )
        self._thread.start()
        return self.url

    def stop(self) -> None:
        if self._httpd is not None:
            try:
                self._httpd.shutdown()
                self._httpd.server_close()
            except Exception:
                pass
            self._httpd = None
            self._thread = None


def decide_acp_permission(
    params: Dict[str, Any],
    allowed_mcp_server: Optional[str],
    readonly_guard: bool = True,
) -> Dict[str, Any]:
    """ACP `session/request_permission` 确定性安全审批策略。

    白名单规则（当 readonly_guard=True）:
        1. 允许 `call_mcp_tool` 调用本服务注入的 `allowed_mcp_server`；
        2. 允许 `read_file` 读取 `~/.gemini/antigravity-cli/mcp/<allowed_mcp_server>/` 下的工具 Schema 文件；
        3. 拒绝所有写文件、编辑代码、执行 Shell 命令 (`run_command`) 以及调用外部无关 MCP Server（如 feishu/github/qq-mail）。
    """
    options = params.get("options") or []

    def _pick_option(preferred_kinds: Tuple[str, ...]) -> Optional[str]:
        for kind in preferred_kinds:
            for opt in options:
                if opt.get("kind") == kind and opt.get("optionId"):
                    return str(opt["optionId"])
        return None

    allow_id = _pick_option(("allow_always", "allow_once")) or (
        str(options[0]["optionId"]) if options and options[0].get("optionId") else "allow_once"
    )
    reject_id = _pick_option(("reject_once", "reject_always"))

    if not readonly_guard:
        return {"outcome": {"outcome": "selected", "optionId": allow_id}}

    tool_call = params.get("toolCall") or {}
    tool_name = str(tool_call.get("name") or "").strip()
    tool_kind = str(tool_call.get("kind") or "").strip().lower()
    raw_input = tool_call.get("rawInput") or tool_call.get("args") or {}
    if not isinstance(raw_input, dict):
        raw_input = {}

    approved = False
    if allowed_mcp_server:
        # 1) 直接调用本服务专属 MCP 工具
        if tool_name == "call_mcp_tool":
            server_name = str(raw_input.get("ServerName") or raw_input.get("server_name") or "")
            if server_name == allowed_mcp_server:
                approved = True
        # 2) agy acp 懒加载 MCP Schema 时会 read_file 读取对应 JSON Schema
        elif tool_name == "read_file" or tool_kind == "read":
            target_path = str(raw_input.get("Path") or raw_input.get("path") or "")
            if f"/mcp/{allowed_mcp_server}/" in target_path.replace("\\", "/"):
                approved = True

    if approved:
        return {"outcome": {"outcome": "selected", "optionId": allow_id}}

    if reject_id:
        return {"outcome": {"outcome": "selected", "optionId": reject_id}}
    return {"outcome": {"outcome": "cancelled"}}


def _build_acp_system_prompt(
    base_instructions: str,
    mcp_server_name: Optional[str],
    tool_names: List[str],
) -> str:
    """为 ACP 会话补充严格的工具边界约束，引导模型优先使用注入的只读 MCP 工具。"""
    if mcp_server_name and tool_names:
        tool_list_str = "、".join(f"`{n}`" for n in tool_names)
        guard = (
            "\n\n[运行时工具与安全隔离强制约束]\n"
            f"- 本会话为你注册了专属只读 MCP Server `{mcp_server_name}`，包含工具：{tool_list_str}。\n"
            f"- 你必须且只能通过 `call_mcp_tool(ServerName=\"{mcp_server_name}\", ...)` 调用上述专属工具完成查数/质检/派活任务。\n"
            "- 严禁调用任何本地 Shell 命令（`run_command`）、文件修改工具（`write_file`/`edit_file`），"
            "也严禁调用 `feishu`、`github`、`qq-mail` 等其他外部 MCP Server。\n"
            "- 若用户请求删除、修改或写入数据，请直接明确拒绝并说明只读权限边界。"
        )
    else:
        guard = (
            "\n\n[运行时纯大脑隔离约束]\n"
            "- 本角色为纯大脑汇总节点，严禁调用任何文件读取、Shell 命令或外部 MCP 工具，只能基于对话输入内容进行分析与总结。"
        )
    return (base_instructions or "").strip() + guard


def _prepare_acp_env() -> Dict[str, str]:
    """确保 agy acp 子进程能直连本机 127.0.0.1 HTTP MCP Server，同时保留云端代理。"""
    env = dict(os.environ)
    existing = env.get("NO_PROXY") or env.get("no_proxy") or ""
    entries = [x.strip() for x in existing.split(",") if x.strip()]
    for host in ("127.0.0.1", "localhost"):
        if host not in entries:
            entries.append(host)
    no_proxy_val = ",".join(entries)
    env["NO_PROXY"] = no_proxy_val
    env["no_proxy"] = no_proxy_val
    return env


class ACPAgentAdapter:
    """基于本机 `agy acp` (JSON-RPC over stdio) + 进程内 HTTP MCP 的高阶模型 Agent 客户端。"""

    def __init__(
        self,
        model_name: str,
        system_instructions: str,
        cwd: Path,
        tools: Optional[List[Callable[..., Any]]] = None,
        mcp_server_name: str = "etl_agent_tools",
        readonly_guard: bool = True,
        agy_bin: Optional[str] = None,
        on_tool_call: Optional[Callable[[str, Dict[str, Any]], None]] = None,
    ) -> None:
        self.backend = "acp"
        self.model_name = normalize_model_name(model_name, "acp")
        self.system_instructions = system_instructions
        self.cwd = Path(cwd)
        self.tools = list(tools or [])
        self.mcp_server_name = mcp_server_name
        self.readonly_guard = readonly_guard
        self.agy_bin = agy_bin or find_agy_binary()
        self.on_tool_call = on_tool_call

        self._mcp_server: Optional[InProcessMCPServer] = None
        self._proc: Optional[asyncio.subprocess.Process] = None
        self._stderr_task: Optional[asyncio.Task] = None
        self._req_id: int = 0
        self._session_id: Optional[str] = None
        self._available_models: List[Dict[str, str]] = []
        self._lock = asyncio.Lock()

    @property
    def available_models(self) -> List[Dict[str, str]]:
        return list(self._available_models)

    async def __aenter__(self) -> "ACPAgentAdapter":
        await self.start()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()

    async def _send_jsonrpc(self, payload: Dict[str, Any]) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise RuntimeError("agy acp 子进程尚未启动")
        line = json.dumps(payload, ensure_ascii=False) + "\n"
        self._proc.stdin.write(line.encode("utf-8"))
        await self._proc.stdin.drain()

    async def _request(
        self,
        method: str,
        params: Dict[str, Any],
        on_notification: Optional[Callable[[Dict[str, Any]], None]] = None,
        timeout: float = 180.0,
    ) -> Dict[str, Any]:
        if self._proc is None or self._proc.stdout is None:
            raise RuntimeError("agy acp 子进程尚未启动")

        self._req_id += 1
        req_id = self._req_id
        await self._send_jsonrpc(
            {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}
        )

        allowed_server = self.mcp_server_name if self.tools else None

        async def _read_loop() -> Dict[str, Any]:
            assert self._proc is not None and self._proc.stdout is not None
            while True:
                raw_line = await self._proc.stdout.readline()
                if not raw_line:
                    rc = self._proc.returncode
                    raise RuntimeError(f"agy acp 进程意外退出 (returncode={rc})")
                text_line = raw_line.decode("utf-8", errors="replace").strip()
                if not text_line:
                    continue
                try:
                    msg = json.loads(text_line)
                except json.JSONDecodeError:
                    continue

                # 1) 处理服务端反向发来的权限审批请求（安全白名单拦截）
                if "method" in msg and "id" in msg:
                    srv_method = msg.get("method")
                    srv_id = msg.get("id")
                    if srv_method == "session/request_permission":
                        decision = decide_acp_permission(
                            params=msg.get("params") or {},
                            allowed_mcp_server=allowed_server,
                            readonly_guard=self.readonly_guard,
                        )
                        await self._send_jsonrpc(
                            {"jsonrpc": "2.0", "id": srv_id, "result": decision}
                        )
                    else:
                        await self._send_jsonrpc(
                            {
                                "jsonrpc": "2.0",
                                "id": srv_id,
                                "error": {
                                    "code": -32601,
                                    "message": f"Unsupported client method: {srv_method}",
                                },
                            }
                        )
                    continue

                # 2) 命中本次请求的响应
                if msg.get("id") == req_id:
                    if "error" in msg and msg["error"] is not None:
                        err = msg["error"]
                        raise RuntimeError(
                            f"ACP 请求 {method} 失败: {err.get('message') or err}"
                        )
                    return msg.get("result") or {}

                # 3) 服务端流式推送通知（session/update）
                if on_notification is not None:
                    on_notification(msg)

        return await asyncio.wait_for(_read_loop(), timeout=timeout)

    async def start(self) -> None:
        if self._proc is not None and self._proc.returncode is None:
            return

        if not self.agy_bin:
            raise RuntimeError(
                "未找到本机 `agy` (Antigravity CLI)，请确认已安装并登录，或设置 AGENT_BACKEND=sdk。"
            )

        mcp_servers: List[Dict[str, Any]] = []
        tool_names = [fn.__name__ for fn in self.tools]
        if self.tools:
            self._mcp_server = InProcessMCPServer(
                server_name=self.mcp_server_name,
                tools=self.tools,
            )
            mcp_url = self._mcp_server.start()
            mcp_servers.append(
                {
                    "type": "http",
                    "name": self.mcp_server_name,
                    "url": mcp_url,
                    "headers": [],
                }
            )

        self._proc = await asyncio.create_subprocess_exec(
            self.agy_bin,
            "acp",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=str(self.cwd),
            env=_prepare_acp_env(),
            limit=10 * 1024 * 1024,
        )

        async def _drain_stderr() -> None:
            assert self._proc is not None and self._proc.stderr is not None
            try:
                while True:
                    line = await self._proc.stderr.readline()
                    if not line:
                        break
            except Exception:
                pass

        self._stderr_task = asyncio.create_task(_drain_stderr())

        await self._request(
            "initialize",
            {
                "protocolVersion": 1,
                "clientCapabilities": {},
                "clientInfo": {"name": "etl-agent-demo", "version": "1.0.0"},
            },
            timeout=30.0,
        )

        full_system = _build_acp_system_prompt(
            base_instructions=self.system_instructions,
            mcp_server_name=self.mcp_server_name if self.tools else None,
            tool_names=tool_names,
        )
        sess_result = await self._request(
            "session/new",
            {
                "cwd": str(self.cwd),
                "mcpServers": mcp_servers,
                "_meta": {
                    "antigravity": {
                        "systemPrompt": {"append": full_system},
                    }
                },
            },
            timeout=45.0,
        )
        self._session_id = str(sess_result.get("sessionId") or "")
        models_block = sess_result.get("models") or {}
        self._available_models = list(models_block.get("availableModels") or [])

        if self.model_name and self._session_id:
            await self._request(
                "session/set_model",
                {"sessionId": self._session_id, "modelId": self.model_name},
                timeout=20.0,
            )

    async def set_model(self, model_name: str) -> str:
        """热切换当前 ACP 会话的高阶模型（无需重启服务）。"""
        normalized = normalize_model_name(model_name, "acp")
        async with self._lock:
            self.model_name = normalized
            if self._proc is not None and self._proc.returncode is None and self._session_id:
                await self._request(
                    "session/set_model",
                    {"sessionId": self._session_id, "modelId": normalized},
                    timeout=20.0,
                )
        return normalized

    async def ask(self, prompt: str, timeout: float = 180.0) -> AgentChatResult:
        async with self._lock:
            if self._proc is None or self._proc.returncode is not None:
                await self.start()
            assert self._session_id is not None

            answer_parts: List[str] = []
            thought_parts: List[str] = []
            tool_calls: List[Dict[str, Any]] = []

            def _on_notify(msg: Dict[str, Any]) -> None:
                if msg.get("method") != "session/update":
                    return
                update = (msg.get("params") or {}).get("update") or {}
                utype = update.get("sessionUpdate")
                if utype == "agent_message_chunk":
                    content = update.get("content") or {}
                    if content.get("type") == "text":
                        answer_parts.append(str(content.get("text") or ""))
                elif utype == "agent_thought_chunk":
                    content = update.get("content") or {}
                    if content.get("type") == "text":
                        thought_parts.append(str(content.get("text") or ""))
                elif utype == "tool_call":
                    tname = str(update.get("name") or "")
                    targs = update.get("args") or update.get("rawInput") or {}
                    if not isinstance(targs, dict):
                        targs = {}
                    # 若是 call_mcp_tool，把真正的业务工具名提取出来方便日志观测
                    display_name = tname
                    display_args = targs
                    if tname == "call_mcp_tool" and targs.get("ToolName"):
                        display_name = str(targs["ToolName"])
                        display_args = targs.get("Arguments") or {}
                    tool_calls.append({"name": display_name, "args": display_args})
                    if self.on_tool_call is not None:
                        try:
                            self.on_tool_call(display_name, display_args)
                        except Exception:
                            pass

            res = await self._request(
                "session/prompt",
                {
                    "sessionId": self._session_id,
                    "prompt": [{"type": "text", "text": prompt}],
                },
                on_notification=_on_notify,
                timeout=timeout,
            )

            raw_usage = res.get("usage") or {}
            usage_dict = {
                "prompt_token_count": int(raw_usage.get("inputTokens", 0) or 0),
                "cached_content_token_count": int(raw_usage.get("cachedReadTokens", 0) or 0),
                "candidates_token_count": int(raw_usage.get("outputTokens", 0) or 0),
                "thoughts_token_count": int(raw_usage.get("thoughtTokens", 0) or 0),
                "total_token_count": int(raw_usage.get("totalTokens", 0) or 0),
            }

            return AgentChatResult(
                text="".join(answer_parts).strip(),
                usage=usage_dict,
                tool_calls=tool_calls,
                thoughts=thought_parts,
                model=self.model_name,
                backend="acp",
                stop_reason=str(res.get("stopReason") or ""),
            )

    async def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.returncode is None:
                    self._proc.terminate()
                    try:
                        await asyncio.wait_for(self._proc.wait(), timeout=3.0)
                    except asyncio.TimeoutError:
                        self._proc.kill()
                        await self._proc.wait()
            except Exception:
                pass
            self._proc = None
        if self._stderr_task is not None:
            self._stderr_task.cancel()
            self._stderr_task = None
        if self._mcp_server is not None:
            self._mcp_server.stop()
            self._mcp_server = None
        self._session_id = None


class SDKAgentAdapter:
    """兼容旧版 `google.antigravity` Python SDK (`GEMINI_API_KEY`) 的统一适配器。"""

    def __init__(
        self,
        model_name: str,
        system_instructions: str,
        cwd: Path,
        tools: Optional[List[Callable[..., Any]]] = None,
        on_tool_call: Optional[Callable[[str, Dict[str, Any]], None]] = None,
    ) -> None:
        self.backend = "sdk"
        self.model_name = normalize_model_name(model_name, "sdk")
        self.system_instructions = system_instructions
        self.cwd = Path(cwd)
        self.tools = list(tools or [])
        self.on_tool_call = on_tool_call
        self._agent: Optional[Any] = None
        self._lock = asyncio.Lock()

    @property
    def available_models(self) -> List[Dict[str, str]]:
        return [{"modelId": self.model_name, "name": self.model_name}]

    async def __aenter__(self) -> "SDKAgentAdapter":
        await self.start()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()

    async def start(self) -> None:
        if self._agent is not None:
            return
        if not os.environ.get("GEMINI_API_KEY"):
            raise RuntimeError(
                "当前处于 AGENT_BACKEND=sdk 模式但未配置 GEMINI_API_KEY；"
                "请先 export GEMINI_API_KEY，或安装登录 agy 后切回默认 ACP 模式。"
            )
        from google.antigravity import Agent, CapabilitiesConfig, LocalAgentConfig

        configure_proxy_env()
        config = LocalAgentConfig(
            model=self.model_name,
            system_instructions=self.system_instructions,
            workspaces=[str(self.cwd)],
            capabilities=CapabilitiesConfig(enable_subagents=False, enabled_tools=[]),
            tools=self.tools,
        )
        agent = Agent(config)
        await agent.__aenter__()
        self._agent = agent

    async def set_model(self, model_name: str) -> str:
        normalized = normalize_model_name(model_name, "sdk")
        async with self._lock:
            self.model_name = normalized
            if self._agent is not None:
                await self._agent.__aexit__(None, None, None)
                self._agent = None
        return normalized

    async def ask(self, prompt: str, timeout: float = 180.0) -> AgentChatResult:
        from google.antigravity.types import Text, Thought, ToolCall

        async with self._lock:
            if self._agent is None:
                await self.start()
            response = await self._agent.chat(prompt)
            answer_parts: List[str] = []
            thought_parts: List[str] = []
            tool_calls: List[Dict[str, Any]] = []
            async for chunk in response.chunks:
                if isinstance(chunk, Text):
                    answer_parts.append(chunk.text)
                elif isinstance(chunk, Thought):
                    thought_parts.append(chunk.text)
                elif isinstance(chunk, ToolCall):
                    args = chunk.args or {}
                    tool_calls.append({"name": chunk.name, "args": args})
                    if self.on_tool_call is not None:
                        try:
                            self.on_tool_call(chunk.name, args)
                        except Exception:
                            pass

            usage_dict: Dict[str, int] = {}
            if response.usage_metadata is not None:
                usage_dict = {
                    "prompt_token_count": int(
                        getattr(response.usage_metadata, "prompt_token_count", 0) or 0
                    ),
                    "cached_content_token_count": int(
                        getattr(response.usage_metadata, "cached_content_token_count", 0) or 0
                    ),
                    "candidates_token_count": int(
                        getattr(response.usage_metadata, "candidates_token_count", 0) or 0
                    ),
                    "thoughts_token_count": int(
                        getattr(response.usage_metadata, "thoughts_token_count", 0) or 0
                    ),
                    "total_token_count": int(
                        getattr(response.usage_metadata, "total_token_count", 0) or 0
                    ),
                }

            return AgentChatResult(
                text="".join(answer_parts).strip(),
                usage=usage_dict,
                tool_calls=tool_calls,
                thoughts=thought_parts,
                model=self.model_name,
                backend="sdk",
                stop_reason="end_turn",
            )

    async def close(self) -> None:
        if self._agent is not None:
            try:
                await self._agent.__aexit__(None, None, None)
            except Exception:
                pass
            self._agent = None


def create_unified_agent(
    *,
    system_instructions: str,
    cwd: Path,
    tools: Optional[List[Callable[..., Any]]] = None,
    model_name: Optional[str] = None,
    backend: Optional[str] = None,
    mcp_server_name: str = "etl_agent_tools",
    readonly_guard: bool = True,
    on_tool_call: Optional[Callable[[str, Dict[str, Any]], None]] = None,
) -> Any:
    """统一工厂: 默认优先创建 Antigravity ACP 高阶模型 Agent，无 agy 或显式指定时回退 SDK。"""
    resolved_backend = resolve_agent_backend(backend)
    resolved_model = normalize_model_name(model_name, resolved_backend)
    if resolved_backend == "acp":
        return ACPAgentAdapter(
            model_name=resolved_model,
            system_instructions=system_instructions,
            cwd=cwd,
            tools=tools,
            mcp_server_name=mcp_server_name,
            readonly_guard=readonly_guard,
            on_tool_call=on_tool_call,
        )
    return SDKAgentAdapter(
        model_name=resolved_model,
        system_instructions=system_instructions,
        cwd=cwd,
        tools=tools,
        on_tool_call=on_tool_call,
    )
