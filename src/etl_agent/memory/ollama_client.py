"""本机 Ollama 轻量直连客户端与零依赖中英文 FTS5 分词器。

功能:
    1. embed_text_via_ollama(): 调本机 /api/embed (默认 bge-m3, 1024 维) 生成语义向量；
    2. extract_atomic_facts_via_ollama(): 调本机 /api/chat (默认 qwen2.5:3b) 抽取 0~3 条原子事实；
    3. parse_extracted_facts_json(): 容错解析小模型返回的 JSON 事实列表；
    4. tokenize_for_fts(): 零依赖英文/SQL 标识符原词 + 中文 2-gram 分词器。

设计原则:
    - 纯标准库实现（兼容 Python 3.9+）；
    - 显式通过 ProxyHandler({}) 绕过系统代理，确保直连 http://127.0.0.1:11434；
    - 任何网络/模型不可用异常由上层优雅捕获，绝不阻塞主对话。
"""

import json
import os
import re
import urllib.request
from typing import Any, Dict, List, Optional

DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_EMBED_MODEL = "bge-m3"
DEFAULT_EXTRACT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_OLLAMA_EXTRACT_MODEL = "qwen2.5:3b"

_ASCII_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_VALID_SCOPES = {"de", "da", "global"}
_VALID_CATEGORIES = {"metric", "pitfall", "preference", "project", "fact"}
_MAX_FACTS_PER_TURN = 3

_EXTRACT_SYSTEM_PROMPT = (
    "你是数据开发团队的长期记忆提炼器。请阅读一轮「用户提问 + 助手回答」，"
    "只提炼真正值得跨会话长期记住的原子事实（最多 3 条）。\n"
    "提炼规则：\n"
    "1. 只保留高价值信息：官方指标口径、表结构/字段坑点、ETL 排错结论、用户明确偏好或项目关键约定；\n"
    "2. 如果是普通寒暄（你好、谢谢、在吗）、测试指令或没有长期价值的临时闲聊，必须返回空数组 {\"facts\": []}；\n"
    "3. 每条 content 必须是完整、独立、精炼的一句话（不超过 150 字），不要写“用户说/助手说”；\n"
    "4. 严格只输出 JSON 对象，格式为：\n"
    "{\"facts\": [{\"content\": \"...\", \"scope\": \"de|da|global\", "
    "\"category\": \"metric|pitfall|preference|project|fact\", \"importance\": 1到5}]}"
)


def _direct_http_opener() -> urllib.request.OpenerDirector:
    """构造绕过系统代理的直连 Opener，避免本机 Ollama 请求被代理劫持。"""
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def get_ollama_base_url(base_url: Optional[str] = None) -> str:
    raw = base_url or os.environ.get("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL)
    return str(raw or DEFAULT_OLLAMA_BASE_URL).strip().rstrip("/")


def get_embed_model_name(model_name: Optional[str] = None) -> str:
    raw = model_name or os.environ.get("ETL_MEMORY_EMBED_MODEL", DEFAULT_EMBED_MODEL)
    return str(raw or DEFAULT_EMBED_MODEL).strip()


def get_extract_model_name(model_name: Optional[str] = None) -> str:
    raw = model_name or os.environ.get("ETL_MEMORY_EXTRACT_MODEL", DEFAULT_EXTRACT_MODEL)
    return str(raw or DEFAULT_EXTRACT_MODEL).strip()


def resolve_extract_provider(provider: Optional[str] = None) -> str:
    """解析 L3-1 提炼模型通道：优先读 ETL_MEMORY_EXTRACT_PROVIDER，auto 时有 GEMINI_API_KEY 走 gemini 否则回退 ollama。"""
    raw = provider if provider is not None else os.environ.get("ETL_MEMORY_EXTRACT_PROVIDER", "auto")
    normalized = str(raw or "auto").strip().lower()
    if normalized in ("gemini", "google", "genai"):
        return "gemini"
    if normalized == "ollama":
        return "ollama"
    has_key = bool((os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip())
    return "gemini" if has_key else "ollama"


def embed_text_via_ollama(
    text: str,
    model_name: Optional[str] = None,
    base_url: Optional[str] = None,
    timeout_sec: float = 15.0,
) -> List[float]:
    """调用本机 Ollama /api/embed 接口将文本转为浮点向量（默认 bge-m3, 1024 维）。"""
    clean_text = str(text or "").strip()
    if not clean_text:
        raise ValueError("待向量化文本不能为空")

    url = f"{get_ollama_base_url(base_url)}/api/embed"
    model = get_embed_model_name(model_name)
    body = json.dumps({"model": model, "input": clean_text}, ensure_ascii=False).encode("utf-8")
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


def parse_extracted_facts_json(
    raw_text: str,
    default_scope: str = "global",
) -> List[Dict[str, Any]]:
    """容错解析小模型输出的原子事实 JSON（支持对象/数组/Markdown 代码块，最多返回 3 条）。"""
    text = str(raw_text or "").strip()
    if not text:
        return []

    fence_match = _CODE_FENCE_RE.search(text)
    if fence_match:
        text = fence_match.group(1).strip()

    parsed: Any = None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        # 尝试截取最外层 JSON 对象或数组
        start_obj = text.find("{")
        end_obj = text.rfind("}")
        if 0 <= start_obj < end_obj:
            try:
                parsed = json.loads(text[start_obj : end_obj + 1])
            except json.JSONDecodeError:
                parsed = None

    if isinstance(parsed, dict):
        items = parsed.get("facts", [])
    elif isinstance(parsed, list):
        items = parsed
    else:
        return []

    if not isinstance(items, list):
        return []

    fallback_scope = default_scope if default_scope in _VALID_SCOPES else "global"
    results: List[Dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        content = re.sub(r"\s+", " ", str(item.get("content", ""))).strip()
        if len(content) < 6:
            continue
        scope_raw = str(item.get("scope", fallback_scope)).strip().lower()
        scope = scope_raw if scope_raw in _VALID_SCOPES else fallback_scope
        cat_raw = str(item.get("category", "fact")).strip().lower()
        category = cat_raw if cat_raw in _VALID_CATEGORIES else "fact"
        try:
            importance = max(1, min(5, int(item.get("importance", 3))))
        except (TypeError, ValueError):
            importance = 3
        results.append(
            {
                "content": content[:300],
                "scope": scope,
                "category": category,
                "importance": importance,
            }
        )
        if len(results) >= _MAX_FACTS_PER_TURN:
            break
    return results


def extract_atomic_facts_via_ollama(
    user_text: str,
    assistant_text: str,
    default_scope: str = "global",
    model_name: Optional[str] = None,
    base_url: Optional[str] = None,
    timeout_sec: float = 30.0,
) -> List[Dict[str, Any]]:
    """调用本机 Ollama 轻量模型（默认 qwen2.5:3b）从一轮问答中抽取 0~3 条原子事实。"""
    url = f"{get_ollama_base_url(base_url)}/api/chat"
    model = str(model_name or os.environ.get("ETL_MEMORY_OLLAMA_EXTRACT_MODEL", DEFAULT_OLLAMA_EXTRACT_MODEL)).strip()
    user_payload = (
        f"默认业务域：{default_scope}\n"
        f"【用户提问】\n{str(user_text or '').strip()[:1200]}\n\n"
        f"【助手回答】\n{str(assistant_text or '').strip()[:1800]}"
    )
    body = json.dumps(
        {
            "model": model,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.1},
            "messages": [
                {"role": "system", "content": _EXTRACT_SYSTEM_PROMPT},
                {"role": "user", "content": user_payload},
            ],
        },
        ensure_ascii=False,
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with _direct_http_opener().open(req, timeout=timeout_sec) as resp:
        payload = json.loads(resp.read().decode("utf-8"))

    message = payload.get("message", {})
    content = message.get("content", "") if isinstance(message, dict) else ""
    return parse_extracted_facts_json(str(content), default_scope=default_scope)


def extract_atomic_facts_via_gemini(
    user_text: str,
    assistant_text: str,
    default_scope: str = "global",
    model_name: Optional[str] = None,
    api_key: Optional[str] = None,
    timeout_sec: float = 30.0,
) -> List[Dict[str, Any]]:
    """调用 Google Gemini API（默认 gemini-3.5-flash-lite）从一轮问答中抽取 0~3 条原子事实。"""
    from etl_agent.runtime.acp_backend import configure_proxy_env

    configure_proxy_env()
    key = str(api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
    if not key:
        raise ValueError("未配置 GEMINI_API_KEY")

    model = get_extract_model_name(model_name)
    user_payload = (
        f"默认业务域：{default_scope}\n"
        f"【用户提问】\n{str(user_text or '').strip()[:1200]}\n\n"
        f"【助手回答】\n{str(assistant_text or '').strip()[:1800]}"
    )

    try:
        from google import genai  # type: ignore
        from google.genai import types as genai_types  # type: ignore

        client = genai.Client(api_key=key)
        resp = client.models.generate_content(
            model=model,
            contents=user_payload,
            config=genai_types.GenerateContentConfig(
                system_instruction=_EXTRACT_SYSTEM_PROMPT,
                temperature=0.1,
                response_mime_type="application/json",
            ),
        )
        raw_text = str(getattr(resp, "text", "") or "")
        return parse_extracted_facts_json(raw_text, default_scope=default_scope)
    except ImportError:
        # 纯标准库兜底（Python 3.9 无 google-genai 包时仍可直接调 Gemini REST API）
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
        payload_dict = {
            "systemInstruction": {"parts": [{"text": _EXTRACT_SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": user_payload}]}],
            "generationConfig": {
                "temperature": 0.1,
                "responseMimeType": "application/json",
            },
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload_dict, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        candidates = data.get("candidates", [])
        text_parts: List[str] = []
        if isinstance(candidates, list) and candidates:
            parts = candidates[0].get("content", {}).get("parts", [])
            if isinstance(parts, list):
                for p in parts:
                    if isinstance(p, dict) and p.get("text"):
                        text_parts.append(str(p["text"]))
        return parse_extracted_facts_json("\n".join(text_parts), default_scope=default_scope)


def extract_atomic_facts_auto(
    user_text: str,
    assistant_text: str,
    default_scope: str = "global",
    model_name: Optional[str] = None,
    provider: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """自动路由 L3-1 提炼通道：有 GEMINI_API_KEY 优先走 Gemini（默认 gemini-3.5-flash-lite），否则回退 Ollama。"""
    resolved = resolve_extract_provider(provider)
    if resolved == "gemini":
        return extract_atomic_facts_via_gemini(
            user_text=user_text,
            assistant_text=assistant_text,
            default_scope=default_scope,
            model_name=model_name,
        )
    return extract_atomic_facts_via_ollama(
        user_text=user_text,
        assistant_text=assistant_text,
        default_scope=default_scope,
        model_name=model_name if provider == "ollama" else None,
    )


def tokenize_for_fts(text: str) -> List[str]:
    """零依赖中英文混合分词器（供 SQLite FTS5 倒排索引使用）。

    规则:
        - 保留完整英文/数字/SQL 标识符（转小写，如 dwd_orders / o002 / is_test）；
        - 对连续中文按 2-gram 切分（如“交易额” -> “交易”、“易额”）。
    """
    tokens: List[str] = []
    seen = set()

    for match in _ASCII_TOKEN_RE.findall(str(text or "")):
        tok = match.lower()
        if tok and tok not in seen:
            seen.add(tok)
            tokens.append(tok)

    for run in _CJK_RUN_RE.findall(str(text or "")):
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
