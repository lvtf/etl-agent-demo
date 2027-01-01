"""本机 Ollama 轻量直连客户端与零依赖中英文 FTS5 分词器。

设计原则:
    - 纯标准库实现（无第三方 HTTP 依赖，兼容 Python 3.9+）；
    - 显式通过 ProxyHandler({}) 绕过系统代理，确保直连 http://127.0.0.1:11434；
    - 任何网络/模型不可用异常由上层优雅捕获并降级至 FTS5，绝不阻塞主对话。
"""

import json
import os
import re
import urllib.request
from typing import List, Optional

DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_EMBED_MODEL = "bge-m3"

_ASCII_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")


def _direct_http_opener() -> urllib.request.OpenerDirector:
    """构造绕过系统代理的直连 Opener，避免本机 Ollama 请求被代理劫持。"""
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def get_ollama_base_url(base_url: Optional[str] = None) -> str:
    raw = base_url or os.environ.get("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL)
    return str(raw or DEFAULT_OLLAMA_BASE_URL).strip().rstrip("/")


def get_embed_model_name(model_name: Optional[str] = None) -> str:
    raw = model_name or os.environ.get("ETL_MEMORY_EMBED_MODEL", DEFAULT_EMBED_MODEL)
    return str(raw or DEFAULT_EMBED_MODEL).strip()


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
