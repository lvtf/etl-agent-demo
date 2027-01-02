"""第三层长期记忆（L3-1）：后台异步小模型自动提炼守护队列（AsyncFactExtractor）。

设计要点（数仓类比：异步流式微批 ETL）:
    1. 非阻塞投递：主对话回答返回前仅调用 enqueue()（微秒级），绝不卡主对话响应速度；
    2. 前置廉价过滤：寒暄（如“你好”“谢谢”“在吗”）或斜杠指令直接跳过，零小模型开销；
    3. 后台单线程消费：串行调用本机 Ollama qwen2.5:3b 抽取 0~3 条原子事实，
       再复用 L2 的 save_memory_fact() 完成 bge-m3 向量化 + 精确/余弦去重 + 三表原子落盘；
    4. 故障完全隔离：Ollama 未启动或解析失败仅打印日志并记入统计，绝不影响在线问答。
"""

from dataclasses import dataclass
import queue
import re
import threading
from typing import Any, Callable, Dict, List, Optional

from etl_agent.memory.base import MemoryStore
from etl_agent.memory.ollama_client import extract_atomic_facts_auto, get_extract_model_name

_TRIVIAL_EXACT = {
    "你好",
    "你好啊",
    "您好",
    "hi",
    "hello",
    "hey",
    "在吗",
    "在么",
    "谢谢",
    "感谢",
    "好的",
    "好",
    "ok",
    "okay",
    "收到",
    "明白了",
    "知道了",
    "健康",
    "看明细",
}
_PUNCT_STRIP_RE = re.compile(r"[\s。！!？?，,、~～]+")


def is_trivial_turn(user_text: str, assistant_text: str) -> bool:
    """快速过滤明显无长期记忆价值的寒暄、短确认或斜杠指令，避免无谓消耗小模型。"""
    u = str(user_text or "").strip()
    a = str(assistant_text or "").strip()
    if not u or not a:
        return True
    if u.startswith("/"):
        return True
    normalized = _PUNCT_STRIP_RE.sub("", u).lower()
    if not normalized or normalized in _TRIVIAL_EXACT:
        return True
    if len(normalized) <= 3 and len(a) < 40:
        return True
    return False


@dataclass(frozen=True)
class _ExtractionJob:
    agent: str
    session_id: str
    user_text: str
    assistant_text: str


class AsyncFactExtractor:
    """单守护线程后台异步事实提炼器（支持注入自定义 extract_fn 供单测确定性验证）。"""

    def __init__(
        self,
        memory_store: MemoryStore,
        extract_fn: Optional[Callable[[str, str, str], List[Dict[str, Any]]]] = None,
        extract_model: Optional[str] = None,
        max_queue_size: int = 64,
    ) -> None:
        self._store = memory_store
        self.extract_model = get_extract_model_name(extract_model)
        self._extract_fn: Callable[[str, str, str], List[Dict[str, Any]]] = extract_fn or (
            lambda u, a, scope: extract_atomic_facts_auto(
                user_text=u,
                assistant_text=a,
                default_scope=scope,
                model_name=self.extract_model,
            )
        )
        self._queue: "queue.Queue[Optional[_ExtractionJob]]" = queue.Queue(maxsize=max_queue_size)
        self._stats_lock = threading.Lock()
        self._stats: Dict[str, int] = {
            "enqueued": 0,
            "skipped": 0,
            "dropped": 0,
            "processed": 0,
            "saved": 0,
            "deduplicated": 0,
            "errors": 0,
        }
        self._closed = False
        self._worker = threading.Thread(
            target=self._worker_loop,
            name="etl-memory-extractor",
            daemon=True,
        )
        self._worker.start()

    def _inc(self, key: str, delta: int = 1) -> None:
        with self._stats_lock:
            self._stats[key] = self._stats.get(key, 0) + delta

    def get_stats(self) -> Dict[str, int]:
        with self._stats_lock:
            return dict(self._stats)

    def enqueue(
        self,
        agent: str,
        session_id: str,
        user_text: str,
        assistant_text: str,
    ) -> bool:
        """非阻塞投递一轮对话进入后台提炼队列；寒暄或队列满时立即返回 False。"""
        if self._closed:
            return False
        if is_trivial_turn(user_text, assistant_text):
            self._inc("skipped")
            return False

        job = _ExtractionJob(
            agent=str(agent or "global").strip().lower(),
            session_id=str(session_id or "").strip(),
            user_text=str(user_text or "").strip(),
            assistant_text=str(assistant_text or "").strip(),
        )
        try:
            self._queue.put_nowait(job)
            self._inc("enqueued")
            return True
        except queue.Full:
            self._inc("dropped")
            return False

    def _worker_loop(self) -> None:
        while True:
            job = self._queue.get()
            try:
                if job is None:
                    return
                self._process_job(job)
            finally:
                self._queue.task_done()

    def _process_job(self, job: _ExtractionJob) -> None:
        default_scope = job.agent if job.agent in ("de", "da") else "global"
        try:
            facts = self._extract_fn(job.user_text, job.assistant_text, default_scope)
        except Exception as exc:
            self._inc("errors")
            print(f"  [L3 Memory Extractor] 后台提炼不可用（已忽略，不影响主对话）: {exc}", flush=True)
            return

        self._inc("processed")
        if not facts:
            return

        for item in facts:
            try:
                res = self._store.save_memory_fact(
                    content=str(item.get("content", "")),
                    scope=str(item.get("scope", default_scope)),
                    category=str(item.get("category", "fact")),
                    importance=int(item.get("importance", 3)),
                    source_session=job.session_id,
                    source_agent=job.agent,
                )
                if res.get("ok"):
                    if res.get("deduplicated"):
                        self._inc("deduplicated")
                    else:
                        self._inc("saved")
                        print(
                            f"  [L3 Memory Extractor] 自动沉淀事实 #{res.get('fact_id')} "
                            f"({res.get('scope')}/{res.get('category')}): {res.get('content')}",
                            flush=True,
                        )
            except Exception as exc:
                self._inc("errors")
                print(f"  [L3 Memory Extractor] 写入记忆库异常（已忽略）: {exc}", flush=True)

    def wait_idle(self, timeout_sec: float = 5.0) -> bool:
        """等待队列中已有任务处理完成（主要用于单元测试确定性断言）。"""
        done_event = threading.Event()

        def _joiner() -> None:
            self._queue.join()
            done_event.set()

        t = threading.Thread(target=_joiner, daemon=True)
        t.start()
        return done_event.wait(timeout=timeout_sec)

    def close(self, timeout_sec: float = 2.0) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._queue.put(None, timeout=0.5)
        except queue.Full:
            pass
        self._worker.join(timeout=timeout_sec)
