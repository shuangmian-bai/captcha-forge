"""后台任务：批量识别与训练这类秒级以上的活，提交即返回 task_id。

形态
    单工作线程串行（与类型分册一致）：训练/批量都吃 CPU 与磁盘，
    并发跑只会互相拖慢，还会把内存峰值叠起来；
    状态放内存并保留最近 N 条，进程重启即清空（结果本身已落盘）。
"""

from __future__ import annotations

import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Dict, List, Optional


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


@dataclass
class TaskRecord:
    id: str
    kind: str
    status: str = "queued"
    progress: int = 0
    message: str = ""
    params: Dict = field(default_factory=dict)
    result: Optional[Dict] = None
    error: Optional[str] = None
    created_at: str = field(default_factory=_now)
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    elapsed_ms: Optional[float] = None

    def to_dict(self) -> Dict:
        return {
            "id": self.id,
            "kind": self.kind,
            "status": self.status,
            "progress": self.progress,
            "message": self.message,
            "params": self.params,
            "result": self.result,
            "error": self.error,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "elapsed_ms": self.elapsed_ms,
        }


class TaskManager:
    def __init__(self, history: int = 100) -> None:
        self.history = max(10, int(history))
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="task")
        self._tasks: "OrderedDict[str, TaskRecord]" = OrderedDict()
        self._lock = threading.Lock()

    def submit(self, kind: str, func: Callable, params: Optional[Dict] = None) -> TaskRecord:
        record = TaskRecord(id=uuid.uuid4().hex[:12], kind=kind, params=params or {})
        with self._lock:
            self._tasks[record.id] = record
            while len(self._tasks) > self.history:
                self._tasks.popitem(last=False)
        self._pool.submit(self._run, record, func)
        return record

    def _run(self, record: TaskRecord, func: Callable) -> None:
        started = time.perf_counter()
        record.status = "running"
        record.started_at = _now()

        def report(progress: int, message: str = "") -> None:
            record.progress = max(0, min(100, int(progress)))
            if message:
                record.message = message

        try:
            record.result = func(report, record.params)
            record.status = "succeeded"
            record.progress = 100
        except Exception as exc:  # 任务失败要能拿到原因，而不是静默消失
            record.status = "failed"
            record.error = f"{type(exc).__name__}: {exc}"
        finally:
            record.elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
            record.finished_at = _now()

    def get(self, task_id: str) -> Optional[TaskRecord]:
        with self._lock:
            return self._tasks.get(task_id)

    def list(self, limit: int = 20) -> List[TaskRecord]:
        with self._lock:
            items = list(self._tasks.values())[-max(1, limit) :]
        return list(reversed(items))

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
