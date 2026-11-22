"""调度：把一次请求派给所有适用的方案，收候选，交给排序层。

取舍
    - 全部处理、全部返回：用户要的是"让我挑"，所以默认不预先裁剪方案，
      只按 variants/solvers 参数可选择性收窄；
    - 并发但有总预算：单方案超时算失败（记诊断），不会拖住整次请求；
    - 方案自身异常只影响该方案（降级而非崩溃，全局规则第 22 条）。
"""

from __future__ import annotations

import concurrent.futures
import time
from typing import Dict, List

from core.errors import InvalidRequestError
from core.log import get_logger
from core.models import Candidate
from core.registry import Registry
from service.scoring import merge_candidates
from solvers.base import SolveRequest, SolverContext

logger = get_logger("service.dispatcher")


class Dispatcher:
    def __init__(self, registry: Registry, models, settings) -> None:
        self.registry = registry
        self.models = models
        self.settings = settings
        self.context = SolverContext(settings=settings, models=models)
        self._pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, settings.worker_count), thread_name_prefix="solver"
        )

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)

    def solve(self, request: SolveRequest) -> Dict:
        started = time.perf_counter()
        options = request.options
        specs = self.registry.specs(request.type_id, options.solvers, options.variants)
        if not specs:
            raise InvalidRequestError(
                f"类型 {request.type_id} 下没有匹配的方案（检查 solvers/variants 过滤条件）",
                code="no_solver",
            )

        skipped: List[Dict] = []
        failed: List[Dict] = []
        futures: Dict[concurrent.futures.Future, object] = {}

        for spec in specs:
            try:
                solver = spec.cls(self.context, spec.variant, spec.prior)
            except Exception as exc:  # 构造失败也算该方案不可用
                failed.append({"solver": spec.full_id, "error": f"{type(exc).__name__}: {exc}"})
                continue
            missing = solver.missing_inputs(request.images)
            if missing:
                skipped.append({"solver": spec.full_id, "reason": "缺少输入：" + ", ".join(missing)})
                continue
            ok, reason = solver.available()
            if not ok:
                skipped.append({"solver": spec.full_id, "reason": reason or "不可用"})
                continue
            futures[self._pool.submit(self._run_solver, solver, request)] = spec

        candidates: List[Candidate] = []
        budget = max(0.05, float(options.timeout_ms) / 1000.0)
        done, pending = concurrent.futures.wait(futures, timeout=budget)
        for future in done:
            spec = futures[future]
            try:
                candidates.extend(future.result())
            except Exception as exc:
                logger.warning("方案 %s 执行失败：%s", spec.full_id, exc)
                failed.append({"solver": spec.full_id, "error": f"{type(exc).__name__}: {exc}"})
        for future in pending:
            spec = futures[future]
            future.cancel()
            failed.append({"solver": spec.full_id, "error": "超时", "timeout": True})

        merged = merge_candidates(candidates, options.top_k, options.min_score)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        captcha_type = self.registry.types().get(request.type_id)
        return {
            "type": request.type_id,
            "type_name": captcha_type.name if captcha_type else request.type_id,
            "results": [item.to_dict() for item in merged],
            "diagnostics": {
                "elapsed_ms": round(elapsed_ms, 2),
                "solvers_total": len(specs),
                "solvers_ran": len(futures),
                "candidates": len(candidates),
                "skipped": skipped,
                "failed": failed,
                "images": {
                    name: [int(array.shape[1]), int(array.shape[0])]
                    for name, array in request.images.items()
                },
                "hints": options.hints,
            },
        }

    @staticmethod
    def _run_solver(solver, request: SolveRequest) -> List[Candidate]:
        try:
            return solver.solve(request)
        finally:
            pass
