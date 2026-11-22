"""识别入口：单条同步、批量转后台任务、文件上传。"""

from __future__ import annotations

from typing import Dict, List, Optional

from fastapi import APIRouter, Depends, Request
from fastapi.concurrency import run_in_threadpool

from api.deps import AppState, get_state, require_token
from api.schemas import BatchSolveBody, SolveBody
from core.errors import InvalidRequestError
from core.registry import Registry
from service.inputs import load_images, load_images_bytes
from solvers.base import SolveOptions, SolveRequest

router = APIRouter(prefix="/api/v1", tags=["solve"])


def build_request(body: SolveBody, settings) -> SolveRequest:
    images = load_images(body.images, settings)
    options = SolveOptions(
        top_k=body.top_k,
        min_score=body.min_score,
        timeout_ms=body.timeout_ms or settings.solve_timeout_ms,
        expect=body.expect,
        hints=body.hints,
        solvers=body.solvers,
        variants=body.variants,
    )
    return SolveRequest(type_id=body.type, images=images, options=options, raw=body.model_dump(exclude={"images"}))


@router.post("/solve", dependencies=[Depends(require_token)])
async def solve(body: SolveBody, state: AppState = Depends(get_state)) -> Dict:
    request = await run_in_threadpool(build_request, body, state.settings)
    result = await run_in_threadpool(state.dispatcher.solve, request)
    return {"ok": True, **result}


@router.post("/solve/batch", dependencies=[Depends(require_token)])
async def solve_batch(body: BatchSolveBody, state: AppState = Depends(get_state)) -> Dict:
    requests: List[SolveRequest] = [
        await run_in_threadpool(build_request, item, state.settings) for item in body.items
    ]
    stop_on_error = bool(body.stop_on_error)

    def job(report, _params):
        results = []
        for index, request in enumerate(requests):
            report(int(index * 100 / max(1, len(requests))), f"处理第 {index + 1}/{len(requests)} 条")
            try:
                results.append({"index": index, "ok": True, **state.dispatcher.solve(request)})
            except Exception as exc:
                results.append({"index": index, "ok": False, "error": f"{type(exc).__name__}: {exc}"})
                if stop_on_error:
                    break
        report(100, "完成")
        return {"count": len(results), "results": results}

    record = state.tasks.submit(
        "solve_batch",
        job,
        params={"items": len(requests), "stop_on_error": stop_on_error},
    )
    return {"ok": True, "task": record.to_dict()}


@router.post("/solve/decode", dependencies=[Depends(require_token)])
def decode(body: SolveBody, state: AppState = Depends(get_state)) -> Dict:
    """只解码不识别：确认图片能读、尺寸与通道正常，部署自检用。"""
    images = load_images(body.images, state.settings)
    if not images:
        raise InvalidRequestError("没有可用图像")
    return {
        "ok": True,
        "images": {
            name: {"width": int(array.shape[1]), "height": int(array.shape[0]), "channels": int(array.shape[2]) if array.ndim == 3 else 1}
            for name, array in images.items()
        },
    }


@router.post("/solve/upload", dependencies=[Depends(require_token)])
async def solve_upload(request: Request, state: AppState = Depends(get_state)) -> Dict:
    """验证码文件解析：multipart 直接上传图片文件，字段名对应类型的 inputs。

    与 JSON 版 /solve 的区别只在输入通道——解码、校验、调度、排序完全共用，
    两条路径的语义必须一致（同一张图同一份结果）。

    为什么手动解析 form 而不是用 Dict[str, UploadFile] 注解：当前 FastAPI
    版本的注解识别不把 Dict[str, UploadFile] 判为文件字段（会退化成 body），
    直接读 Request.form() 最稳，且字段名与类型 inputs 的对应关系一目了然。
    """
    form = await request.form()
    type_id = str(form.get("type", "")).strip()
    if not type_id:
        raise InvalidRequestError("缺少表单字段 type", code="bad_images")

    registry: Registry = state.registry
    captcha_type = registry.types().get(type_id)
    if captcha_type is None:
        raise InvalidRequestError(f"未知验证码类型：{type_id}", code="no_solver")

    # 收集文件字段：form 里值是 UploadFile 的才是文件（先全收，再做声明校验）
    all_files: Dict[str, bytes] = {}
    for key, value in form.multi_items():
        if hasattr(value, "read"):
            data = await value.read()
            if not data:
                raise InvalidRequestError(f"输入 {key} 的文件为空", code="bad_images")
            all_files[key] = data

    declared = {spec.name for spec in captcha_type.inputs}
    required = {spec.name for spec in captcha_type.inputs if spec.required}

    extra = sorted(set(all_files) - declared)
    if extra:
        raise InvalidRequestError("存在类型未声明的输入字段：" + ", ".join(extra), code="bad_images")

    payloads = all_files

    missing = sorted(required - set(payloads))
    if missing:
        raise InvalidRequestError("缺少必填输入文件：" + ", ".join(missing), code="bad_images")

    def _int_field(name: str, default: int, low: int, high: int) -> int:
        raw = str(form.get(name, "") or "").strip()
        try:
            return max(low, min(high, int(raw)))
        except ValueError:
            return default

    def _list_field(name: str) -> Optional[List[str]]:
        raw = str(form.get(name, "") or "").strip()
        return [item.strip() for item in raw.split(",") if item.strip()] if raw else None

    top_k = _int_field("top_k", 3, 1, 10)
    min_score_raw = str(form.get("min_score", "") or "").strip()
    try:
        min_score = max(0.0, min(1.0, float(min_score_raw)))
    except ValueError:
        min_score = 0.0
    expect = _int_field("expect", 1, 1, 6)

    images = await run_in_threadpool(load_images_bytes, payloads, state.settings)
    options = SolveOptions(
        top_k=top_k,
        min_score=min_score,
        timeout_ms=state.settings.solve_timeout_ms,
        expect=expect,
        solvers=_list_field("solvers"),
        variants=_list_field("variants"),
    )
    req = SolveRequest(type_id=type_id, images=images, options=options, raw={"type": type_id})
    result = await run_in_threadpool(state.dispatcher.solve, req)
    return {"ok": True, **result}
