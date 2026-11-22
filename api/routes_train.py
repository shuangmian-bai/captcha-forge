"""数据集与训练入口。"""

from __future__ import annotations

import io

from fastapi import APIRouter, Depends
from fastapi.concurrency import run_in_threadpool
from PIL import Image

from api.deps import AppState, get_state, require_token
from api.schemas import SampleBody, TrainBody
from service.inputs import load_image
from service.training import train_all_variants, train_solver

router = APIRouter(prefix="/api/v1", tags=["train"])


@router.get("/datasets", dependencies=[Depends(require_token)])
def list_datasets(state: AppState = Depends(get_state)) -> dict:
    return {"ok": True, "datasets": state.datasets.list_sets()}


@router.post("/samples", dependencies=[Depends(require_token)])
async def add_sample(body: SampleBody, state: AppState = Depends(get_state)) -> dict:
    array = await run_in_threadpool(load_image, body.image, state.settings)
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    record = await run_in_threadpool(
        state.datasets.append_sample,
        body.dataset,
        body.type,
        body.label,
        buffer.getvalue(),
        body.meta,
    )
    return {"ok": True, "sample": record}


@router.post("/train", dependencies=[Depends(require_token)])
async def train(body: TrainBody, state: AppState = Depends(get_state)) -> dict:
    def job(report, params):
        report(5, "读取数据集")
        if body.variant:
            result = train_solver(
                state.registry,
                state.models,
                state.datasets,
                state.settings,
                body.type,
                body.solver,
                body.variant,
                body.dataset,
                body.activate,
            )
            report(100, "训练完成")
            return {"mode": "single", **result}
        report(10, "逐变体训练")
        results = train_all_variants(
            state.registry,
            state.models,
            state.datasets,
            state.settings,
            body.type,
            body.solver,
            body.dataset,
            body.activate,
        )
        report(100, "训练完成")
        return {"mode": "all-variants", "results": results}

    record = state.tasks.submit("train", job, params=body.model_dump())
    return {"ok": True, "task": record.to_dict()}
