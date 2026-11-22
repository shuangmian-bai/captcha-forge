"""使用反馈：记录"最终选了哪条、哪些方案命中"，作为下一轮训练样本的来源。

为什么单独落一份 jsonl 而不是直接进数据集：
    反馈里往往只有"选了哪个答案"，没有原图；它更适合做方案权重评估
    （谁经常被采纳），真正训练仍走标注数据集（/api/v1/samples）。
"""

from __future__ import annotations

import json
from datetime import datetime

from fastapi import APIRouter, Depends
from fastapi.concurrency import run_in_threadpool

from api.deps import AppState, get_state, require_token
from api.schemas import FeedbackBody

router = APIRouter(prefix="/api/v1", tags=["feedback"])


@router.post("/feedback", dependencies=[Depends(require_token)])
async def feedback(body: FeedbackBody, state: AppState = Depends(get_state)) -> dict:
    record = {
        "at": datetime.now().isoformat(timespec="seconds"),
        **body.model_dump(),
    }

    def append_to_file() -> None:
        state.settings.data_dir.mkdir(parents=True, exist_ok=True)
        with state.settings.feedback_file.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    await run_in_threadpool(append_to_file)
    return {"ok": True, "record": record}
