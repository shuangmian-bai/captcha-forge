"""后台任务查询。"""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from api.deps import AppState, get_state, require_token
from core.errors import NotFoundError

router = APIRouter(prefix="/api/v1", tags=["tasks"])


@router.get("/tasks", dependencies=[Depends(require_token)])
def list_tasks(state: AppState = Depends(get_state), limit: int = Query(20, ge=1, le=100)) -> dict:
    return {"ok": True, "tasks": [record.to_dict() for record in state.tasks.list(limit)]}


@router.get("/tasks/{task_id}", dependencies=[Depends(require_token)])
def get_task(task_id: str, state: AppState = Depends(get_state)) -> dict:
    record = state.tasks.get(task_id)
    if record is None:
        raise NotFoundError(f"任务不存在：{task_id}")
    return {"ok": True, "task": record.to_dict()}
