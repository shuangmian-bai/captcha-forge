"""健康检查：活的、以及当前挂了哪些类型与方案。"""

from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, Depends

from api.deps import AppState, get_state

router = APIRouter(prefix="/api/v1", tags=["health"])


@router.get("/health")
def health(state: AppState = Depends(get_state)) -> dict:
    uptime = (datetime.now() - state.started_at).total_seconds()
    return {
        "ok": True,
        "version": state.version,
        "uptime_s": round(uptime, 1),
        "types": sorted(state.registry.types()),
        "solvers": len(state.registry.specs()),
        "models": len(state.models.list_models()),
        "auth_required": bool(state.settings.api_token),
        "data_dir": str(state.settings.data_dir),
        "plugins": [str(path) for path in state.settings.plugin_dirs],
    }
