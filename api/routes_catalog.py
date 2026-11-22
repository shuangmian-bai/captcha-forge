"""目录与模型：看清楚"有哪些类型、每个类型下有哪些方式、它们的子模状态"。"""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from fastapi.concurrency import run_in_threadpool

from api.deps import AppState, get_state, require_token
from service.catalog import build_catalog
from service.dispatcher import Dispatcher

router = APIRouter(prefix="/api/v1", tags=["catalog"])


@router.get("/catalog", dependencies=[Depends(require_token)])
async def catalog(state: AppState = Depends(get_state)) -> dict:
    payload = await run_in_threadpool(build_catalog, state.registry, state.models, state.settings)
    return {"ok": True, **payload}


@router.get("/models", dependencies=[Depends(require_token)])
def models(state: AppState = Depends(get_state)) -> dict:
    return {"ok": True, "models": state.models.list_models()}


@router.post("/catalog/reload", dependencies=[Depends(require_token)])
async def reload_catalog(state: AppState = Depends(get_state)) -> dict:
    """重新发现插件并重建调度器：改完插件文件后调一次即可生效。"""
    from core.registry import discover

    registry = await run_in_threadpool(discover, state.settings.plugin_dirs)
    old = state.dispatcher
    state.registry = registry
    state.models.invalidate()
    state.dispatcher = Dispatcher(registry, state.models, state.settings)
    if isinstance(old, Dispatcher):
        old.close()
    return {
        "ok": True,
        "types": sorted(registry.types()),
        "solvers": len(registry.specs()),
        "sources": registry.sources(),
    }


@router.get("/route-table", dependencies=[Depends(require_token)])
def route_table(request: Request) -> dict:
    """把 HTTP 路由本身列出来，方便部署后自检（不依赖 /docs）。"""
    routes = sorted({f"{','.join(sorted(route.methods or []))} {route.path}" for route in request.app.routes})
    return {"ok": True, "routes": routes}
