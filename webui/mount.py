"""把 web/ 构建出的静态页面挂到 FastAPI 上。

[有意偏离] 覆盖 project-conventions 14-还原实现与技术栈统一选型 的"托管交给 fastapi-ui"：
    fastapi-ui 是原作者私有中间件，开源仓库若依赖它，别人 clone 下来第一步就跑不通
    （全局规则 2.1「对外交付物不得依赖个人环境」）。这里用 Starlette 自带的
    StaticFiles + 一个 SPA 回退路由实现同等能力，接口只有 mount_spa 一个。
    若你的团队内部有 fastapi-ui，把 main.py 里这一行换成 mount_webui(app, "view") 即可，
    其余代码不受影响。
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from core.errors import NotFoundError
from core.log import get_logger

logger = get_logger("webui")
_RESERVED_PREFIXES = ("api/", "docs", "redoc", "openapi.json")


def mount_spa(app: FastAPI, view_dir: Path | str) -> bool:
    """挂载静态页面；产物不存在时只记警告（后端 API 仍可用）。"""
    view = Path(view_dir).resolve()
    index = view / "index.html"
    if not index.is_file():
        logger.warning("未找到前端产物 %s（先执行 cd web && npm run build）", index)
        return False

    assets = view / "assets"
    if assets.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets)), name="assets")

    @app.get("/", include_in_schema=False)
    def index_page() -> FileResponse:
        return FileResponse(index)

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa_fallback(full_path: str) -> FileResponse:
        if full_path.startswith(_RESERVED_PREFIXES):
            raise NotFoundError(f"接口不存在：/{full_path}")
        candidate = (view / full_path).resolve()
        if str(candidate).startswith(str(view)) and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(index)

    logger.info("前端已挂载：%s", view)
    return True
