"""CaptchaForge 唯一入口：建应用、装配模块、启动 uvicorn。

启动方式
    python main.py --host 127.0.0.1 --port 8000
    uvicorn main:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import argparse
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Optional

import uvicorn
from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api import routes_catalog, routes_feedback, routes_health, routes_solve, routes_tasks, routes_train
from api.deps import AppState
from core.config import Settings, load_settings
from core.errors import CaptchaError
from core.log import configure_logging, get_logger
from core.registry import discover
from service.datasets import DatasetStore
from service.dispatcher import Dispatcher
from service.store import ModelStore
from service.tasks import TaskManager
from webui.mount import mount_spa

VERSION = "0.1.0"
logger = get_logger("main")


def create_app(settings: Optional[Settings] = None) -> FastAPI:
    settings = settings or load_settings()
    configure_logging(settings.log_level)
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    settings.models_dir.mkdir(parents=True, exist_ok=True)
    settings.sets_dir.mkdir(parents=True, exist_ok=True)

    registry = discover(settings.plugin_dirs)
    models = ModelStore(settings.models_dir)
    datasets = DatasetStore(settings.sets_dir)
    dispatcher = Dispatcher(registry, models, settings)
    tasks = TaskManager(settings.task_history)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        logger.info(
            "CaptchaForge %s 启动：类型 %d 个、方案组合 %d 个；鉴权=%s；数据目录=%s",
            VERSION,
            len(registry.types()),
            len(registry.specs()),
            "开启" if settings.api_token else "关闭（本地开发）",
            settings.data_dir,
        )
        try:
            yield
        finally:
            dispatcher.close()
            tasks.close()
            logger.info("CaptchaForge 已停止")

    app = FastAPI(
        title="CaptchaForge",
        version=VERSION,
        description="可扩展的验证码识别平台：类型可扩、处理方式可扩、每个预处理变体独立子模，结果排序返回。",
        lifespan=lifespan,
    )
    app.state.ctx = AppState(
        settings=settings,
        registry=registry,
        models=models,
        datasets=datasets,
        dispatcher=dispatcher,
        tasks=tasks,
        started_at=datetime.now(),
        version=VERSION,
    )

    @app.exception_handler(CaptchaError)
    async def _captcha_error(_: Request, exc: CaptchaError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"ok": False, "code": exc.code, "detail": exc.detail},
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=400,
            content={
                "ok": False,
                "code": "invalid_request",
                "detail": "参数校验失败",
                "errors": jsonable_encoder(exc.errors()),
            },
        )

    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins,
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    for module in (routes_health, routes_catalog, routes_solve, routes_tasks, routes_train, routes_feedback):
        app.include_router(module.router)

    mount_spa(app, settings.view_dir)
    return app


app = create_app()


def main() -> None:
    parser = argparse.ArgumentParser(description="CaptchaForge 服务端")
    parser.add_argument("--host", default=None, help="监听地址，默认取配置")
    parser.add_argument("--port", type=int, default=None, help="监听端口，默认取配置")
    parser.add_argument("--reload", action="store_true", help="开发期热重载")
    args = parser.parse_args()
    settings = load_settings()
    host = args.host or settings.host
    port = args.port or settings.port
    logger.info("监听 %s:%s（配置来源：%s）", host, port, settings.env_source)
    uvicorn.run(
        "main:app" if args.reload else app,
        host=host,
        port=port,
        log_level=settings.log_level.lower(),
        reload=args.reload,
    )


if __name__ == "__main__":
    main()
