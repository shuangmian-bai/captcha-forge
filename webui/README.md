# webui

把 `web/` 构建出的静态页面挂到 FastAPI。

## 模块组成

- `mount.py`：`mount_spa(app, view_dir)`。挂 `/assets` 静态资源，`/` 返回 SPA 入口，保留 API/docs/redoc/openapi.json 前缀不冲突。产物不存在时只记警告，后端 API 仍可用。

## 有意偏离

覆盖 project-conventions 14 的"托管交给 fastapi-ui"：fastapi-ui 是原作者私有中间件，开源仓库依赖它会导致 clone 后第一步跑不通。改用 Starlette 自带 `StaticFiles` + SPA 回退，接口只有 `mount_spa` 一个。
