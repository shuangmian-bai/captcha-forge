# api

HTTP 边界：参数校验、鉴权、异常转换。不写业务逻辑，业务在 `service/`。

## 路由

- `routes_health.py`：`GET /api/v1/health` 健康检查。
- `routes_catalog.py`：`GET /api/v1/catalog`、`GET /api/v1/models`、`POST /api/v1/catalog/reload`。
- `routes_solve.py`：`POST /api/v1/solve`（JSON，URL/base64/path）、`POST /api/v1/solve/batch`、`POST /api/v1/solve/decode`、`POST /api/v1/solve/upload`（multipart 文件直传）。
- `routes_train.py`：`GET /api/v1/datasets`、`POST /api/v1/samples`、`POST /api/v1/train`。
- `routes_tasks.py`：`GET /api/v1/tasks`、`GET /api/v1/tasks/{id}`。
- `routes_feedback.py`：`POST /api/v1/feedback`。

## 约定

- `schemas.py` 只做形状校验，语义校验在 `service/`。
- `deps.py` 的 `require_token`：配置 `CAPTCHA_API_TOKEN` 后校验 `X-API-Token` 或 `Bearer`，没配置放行本地开发。
- 异常统一转 `{ok, code, detail}`，校验失败返回 400 `invalid_request`。
