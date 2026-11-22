# config

配置目录。`.env.example` 是配置模板，复制为 `.env` 后按需修改。`.env` 不入库。

唯一配置源是 `core/config.py` 的 `load_settings()`，优先级：真实环境变量 > `config/.env` > 代码默认值。敏感项 `CAPTCHA_API_TOKEN` 只来自环境变量或 `.env`，默认空。
