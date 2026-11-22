# plugins

外部插件目录。`CAPTCHA_PLUGIN_DIRS` 指向这里（默认 `plugins`），每个子目录放 `plugin.py`，模块级导出 `SOLVERS` / `TYPES`，启动时自动发现。

## example

`example/plugin.py` 是插件样板：演示如何用 `register_solver` / `register_type` 注册一个外部方案与类型，供参照。

改完插件文件，调 `POST /api/v1/catalog/reload` 重新发现并重建调度器。
