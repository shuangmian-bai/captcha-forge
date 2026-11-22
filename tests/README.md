# tests

pytest 测试。

## 模块组成

- `conftest.py`：夹具。全部用临时数据目录，跑完即丢，不污染仓库 `data/`。
- `helpers.py`：测试图像构造（噪声画布、棋盘、点选对、滑块对）。
- `test_charseg.py` / `test_expr.py` / `test_imaging.py` / `test_ncc.py` / `test_scoring.py`：core 单元测试。
- `test_solvers.py`：方案级测试（点选、滑块、插件、训练→识别闭环）。
- `test_inputs.py`：输入解码测试（base64 / URL / 上传字节 / SSRF / 路径安全）。
- `test_api.py`：接口级测试（目录、识别、鉴权、批量、上传、路径安全）。

## 运行

```bash
.venv/bin/python -m pytest
```
