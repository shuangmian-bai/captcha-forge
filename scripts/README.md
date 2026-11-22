# scripts

运维与验证脚本。

## 模块组成

- `make_synthetic_dataset.py`：生成合成验证码数据集。**仅用于链路验证**，不能代表真实站点效果。
- `train.py`：训练指定类型/方案/数据集/变体，产出子模并激活。
- `smoke.py`：冒烟。真起 uvicorn 进程，真实 HTTP 验核心链路（服务启动、目录、识别、文件直传、页面、数据集），跑完停进程。数据写 `.cache/smoke-data`，不污染 `data/`。
