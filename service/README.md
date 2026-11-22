# service

业务编排层：输入解码、调度、合并排序、模型库、数据集、训练、后台任务、目录聚合。

## 模块组成

- `inputs.py`：**输入解码唯一入口**。URL / base64 / path / 上传字节四条通道共用 `load_image_bytes` 的体积/尺寸/格式校验，归一成 HxWx3 uint8。URL 拉取默认关闭，默认拒绝内网（SSRF 防护）。
- `dispatcher.py`：调度。把请求派给全部适用方案，并发跑，收候选，总预算超时算该方案失败（降级不崩溃）。
- `scoring.py`：**排序规则唯一真源**。同答案合并 + noisy-OR 累计可信度 + 排序键，只截断 top_k，members 保留全部命中方案。
- `store.py`：模型库，每个 `(类型, 方案, 变体)` 一份子模，可并存多版本，`active.json` 标记激活版本。
- `datasets.py`：数据集（jsonl 追加写）。
- `training.py`：训练编排，调方案的 `train()`，落盘激活。
- `tasks.py`：后台任务队列，单线程串行（批量识别、训练）。
- `catalog.py`：目录聚合，类型 → 方案（含变体）→ 子模状态。

## 依赖与被依赖

依赖 `core/ solvers/`；被 `api/` 依赖。
