# solvers

处理方案层：每个 `Solver` 子类 = 一种算法家族，声明支持的预处理变体、需要的输入、是否可训练。

## 模块组成

- `base.py`：`Solver` 契约、`SolveOptions`、`SolveRequest`、`SolverContext`、`TrainResult`。所有方案必须实现 `solve()`，可训练方案实现 `train()`。
- `arithmetic/template.py`：算术验证码，模板匹配 + 表达式求值。
- `text/ocr_lite.py`：文字验证码，轻量 OCR（模板匹配字符）。
- `click/ncc.py`：点选验证码，多尺度 NCC 找目标图标坐标。
- `slider/profile.py`：滑块验证码，轮廓剖面找缺口位置。

## 约定

- `solve()` 只返回候选，**不做排序**（排序在 `service/scoring.py` 统一做）。
- 缺输入、缺子模、跑不动时返回空列表或抛明确异常，不静默返回假答案。
- 训练与推理必须同变体，`(类型, 方案, 变体)` 决定子模文件。

## 扩展

新增方案：在此目录下写 `Solver` 子类 + `@register_solver`。外部插件放 `plugins/`，见 `docs/扩展指南.md`。
