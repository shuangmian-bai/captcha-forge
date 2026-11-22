# core

基础能力包：配置、日志、图像算子、字符切分、模板库、表达式求值、NCC、注册表、共用模型。

本包不依赖 `api/ service/ solvers/`，只被它们引用（单向向下）。

## 模块组成

- `config.py`：唯一配置源。`Settings` 快照 + `load_settings()`，优先级：真实环境变量 > `config/.env` > 代码默认值。敏感项（`CAPTCHA_API_TOKEN`）默认空。
- `log.py`：日志配置与获取。
- `models.py`：跨模块共用的数据模型（契约唯一真源）：`CaptchaType`、`Candidate`、`MergedCandidate`、`ImageInputSpec`。只依赖标准库。
- `imaging.py`：图像算子（二值化、去噪、缩放、灰度等预处理）。
- `charseg.py`：字符切分与单字特征（垂直投影找列空白，宽块按中位宽度等分）。
- `templates.py`：模板库（字符模板的存取与匹配）。
- `chartrain.py`：训练样本结构与字符级训练逻辑。
- `expr.py`：算术表达式求值（算术验证码的答案解析）。
- `ncc.py`：归一化互相关（NCC）滑窗，点选验证码用，FFT 实现。
- `registry.py`：插件注册表，把类型与方案（含变体）收进一张表，`@register_solver` / `@register_type` 注册，`discover()` 发现插件。
- `errors.py`：统一异常与错误码。

## 依赖与被依赖

被 `solvers/ service/ api/` 依赖；不反向依赖任何一层。
