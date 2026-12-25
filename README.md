# CaptchaForge

可扩展的验证码识别平台：**类型可扩、处理方式可扩、每个预处理变体独立子模，结果排序返回，让用户自己挑**。

输入支持三种通道，识别链路完全一致：

- **URL**：填 http/https 地址，平台拉图后识别（默认关闭，`CAPTCHA_ALLOW_URL_FETCH=1` 开启，内置 SSRF 防护）。
- **Base64**：粘贴裸串或 `data:image/...;base64,...`，直接解码识别。
- **验证码文件**：multipart 直接上传图片文件（`POST /api/v1/solve/upload`），或引用服务器本地路径（`path`，限 `CAPTCHA_PATH_ROOTS`）。

## 核心概念

平台把"怎么解验证码"拆成三个正交维度，任何一维都可扩展：

| 维度 | 含义 | 例子 |
| --- | --- | --- |
| **类型（type）** | 验证码的输入/输出形态 | `arithmetic`（算术）、`text`（文字）、`click`（点选）、`slider`（滑块） |
| **处理方案（solver）** | 一种算法家族 | 模板匹配、NCC、轻量 OCR、轮廓剖面 |
| **预处理变体（variant）** | 同一种方案的不同预处理画像 | `otsu`、`gauss3`、`gray`、`scale2` |

每个 `(类型, 方案, 变体)` 组合对应**一个独立子模**。之所以要"变体独立子模"：同一个算术验证码，噪点、字体、二值化方式不同，最优处理路径就不同——把变体绑进子模，才能让每种画像都训出自己最准的模型，而不是一个模型硬扛所有画风。

一次识别会跑遍该类型下**全部适用方案**，把候选按可信度合并排序后返回 top_k，使用者从多条结果里选自己要的那条。

## 架构

```
core/         基础能力：配置、日志、图像算子、字符切分、模板库、表达式求值、NCC、注册表
solvers/      处理方案：base 契约 + arithmetic/text/click/slider，plugins/ 放外部插件
service/      业务编排：输入解码、调度、合并排序、模型库、数据集、训练、后台任务、目录
api/         HTTP 边界：参数校验、鉴权、异常转换
webui/       把 web/ 构建产物挂到 FastAPI
web/         React + Vite + TS + Sass 控制台（构建到 view/）
scripts/     合成数据集、训练、冒烟
tests/       pytest
```

数据流：`请求 → api（校验/鉴权）→ service.inputs（解码成 RGB/RGBA 数组）→ service.dispatcher（并发跑全部方案）→ service.scoring（合并排序）→ 返回`。

分层依赖单向向下：`api → service → solvers → core`，core 不反向依赖任何一层。

### 滑块类型支持三种输入形态

| 输入 | 方案 | 说明 |
| --- | --- | --- |
| `image` + `background` | `profile@gray/gauss3` | 阶梯滑块：带缺口图与完整背景图做列差分 |
| `image` | `edge@gray/gauss3` | 只有一张图时退化为竖直边缘搜索（先验低） |
| `image` + `piece` | `block@white/dark` | 拼图式滑块（AJ-Captcha blockPuzzle 形态）：`image` 是带缺口底图（缺口内暗、边缘一圈高亮线），`piece` 是 RGBA 拼图块（alpha 轮廓即块形状，竖条与底图等高）。`white` 变体用块内边界对齐纯白高亮线，`dark` 变体用"外亮内暗"对比度兜底。返回 `{"x": <竖条左边缘像素列>}` |


### 点选文字（clickWord）

AJ-Captcha 风控点选：底图上有若干彩色散字，`hints.wordList` 给出要依次点击的文字。

- 类型：`clickword`，输入 `image`；输出 `{"points": [[x, y], ...]}`（与 wordList 同序，像素坐标）。
- 方案：`glyph@auto` —— 先取实色连通域候选（字符常为纯色平涂；按精确颜色出现次数筛色块 +
  `core.imaging.connected_boxes`），候选不足时用高饱和掩膜（`core.imaging.saturation_mask`）兜底并合并；
  再用系统中文字体（Noto CJK / 文泉驿 / AR PL / Droid 等候选）渲染 wordList 字形，多字号/多角度
  在候选框掩膜内做 NCC → 互异分配候选框 → 按顺序返回框中心。
- 调用示例：`{"type":"clickword","images":{"image":"<base64>"},"hints":{"wordList":["渐","令","反"]},"solvers":["glyph"]}`。
- 字体：默认用候选路径里的中文字体；可用 `hints.fonts`（`[[path, index], ...]`）补充，
  找不到任何中文字体时该方案返回空候选并记录日志。
- 实测：真实站点 clickWord 3 字一次通过（2026-12-26，3/3 命中）。

带透明通道的 PNG 在输入解码时保留为 RGBA（无 alpha 的图仍是 RGB）；拼图块没有
alpha 时 `block` 方案返回空候选并在诊断里记录原因，不会硬凑一个假坐标。

## 环境与运行

依赖：Python 3.11、Node 18+。

```bash
# 后端
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp config/.env.example config/.env   # 按需改

# 前端（构建产物写 view/，后端自动挂载）
cd web && npm install && npm run build && cd ..

# 启动
.venv/bin/python main.py --host 127.0.0.1 --port 8000
# 或 uvicorn main:app --host 127.0.0.1 --port 8000
```

打开 `http://127.0.0.1:8000/` 是控制台；`/api/v1/health` 是健康检查；`/docs` 是 OpenAPI。

## 快速上手

开启 URL 拉取（在 `config/.env` 里）：

```
CAPTCHA_ALLOW_URL_FETCH=1
CAPTCHA_URL_ALLOW_PRIVATE=0   # 默认只放行公网主机，本地连内网时置 1
```

**URL + Base64 通道**（JSON）：

```bash
curl -X POST http://127.0.0.1:8000/api/v1/solve \
  -H 'Content-Type: application/json' \
  -d '{
    "type": "click",
    "images": {
      "image": "data:image/png;base64,iVBORw0KGgo...",
      "target": {"url": "https://example.com/target.png"}
    },
    "top_k": 3
  }'
```

**验证码文件通道**（multipart 直传）：

```bash
curl -X POST http://127.0.0.1:8000/api/v1/solve/upload \
  -F type=click -F top_k=3 \
  -F image=@image.png -F target=@target.png
```

字段名必须与类型声明的 `inputs` 一致（见 `/api/v1/catalog`）。返回结构里 `results` 按可信度降序，每条含 `payload`（答案）、`score`、`votes`、`methods`（哪些方案命中）。

**训练**：先用合成样本或真实标注跑通链路。

```bash
.venv/bin/python scripts/make_synthetic_dataset.py --out data/sets/synth-arith --type arithmetic
.venv/bin/python scripts/train.py --type arithmetic --solver template --set synth-arith
```

## 输入通道与安全边界

`service/inputs.py` 是唯一的图像解码入口，四条通道（URL / base64 / path / 上传字节）共用同一套体积、尺寸、格式校验：

- **路径**：必须落在 `CAPTCHA_PATH_ROOTS`（默认仅 `data/`）内，`realpath` 前缀校验，软链接指向外部同样被挡。
- **URL**：默认关闭；开启后限 http/https 协议、可配超时与重定向跳数，**默认拒绝内网/保留/链路本地地址**（SSRF 防护），重定向每一跳都校验；本地测试连内网用 `CAPTCHA_URL_ALLOW_PRIVATE=1` 放开。
- **体积/尺寸**：超过 `CAPTCHA_MAX_IMAGE_BYTES` 或 `CAPTCHA_MAX_IMAGE_SIDE` 直接拒绝（防解压炸弹）。
- **鉴权**：配置 `CAPTCHA_API_TOKEN` 后，所有 `/api/v1/*` 写接口需带 `X-API-Token` 或 `Bearer`。

## 测试与冒烟

```bash
.venv/bin/python -m pytest              # 单元 + 接口测试
.venv/bin/python scripts/smoke.py      # 真起 uvicorn，真实 HTTP 验核心链路（含文件直传）
```

## 文档索引

- [CLAUDE.md](./CLAUDE.md) — 项目约定与规则层级
- [docs/设计-可扩展打码平台.md](./docs/设计-可扩展打码平台.md) — 问题、方案、取舍
- [docs/扩展指南.md](./docs/扩展指南.md) — 加类型 / 方案 / 变体 / 训练自己的数据

## 许可证

[MIT](./LICENSE)
