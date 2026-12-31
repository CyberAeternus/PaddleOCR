# PaddleOCR-VL-1.8 运行时 + 公共 IR（ocr-ir/1）适配器 — 交付文档

本目录是 PaddleOCR 侧的交付物：把 PaddleOCR-VL-1.8 的 per-page 结果（**外加表格识别模型给出的单元格框**）
映射为公共 IR `ocr-ir/1`，提供 MinerU `table-workbench` 可直接调用的 CLI（以及可选的 127.0.0.1:7870 HTTP 包装）。
前端（定位/提示词/复核/下载）由 MinerU 侧负责，不在本目录内。

- 代码目录：`paddleocr_ir/`（本目录）
- 样例（worktree 内，**当前产物：带 cells+polygon+旋转矫正**）：`samples/ir/invoice1_cells_rot/`、`samples/ir/waybill1_cells_rot/`
- 样例（共享副本，供 MinerU `POST /api/import-ir` 导入）：
  - `C:\pro\src\paddleOCR\.orca\ir-samples\invoice1_cells_rot`
  - `C:\pro\src\paddleOCR\.orca\ir-samples\waybill1_cells_rot`
  - 上一版（无旋转矫正，保留对比）：`ir-samples\invoice1_cells`、`ir-samples\waybill1_cells`（worktree：`samples/ir/invoice1_cells`、`waybill1_cells`）
  - 更早基线（无 cells、无 polygon，保留）：`ir-samples\invoice1`、`ir-samples\waybill1`

---

## 1. 结论速览

| 项 | 结果 |
| --- | --- |
| 运行时路径 | **Windows 原生**（未走 WSL2/Docker）：`paddlepaddle-gpu==3.2.1`（cu129）+ `paddleocr 3.8.0` + `paddlex 3.8.0`，1.8 `engine=native` |
| 单元格坐标路径 | **PaddleOCR-VL-1.8 块级结果 + 表格块裁剪后跑 `TableRecognitionPipelineV2`（表格分类 + RT-DETR-L 单元格检测 + PP-OCRv4 OCR）**，独立子进程执行；逻辑网格/HTML/文本由 `paddleocr_ir/cells.py` 确定性重建（见 3.10） |
| 旋转表格矫正 | `block_quad` 倾斜（≥3°）先去斜；方向由 `PP-LCNet_x1_0_doc_ori`（`DocImgOrientationClassification`，0/90/180/270）判定；分类器不可用/低置信或 OCR 质量可疑时回退 0/90/180/270 多方向评分选优。网格在转正后的图像空间构建（阅读方向），单元格 bbox/polygon 经逆旋转+平移映射回页坐标（见 3.11） |
| 多边形路径 | 块：1.8 raw `block_quad`（4 点，原序）归一化；单元格：检测框矩形四角（旋转表映射后为页坐标下的矩形四角，不编造四边形） |
| 适配器入口 | `C:\pro\src\paddleOCR\.orca\workspaces\paddleOCR\walleye\paddleocr_ir\cli.py`（配 venv python：`C:\paddleocr-vl\venv\Scripts\python.exe`）；入口命令未变，旋转矫正默认开启、无需新参数 |
| IR 顶层字段 | `schema_version: "ocr-ir/1"`；`tables[]` 新增可选扩展字段 `rotation_deg` / `rotation_source` |
| capabilities | `cell_bbox=true, polygon=true`（其余不变，见 3.6）；`--no-cells` / `--no-polygons` 可关 |
| MinerU 严格校验 | `invoice1_cells_rot`、`waybill1_cells_rot` 在 MinerU `validate_ir()` 下均为 **0 error**（扩展字段兼容） |
| 单测 | 105 项全部通过（纯 Python，不需要安装 PaddleOCR） |

---

## 2. 运行时（P0-1）

### 2.1 最终落地路径

| 内容 | 路径 / 值 |
| --- | --- |
| Python 虚拟环境 | `C:\paddleocr-vl\venv`（Python 3.12.16，`pip 25.0.1`），5.0 GB |
| 关键包 | `paddlepaddle-gpu 3.2.1`（cu129）、`paddleocr 3.8.0`、`paddlex 3.8.0`、`numpy 2.3.5`、`opencv-contrib-python 4.10.0.84`、`pypdfium2 5.16.1`、`pillow 13.0.0`（**无需新增 pip 包**：表格识别模型管线已包含在 paddlex 3.8 中） |
| 1.8 模型缓存 | `C:\Users\Administrator\.paddlex\official_models\PP-DocLayoutV4`（131 MB）、`PaddleOCR-VL-1.8`（1.8 GB） |
| 表格识别模型缓存（首次运行自动下载） | `PP-LCNet_x1_0_table_cls`（6.6 MB）、`RT-DETR-L_wired_table_cell_det`（124 MB）、`RT-DETR-L_wireless_table_cell_det`（124 MB）、`SLANeXt_wired`（349 MB）、`SLANeXt_wireless`（349 MB，管线初始化会加载但 cells→HTML 模式下不使用）、`PP-OCRv4_server_det`（109 MB）、`PP-OCRv4_server_rec_doc`（92 MB）；旋转矫正另加 `PP-LCNet_x1_0_doc_ori`（6.6 MB，`DocImgOrientationClassification`，与表格管线 `use_table_orientation_classify` 同一模型） |
| 多页后处理模型 | `C:\Users\Administrator\.paddlex\doc_postprocess`（28 MB） |
| 安装/运行日志 | `C:\paddleocr-vl\logs\`（`01..`、`10..14`、本次 `30_probe_table*.log`、`40_invoice1_cells.log`、`41_waybill1_cells.log`、`42_nocells_stderr.log`） |

### 2.2 实测安装命令

```bat
:: 1) 创建独立 venv（工作区外固定目录；conda create 因 Anaconda ToS 未接受失败，改为 venv）
C:\Users\Administrator\miniconda3\envs\mineru\python.exe -m venv C:\paddleocr-vl\venv

:: 2) 安装 PaddlePaddle GPU cu129
C:\paddleocr-vl\venv\Scripts\python.exe -m pip install paddlepaddle-gpu==3.2.1 ^
  -i https://www.paddlepaddle.org.cn/packages/stable/cu129/ ^
  --extra-index-url https://pypi.tuna.tsinghua.edu.cn/simple --timeout 120

:: 3) 安装 PaddleOCR 3.8 doc-parser
C:\paddleocr-vl\venv\Scripts\python.exe -m pip install "paddleocr[doc-parser]>=3.8.0,<3.9.0" ^
  -i https://pypi.tuna.tsinghua.edu.cn/simple --timeout 120
```

- GPU 自检（`C:\paddleocr-vl\scripts\smoke_gpu.py`）：`compiled_with_cuda True`、`cuda_device_count 1`、`device_name gpu:0`、`PaddlePaddle works well on 1 GPU.`、`matmul on gpu: Place(gpu:0)`；日志含 `GPU Compute Capability: 12.0, Driver API Version: 13.1, Runtime API Version: 12.9`。
- 本次表格识别所需模型由 `TableRecognitionPipelineV2` 首次调用时自动从 BOS 下载（约 1.15 GB），未额外 pip install。

### 2.3 启停命令

无常驻服务，纯 CLI 调用（模型已缓存在 `~/.paddlex`，无需联网）。

```bat
:: 直接实跑（MinerU 工作台不经占位符时的等价命令；cells/polygons 默认开启）
C:\paddleocr-vl\venv\Scripts\python.exe C:\pro\src\paddleOCR\.orca\workspaces\paddleOCR\walleye\paddleocr_ir\cli.py ^
  --input "C:\Users\Administrator\Downloads\发票1.pdf" ^
  --output-dir "C:\path\to\task-output" ^
  --pipeline-version v1.8
```

可选常驻 HTTP 包装（P1，默认 127.0.0.1:7870，避开 7860/7861）：

```bat
C:\paddleocr-vl\venv\Scripts\python.exe -m paddleocr_ir.serve --host 127.0.0.1 --port 7870
:: GET  /health  -> {"ok": true, "backend": "paddleocr_vl", "profile": "v1.8"}
:: POST /parse   {"input": "...", "output_dir": "...", "pages": "1-3,5", "pipeline_version": "v1.8",
::                 "cells": true, "polygons": true, "include_ir": false}
```

### 2.4 实测耗时 / 显存

| 场景 | 页面/像素（200 DPI） | 1.8 阶段 | 表格识别阶段（子进程） | 总计 | 峰值显存（nvidia-smi 1s 采样，整卡已用） |
| --- | --- | --- | --- | --- | --- |
| 发票1.pdf（3 页，2 表）**上一版**（无 cells/polygon） | 1652×2341 等 | predict 14.0/8.1/4.0 s | — | **33.0 s** | 19662 MB |
| 发票1.pdf **cells 版**（无旋转矫正） | 同上 | init 4.75 s + predict 11.4/6.9/3.4 s + restructure 0.19 s | wall 9.5 s（init 7.6 s + 0.95 s + 0.33 s） | **36.7 s** | 1.8 阶段 20368 MB；worker 15926 MB |
| 提运单1.pdf（1 页，2 表）**上一版** | 1651×2352 | predict 62.5 s | — | **69.1 s** | 20370 MB |
| 提运单1.pdf **cells 版**（无旋转矫正） | 同上 | init 4.62 s + predict 53.4 s + restructure 0.00 s | wall 10.1 s（init 7.7 s + 0.48 s + 1.36 s） | **68.7 s** | 1.8 阶段 21149 MB；worker 16298 MB |
| 发票1.pdf **当前**（cells+polygon+旋转矫正） | 同上 | init 4.64 s + predict 11.5/6.6/3.5 s + restructure 0.25 s | wall 10.3 s（init 7.9 s + 方向模型 0.28 s + p0 0.98 s + p2 0.40 s） | **37.5 s** | 1.8 阶段 19833 MB；worker 15691 MB |
| 提运单1.pdf **当前**（cells+polygon+旋转矫正） | 同上 | init 4.34 s + predict 54.6 s + restructure 0.00 s | wall 10.8 s（init 7.5 s + 方向模型 0.27 s + 0.51 s + 1.82 s） | **70.1 s** | 1.8 阶段 20688 MB；worker 16316 MB |

- 运行前基线已被桌面程序占用约 7.8–8.4 GB；1.8 管线增量约 12–12.7 GB。
- 显存控制：1.8 预测与后处理完成后**先关闭并释放 1.8 管线**（`pipeline.close()` + `gc.collect()` + `paddle.device.cuda.empty_cache()`），
  再以**独立子进程**（`paddleocr_ir/table_worker.py`）加载表格识别管线——两套模型不同时占用显存；
  `table_run_stats.json` 记录的 worker 阶段峰值 15.6–16.3 GB（含基线），24 GB 卡可安全运行。
- 预测耗时波动主要来自 VLM 输出 token 数；表格识别对每张表裁剪图仅 0.3–1.8 s。
- 旋转矫正的额外开销：`PP-LCNet_x1_0_doc_ori`（6.6 MB）首次加载 +0.27–0.28 s（缓存后），每张表裁剪图方向分类约 0.03–0.1 s；
  0° 表不增加额外表格识别次数；本次只有 p2-t0 判定为 270° 并只跑了 1 次识别（无多方向回退），整体耗时相对 cells 版 +0.8 s / +1.4 s。
- 子进程方式同时隔离 native 崩溃：worker 失败时该轮无 cells，回退到 1.8 HTML，IR 仍合法。

---

## 3. 适配器（P0-2）

### 3.1 代码结构与入口

```
paddleocr_ir/
  cli.py          # CLI 入口（可 python cli.py 直接执行，或 python -m paddleocr_ir）
  runner.py       # 运行时驱动：1.8 预测 + 多页后处理 + 调用表格识别子进程 + 写 IR
  table_worker.py # 子进程：TableRecognitionPipelineV2 对每个 table 块裁剪图跑单元格检测；含旋转矫正（block_quad 去斜 + PP-LCNet_x1_0_doc_ori 方向判定 + 多方向回退）
  adapter.py      # 纯 Python：per-page 结果 + 表格识别记录 + 页图 -> ocr-ir/1
  cells.py        # 纯 Python：block_quad/cell box -> polygon；cells 逻辑网格 + HTML 生成 + OCR 文本归属；旋转角估计/逆旋转映射/质量评分/方向选优
  mapping.py      # label -> 公共 type 映射、capabilities
  normalize.py    # bbox 归一化、layout score 匹配（IoU/包含度）
  tables.py       # HTML 表格 -> 逻辑网格 / n_row,n_col（rowspan/colspan 容错，stdlib）
  schema.py       # ocr-ir/1 校验器（含 polygon、table_cells、cells↔HTML 网格一致性）
  serve.py        # 可选 HTTP 包装（127.0.0.1:7870）
  tests/          # 80 项 unittest（离线，不需要 PaddleOCR）
```

**入口脚本绝对路径**（未变）：

```
C:\pro\src\paddleOCR\.orca\workspaces\paddleOCR\walleye\paddleocr_ir\cli.py
```

**MinerU `WORKBENCH_PADDLE_ADAPTER_CMD` 建议值**（未变；无占位符，workbench 自动追加 `--input ... --output-dir ... [--pages ...]`）：

```
C:\paddleocr-vl\venv\Scripts\python.exe C:\pro\src\paddleOCR\.orca\workspaces\paddleOCR\walleye\paddleocr_ir\cli.py
```

`cells`/`polygons` 默认开启，命令无需改动。

### 3.2 CLI 契约

```
python cli.py --input <pdf|img> --output-dir <dir>
              [--pages 1-3,5]              # 1 起页码，逗号分隔/区间；不传=全部
              [--pipeline-version v1.8]    # 默认 v1.8
              [--no-postprocess]           # 跳过 restructure_pages
              [--no-cells]                 # 跳过表格识别：table_cells=[]，tables[].html=1.8 HTML，cell_bbox=false
              [--no-polygons]              # 不输出 polygon：blocks/table_cells 的 polygon 全为 null，polygon=false
              [--chart] [--seal] [--deform] # 透传 use_chart_recognition / use_seal_recognition / use_layout_deform
              [--dpi 200]                  # PDF 渲染 DPI
              [--device gpu|cpu|...]       # 默认交给 PaddleOCR；表格 worker 使用同一 device
              [--no-crop]                  # 不裁剪 image/chart/seal 块
              [--stats-json <path>]        # 耗时/峰值显存
              [--from-raw <out>/raw]       # 离线模式：从已保存 raw 结果（含表格识别记录）重建 IR，不加载 PaddleOCR
```

- 成功 exit 0，stdout 最后一行打印 JSON 摘要；失败 exit 1，stderr 打印 `[paddleocr_ir] ERROR: ...`；运行日志走 stderr。
- `--pages` 按 1 起解析，`pages[]` 只包含所选页且 `index` 保留原页号，`source.page_count` 仍为文档总页数。
- `--no-cells` / `--no-polygons` 实测：发票第 3 页 `--pages 3 --no-cells --no-polygons` → `cell_bbox=false, polygon=false, table_cells=[], tables[0].html == html_vl18 (4×9), block polygon 全 null`，校验通过，不启动表格 worker。

### 3.3 输出目录布局

```
<output_dir>/
  ocr_ir.json                  # 顶层 IR（ocr-ir/1）
  markdown.md                  # 各页 markdown 拼接（PaddleOCR 1.8 res.markdown）
  postprocess_markdown.md      # restructure_pages 后 markdown（postprocess 开启时）
  pages/page_{i}.png           # 渲染页图（200 DPI，i = 0 起 page index）
  block_images/{block_id}.png  # image/chart/seal/header_image/footer_image 块裁剪
  raw/
    p{i}_res.json              # PaddleOCR-VL-1.8 per-page 原始结果（含 block_quad 等）
    p{i}_markdown.json         # {"markdown_text": ...}
    postprocess_res.json / postprocess_markdown.txt
    table_manifest.json        # 表格识别任务清单（裁剪图路径、裁剪框、页尺寸）
    table_crops/{table_id}.png # 每个 table 块裁剪图（pad 8 px）
    table_{table_id}.json      # 表格识别原始结果（cell_box_list / pred_html / table_ocr_pred；坐标在转正后图像空间）+ rotation 元数据（angle_ccw/source/steps/crop_size/upright_size）
    table_run_stats.json       # 表格识别子进程耗时/峰值显存
    meta.json                  # source/backend/capabilities/pages/cells/table_records/options（--from-raw 用）
    pipeline_config_resolved.yaml
    run_stats.json
  run_stats.json               # （--stats-json 指定时）与 raw/run_stats.json 相同
```

`--from-raw <output_dir>/raw --output-dir <dir>` 可离线重建 `ocr_ir.json`/`markdown.md`/`postprocess_markdown.md`/`block_images/`（含 cells 与 polygons）；
对两份新样例实测重建结果与原 `ocr_ir.json` **完全一致**（JSON 相等）。

### 3.4 最终 IR Schema（`schema_version = "ocr-ir/1"`）

顶层字段：

| 字段 | 说明 |
| --- | --- |
| `schema_version` | 固定 `"ocr-ir/1"` |
| `source` | `{"file": 输入绝对路径, "sha256": 64 位小写 hex, "page_count": 文档总页数}` |
| `backend` | `{"id":"paddleocr_vl", "profile":"v1.8", "engine":"native", "version":"paddleocr 3.8.0", "models":{"layout_detection":"PP-DocLayoutV4","vl_recognition":"PaddleOCR-VL-1.8-0.9B"}}` |
| `capabilities` | 见 3.6（固定 10 键） |
| `pages[]` | `{"index", "width", "height", "image": "pages/page_{i}.png"}`（宽高 = 200 DPI 页图像素） |
| `blocks[]` | 见下表 |
| `tables[]` | 见下表 |
| `table_cells[]` | 见下表（`--no-cells` 或表格识别失败/无表时为 `[]`） |
| `markdown` | 各页 markdown（1.8 `res.markdown`）拼接；离线 fixture 无 markdown 时由 blocks 合成（仅兜底） |
| `doc` | `{"postprocess_markdown", "postprocess": {...}, "processed_page_indices", "cells": {"enabled","polygons_enabled","tables_total","tables_with_cells","cell_count"}, "warnings", "options"}` |

`blocks[]` 字段（相对上一版的变化：`polygon` 现在有值）：

| 字段 | 类型 | 规则 |
| --- | --- | --- |
| `id` | str | `p{page}-b{n}`，n = `parsing_res_list` 数组下标（阅读顺序），从 0 起 |
| `page` / `type` / `sub_type` / `source_label` | — | 同上一版（见 3.5 映射表） |
| `bbox` | [float×4]\|null | 归一化 `[x0,y0,x1,y1]` ∈ [0,1]（相对 `pages[].width/height`），仍是外接矩形 |
| `source_bbox_px` | [int×4]\|null | 原始像素 bbox |
| `polygon` | [[x,y]×N]\|null | **来自 1.8 raw `block_quad`**（缺失时试 `block_polygon_points`），点序原样保留，坐标归一化到 [0,1]，顶点数 ≥3（实测全部为 4 点）；无 quad/退化（面积 0）→ null；`--no-polygons` 时恒 null |
| `text` / `html` | str / str\|null | 同上一版（table 块 `html` 为 1.8 HTML） |
| `order` | int | 同上一版（block_order 优先，null 用下标，冲突顺延，`(page, order)` 唯一单调） |
| `parent_table` | null | 仍未填（PaddleOCR-VL 不提供表题/表注归属） |
| `confidence` | float\|null | 仅版面检测分数（`layout_only`） |
| `image_path` | str\|null | `block_images/{block_id}.png`（image/chart/seal/header_image/footer_image） |

`tables[]` 字段：

| 字段 | 类型 | 规则 |
| --- | --- | --- |
| `id` / `page` / `block_id` | — | `p{page}-t{n}`、页号、对应 block id |
| `bbox` / `source_bbox_px` | — | 表格块外接矩形（归一化 / 像素） |
| `html` | str\|null | **cells 可用时**：由表格识别模型单元格检测结果生成的 HTML（与 `table_cells` 同一网格、同源，见 3.10）；**cells 不可用/`--no-cells` 时**：1.8 HTML |
| `html_vl18` | str\|null | 始终保留 PaddleOCR-VL-1.8 原始 HTML（便于对照/回退） |
| `cells_source` | str\|null | `"table_recognition_v2"` 或 null |
| `n_row` / `n_col` | int\|null | 与 `table_cells` 同一网格（HTML 解析一致）；无 cells 时由 1.8 HTML 解析 |
| `merged_across_pages` / `continued_from` | bool / str\|null | 同上一版（多页后处理跨页表格标记） |
| `rotation_deg` | number（可选扩展） | 为使表格正立而对裁剪图施加的**逆时针旋转角度**（PIL `Image.rotate` 约定，范围 [0,360)；0 表示未旋转）。本次：`p2-t0` = 270.0，其余 0.0 |
| `rotation_source` | str\|null（可选扩展） | 旋转依据：`orientation_classifier` / `block_quad` / `multi_direction`（组合用 `+` 连接）；未旋转为 null |

`table_cells[]` 字段：

| 字段 | 类型 | 规则 |
| --- | --- | --- |
| `id` | str | `p{page}-t{n}-r{row}c{col}`（逻辑网格起始行列，row/col 从 0 起），全局唯一 |
| `table_id` | str | 所属表 id |
| `page` | int | 与所属表一致 |
| `row`, `col` | int | 逻辑网格起始行列（0 起） |
| `row_span`, `col_span` | int | 逻辑网格跨度（≥1） |
| `bbox` | [float×4] | 归一化 `[x0,y0,x1,y1]`（单元格检测框 + 裁剪偏移，clamp 到页图） |
| `polygon` | [[x,y]×4] | **矩形四角**（TL, TR, BR, BL：`[[x0,y0],[x1,y0],[x1,y1],[x0,y1]]`）——表格单元格检测模型只输出矩形框，不编造四边形；`--no-polygons` 时 null |
| `text` | str | 单元格内 OCR 文本（PP-OCRv4，按 OCR 框与单元格重叠 ≥50% 归属、阅读顺序拼接） |
| `html` | str | 单元格内 HTML 片段（`text` 的 HTML 转义），与 `tables[].html` 中该 `<td>` 内容一致 |

真实片段（`invoice1_cells`，节选）：

```json
{
  "schema_version": "ocr-ir/1",
  "capabilities": {"block_bbox": true, "cell_bbox": true, "reading_order": true, "html_tables": true,
                   "confidence": "layout_only", "polygon": true, "page_image": true, "image_crops": true,
                   "multi_page_postprocess": ["merge_tables", "relevel_titles"], "chart_seal_default_image": true},
  "blocks": [
    {"id": "p0-b9", "page": 0, "type": "table", "source_label": "table",
     "bbox": [0.132567, 0.519436, 0.931598, 0.793251], "source_bbox_px": [219, 1216, 1539, 1857],
     "polygon": [[0.132688, 0.519273], [0.93131, 0.520271], [0.931432, 0.793351], [0.133093, 0.791998]],
     "html": "<table><tr><td>Marks &amp; Numbers</td>...", "order": 9, "confidence": 0.9656}
  ],
  "tables": [
    {"id": "p0-t0", "page": 0, "block_id": "p0-b9", "bbox": [0.132567, 0.519436, 0.931598, 0.793251],
     "html": "<table><tbody><tr><td>Marks&amp;Numbers</td>...</tbody></table>",
     "html_vl18": "<table><tr><td>Marks &amp; Numbers</td>...</table>",
     "cells_source": "table_recognition_v2", "n_row": 6, "n_col": 7,
     "merged_across_pages": false, "continued_from": null}
  ],
  "table_cells": [
    {"id": "p0-t0-r0c0", "table_id": "p0-t0", "page": 0, "row": 0, "col": 0, "row_span": 1, "col_span": 1,
     "bbox": [0.132959, 0.52203, 0.308253, 0.548317],
     "polygon": [[0.132959, 0.52203], [0.308253, 0.52203], [0.308253, 0.548317], [0.132959, 0.548317]],
     "text": "Marks&Numbers", "html": "Marks&amp;Numbers"}
  ],
  "doc": {"postprocess_markdown": "...", "cells": {"enabled": true, "polygons_enabled": true,
          "tables_total": 2, "tables_with_cells": 2, "cell_count": 53}, "warnings": []}
}
```

### 3.5 label → 公共 type 映射表

PP-DocLayoutV4 的 25 个类别全部覆盖（`sub_type` 在 type 与原始 label 不同时保留原 label，否则 null）：

| PaddleOCR `block_label` | 公共 `type` | `sub_type` |
| --- | --- | --- |
| `doc_title` | `doc_title` | null |
| `paragraph_title` | `paragraph_title` | null |
| `text` | `text` | null |
| `vertical_text` | `text` | `vertical_text` |
| `content` | `text` | `content` |
| `abstract` | `text` | `abstract` |
| `algorithm` | `text` | `algorithm` |
| `reference` | `text` | `reference` |
| `reference_content` | `text` | `reference_content` |
| `aside_text` | `text` | `aside_text` |
| `table` | `table` | null |
| `figure_title` | `table_caption` | `figure_title` |
| `footnote` | `table_footnote` | `footnote` |
| `vision_footnote` | `table_footnote` | `vision_footnote` |
| `header` | `header` | null |
| `header_image` | `header` | `header_image` |
| `footer` | `footer` | null |
| `footer_image` | `footer` | `footer_image` |
| `number` | `page_number` | `number` |
| `formula` / `display_formula` / `inline_formula` / `formula_number` | `formula` | 原 label（除 `formula` 本身） |
| `seal` | `seal` | null |
| `chart` | `chart` | null |
| `image` | `image` | null |
| 其它 / 空 | `other` | 原 label（或 null） |

别名：`title`/`document_title`→`doc_title`；`sub_title`/`section_title`→`paragraph_title`；
`table_title`/`table_caption`/`figure_caption`/`chart_title`→`table_caption`；`table_footnote`→`table_footnote`；
`stamp`→`seal`；`figure`/`picture`→`image`；`page_number`/`page_no`→`page_number`；
`equation`→`formula`；`list`/`list_item`/`ordered_list`/`unordered_list`→`list`。
公共 type 集：`text, doc_title, paragraph_title, header, footer, page_number, list, image, seal, chart, table, table_caption, table_footnote, formula, other`。

### 3.6 Capabilities（实测值）

```json
{
  "block_bbox": true,
  "cell_bbox": true,
  "reading_order": true,
  "html_tables": true,
  "confidence": "layout_only",
  "polygon": true,
  "page_image": true,
  "image_crops": true,
  "multi_page_postprocess": ["merge_tables", "relevel_titles"],
  "chart_seal_default_image": true
}
```

- `cell_bbox=true`：`--no-cells` 时改 false 且 `table_cells=[]`；表格识别失败的表回退 1.8 HTML（该表无 cells，整体 capability 仍按请求开关填写，`doc.warnings` 记录）。
- `polygon=true`：块 polygon 来自 1.8 `block_quad`；单元格 polygon 为单元格检测框矩形四角；`--no-polygons` 时改 false 且所有 polygon=null。
- `multi_page_postprocess`：按本次是否执行 `restructure_pages` 填写（默认开启时为 `["merge_tables","relevel_titles"]`，`--no-postprocess` 时为 `[]`）。
- `chart_seal_default_image=true`：默认 chart/seal 仅裁图。

### 3.7 多页后处理

同上一版：默认调用 `restructure_pages(merge_tables=True, relevel_titles=True)`（单页也调用）；结果只放文档级（`doc.postprocess_markdown`、`postprocess_markdown.md`、`tables[].merged_across_pages/continued_from`），单页 `blocks` 保持原始形态。本次样例无跨页表格合并。

### 3.8 图片裁剪

同上一版：image/chart/seal/header_image/footer_image 按 `source_bbox_px` 从 200 DPI 页图裁剪到 `block_images/{block_id}.png`。

### 3.9 P1 选项与 HTTP 包装

- `--chart` → `use_chart_recognition=True`；`--seal` → `use_seal_recognition=True`；`--deform` → `use_layout_deform=True`（未在样例验证）。
- HTTP：`POST /parse` 子进程调用 CLI，payload 支持 `cells`/`polygons`（false 时追加 `--no-cells`/`--no-polygons`）；`/health`、400、`/parse` 已实测（上一版）。

### 3.10 单元格级定位与多边形：技术选型与实现

**选型（两条路径的评估）**

| 方案 | 结论 |
| --- | --- |
| A. 整条 PP-StructureV3 管线替换 1.8 | **不采用**。会替换掉 1.8 的 blocks / 阅读顺序 / markdown / 多页后处理，存在已有字段退化风险，且需要再加载一整套版面+OCR+表格模型；1.8 的块级定位、HTML、阅读顺序已满足要求，cells 只需增量补齐。 |
| B. 1.8 块级结果 + 对每个 `table` 块裁剪后跑 `TableRecognitionPipelineV2`（**采用**） | PaddleOCR 3.8 自带 `TableRecognitionPipelineV2`（表格分类 `PP-LCNet_x1_0_table_cls` + 有线/无线单元格检测 `RT-DETR-L_*_table_cell_det` + 有线/无线结构模型 `SLANeXt_*` + `PP-OCRv4_server_det/rec_doc`）。对裁剪图设 `use_layout_detection=False`（整图即一张表）、`use_table_orientation_classify=False`，并开启 `use_wired/wireless_table_cells_trans_to_html=True`：管线直接输出单元格检测框 `cell_box_list`（NMS 后原始检测集）与 OCR 文本 `table_ocr_pred.{rec_boxes,rec_texts}`（已按单元格切分）。坐标在裁剪图内，加裁剪偏移（8 px padding 后的 crop 左上角）回页面像素。 |

**为什么不用 PaddleX 自己生成的 HTML / cell 顺序直接配对**

实测发现 `TableRecognitionPipelineV2`（默认 SLANeXt 结构模式）返回的 `pred_html` 的 `<td>` 顺序与 `cell_box_list` 的几何顺序并非严格一一对应（发票 p0 表第 3 行即出现 HTML 行与检测行错位；整页运单表有 2 处 span 不一致；且 `cell_box_list` 经过裁剪/重排）。因此采用**确定性自建网格**：

1. 以检测框的 x/y 边做一维聚类得到列/行边界（`cluster_positions`，容差 `max(5, min(20, 0.0075 × 表格长边))` px：小表与 PaddleX 固定 5 px 相同，大表避免几像素噪声把网格切碎——整页运单表空洞从 426 个降到 17 个，发票表结果不变）；
2. 每个检测框按边界索引得到 `(row, col, row_span, col_span)`；**重叠/嵌套检测框按面积大者优先保留**（面积降序、再按行/列/检测序，确定性），其余丢弃（如发票 p0 20 个检测框保留 17 个；运单整页表 121 → 97）；
3. 压缩仅由被丢弃框产生的空行/空列；
4. OCR 框按与单元格的重叠率（≥50%）归属到单元格，文本按阅读顺序以空格拼接；
5. 由同一网格+文本生成 `tables[].html`（空洞用空 `<td></td>` 占位以保证 HTML 逻辑网格矩形且与 `row/col` 对齐）与每个 `table_cells[]`。

**cells ↔ HTML 网格一致性验证**

- 构造上：HTML 与 cells 由同一 `(row, col, row_span, col_span, text)` 网格生成；HTML 中每个非占位 `<td>` 与一个 cell 一一对应，占位 `<td></td>` 无对应 cell。
- 自动校验（`schema.py` + 单测 + 本次样例实测）：
  1. 用 `tables.parse_table_grid()` 重新解析 `tables[].html`，解析出的 `(n_row, n_col)` 必须等于 `tables[].n_row/n_col`，且等于 `max(row+row_span)` / `max(col+col_span)`；
  2. 每个 cell 的 `(row, col, row_span, col_span, text)` 必须出现在解析出的 HTML 单元格集合中（本次两样例均为 True）；
  3. cells 在逻辑网格中互不重叠（`schema.validate_ir` 检查），`id` 唯一且为 `p{page}-t{n}-r{row}c{col}`，`table_id`/`page` 与所属表一致；
  4. 解析出的 HTML 单元格数 − cells 数 = 空占位 `<td></td>` 数（发票 p0-t0：22−17=5；p2-t0：36−36=0；运单 p0-t0：1−1=0；p0-t1：114−97=17）。
- MinerU `validate_ir()` 与本仓库 `schema.validate_ir()` 对两样例均 0 error。

**单元格 polygon**

`RT-DETR-L_*_table_cell_det` 只输出轴对齐矩形框，因此单元格 `polygon` 为矩形四角（TL→TR→BR→BL，归一化）；不编造旋转四边形。`bbox` 为同一矩形的 `[x0,y0,x1,y1]`。

**块 polygon**

来自 1.8 raw `block_quad`（`[[x,y]×4]`，页面像素），归一化到 `pages[].width/height`，点序原样保留；缺失/退化（面积 0）时为 null。实测 1.8 对所有块都输出 `block_quad`（两份样例 48/48、4/4 块均有 4 点多边形）。

### 3.11 旋转表格矫正（item 8）

**问题**：发票1 第 3 页的表格在页面里横放 90°。1.8 的块 bbox/quad 正确（竖长条 `[520,280,736,2164]`），但把裁剪图直接送表格识别时 PP-OCRv4 读出乱码（`TTANNIINN`、`raaareiee`、`rrrertraeitr` …），网格被转置成 9×4，与 MinerU 参考 4×9 全部冲突。

**方向判定方式（选型）**

1. **block_quad 倾斜角（优先）**：`cells.skew_angle_from_quad` 对四边形每条边求屏幕角并折叠到 [-45,45)，按边长加权平均得到去斜所需的 PIL 逆时针角。实测 1.8 对本问题表的 quad 是**轴对齐竖长矩形**（skew ≈ -0.07°）——布局检测器给的是区域外接四边形，表格文字 90° 旋转时 quad 仍是轴对齐的，**拿不到 90° 信息**；quad 只能反映页面倾斜（skew），因此 |skew| ≥ 3° 时先按该角度任意角旋转去斜（PIL bicubic），否则跳过。
2. **方向分类模型（主判定）**：使用 PaddleOCR 3.8 自带的轻量文档方向分类模型 **`PP-LCNet_x1_0_doc_ori`**（`DocImgOrientationClassification`，6.6 MB；与 PaddleX 表格管线 `use_table_orientation_classify` 同一模型），对（去斜后的）表格裁剪图预测 `0/90/180/270`（PIL 逆时针角，即把图旋转该角度后正立），置信 < 0.5 视为不可用。实测 4 张 table 裁剪图：`invoice p0-t0`→0°(0.895)、`invoice p2-t0`→**270°**(0.924)、`waybill p0-t0`→0°(0.926)、`waybill p0-t1`→0°(0.882)；把图人为旋转 90/180/270 后模型也分别正确预测出反方向（探针日志 `C:\paddleocr-vl\logs\51_probe_orient.log`）。
3. **多方向兜底**：方向模型不可用/低置信，或按判定角度跑出的 OCR 质量 `cells.text_quality`（`mean(rec_scores) × (0.5 + 0.5 × 非空占比)`）< 0.6 时，对同一（去斜）裁剪图补跑 0/90/180/270 四次表格识别，`cells.choose_best_rotation` 选优：现任角度（分类器判定值，或 0°）只有被挑战者**超过 margin=0.15** 才替换——避免小裁剪图（如运单 `p0-t0` 1×1，旋转后 OCR 分数 0.908 vs 正立 0.838）被误翻转。实测本轮 4 张表均按分类器角度只跑 1 次识别、未触发兜底（p2-t0 `candidates={"270": 0.966}`，其余 `{"0": 0.80–0.98}`）。

**坐标逆映射（转正 → 原页）**

- worker 把转正后图像的 `table_res`（`cell_box_list` / `table_ocr_pred.rec_boxes` / `rec_polys`）与 `rotation.steps`（每步 `{angle_ccw, from_size, to_size, reason}`）、`crop_size`、`upright_size` 写进 `raw/table_{tid}.json`。
- `cells.build_rotated_table_cells`：**先在转正空间**用与未旋转表完全相同的确定性网格算法生成 cells（`row/col/row_span/col_span/text/html/n_row/n_col` 均为阅读方向，p2 表为 4 行×9 列），再把每个 cell 的 bbox 四角按逆旋转逐级映射回原始裁剪图、加裁剪偏移、除以页图宽高归一化：
  `x = cosθ·(x'−W'/2) − sinθ·(y'−H'/2) + W/2`，`y = sinθ·(x'−W'/2) + cosθ·(y'−H'/2) + H/2`（PIL `rotate(angle, expand=True)` 的精确逆，90/180/270 与任意角均用 PIL 实测点对点验证，误差 <1px）。
- 映射后 `bbox` = 四角的轴对齐包围盒；`polygon` = 映射后的四角环（90° 倍数旋转下即页坐标下的矩形四角；若存在任意倾角，它是旋转四边形）。
- **越界校验**：`schema.validate_ir` 校验每个 cell 的 bbox 必须落在所属表 `source_bbox_px` 内，容差 `max(12px, 1% × 页长边)`（= 裁剪 8px padding + 取整；已有未旋转表实测最大越界 8px）。本次 p2 映射后最大越界 3.7px；镜像/角度错误会越界数百像素并被校验拒绝。另有单测覆盖「越界拒绝 / 容差内通过」。
- p0/p1 等未旋转表：分类器判 0°、无 steps → 与上一版 cells 版逐字段一致（实测 `blocks`/`pages`/`markdown`/`postprocess_markdown`/`cells` 全部相等，仅新增 `rotation_deg=0.0, rotation_source=null` 两个扩展字段）。

**效果（发票 p2-t0）**

| | 上一版（未矫正） | 本次（270° 矫正） |
| --- | --- | --- |
| 网格 | 9×4（转置） | **4×9**（与 1.8 `html_vl18` 及 MinerU 参考 4×9 一致） |
| 非空单元格 | 18/36（乱码） | **20/36** |
| 与 1.8 HTML 按位置归一化比对 | 0/16 一致 | **19/20 一致**（唯一差异 `CONTAINER NO:` → `CONTAINER NC`） |
| 示例文本 | `TTANNTIINN`、`raaareiee`、`rrrertraeitr`、`TALOL` | `发票号`、`CONTAINER NC`、`CTUS26030003`、`CICU8733994`、`2026/3/19`、`LODZ`、`Chengdu`、`USD 2000`、`USD 550`、`USD 350`、`USD 2900`、`TOTAL`、`TOTAL AMOUNT (USD)` |

**输出字段**：`tables[].rotation_deg`（本次 `p2-t0`=270.0，其余 0.0）、`tables[].rotation_source`（本次 `p2-t0`=`"orientation_classifier"`，其余 null）；raw `table_{tid}.json` 的 `rotation` 含 `angle_ccw/source/quad_skew_deg/orientation{angle,score}/steps/candidates/crop_size/upright_size`；`run_stats.json` 的 `table_recognition.tables[]` 记录 `rotation_deg/rotation_source/candidates`。旋转不改变 `blocks[].polygon`。

---

## 4. 样例（全部来自真实运行）

| 样例 | 输入 | 页数 | blocks | tables（有 cells 的表） | cells 数 | 块 polygon | 单元格 polygon | 耗时 / 1.8 峰值 / worker 峰值 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `invoice1_cells_rot`（**当前**） | `发票1.pdf` | 3/3 | 48 | 2/2 | **53**：`p0-t0` 17（6×7，5 空占位）、`p2-t0` 36（**4×9**，270° 矫正，0 洞） | 48/48（4 点） | 53/53（矩形 4 角） | **37.5 s** / 19833 MB / 15691 MB |
| `waybill1_cells_rot`（**当前**） | `提运单1.pdf` | 1/1 | 4 | 2/2 | **98**：`p0-t0` 1（1×1）、`p0-t1` 97（36×19，17 空占位） | 4/4（4 点） | 98/98（矩形 4 角） | **70.1 s** / 20688 MB / 16316 MB |
| `invoice1_cells`（上一版，保留） | `发票1.pdf` | 3/3 | 48 | 2/2 | 53：`p0-t0` 17（6×7）、`p2-t0` 36（9×4，未矫正=乱码） | 48/48 | 53/53 | 36.7 s / 20368 MB / 15926 MB |
| `waybill1_cells`（上一版，保留） | `提运单1.pdf` | 1/1 | 4 | 2/2 | 98 | 4/4 | 98/98 | 68.7 s / 21149 MB / 16298 MB |
| `invoice1` / `waybill1`（更早基线，保留） | 同上 | — | — | 0/2（无 cells） | 0 | 0 | — | 33.0 s / 69.1 s |

- 旋转角：`invoice1_cells_rot` 的 `p2-t0` = **270°**（`orientation_classifier`，quad skew -0.07° 未触发去斜）；同文件 `p0-t0` = 0°；`waybill1_cells_rot` 两表均 0°（未旋转）。
- 未旋转表不回归：`invoice1_cells_rot` 与 `invoice1_cells` 对比——`blocks`/`pages`/`markdown`/`postprocess_markdown` 完全相等，`p0-t0` 的 table（除新增 rotation 扩展字段）与 17 个 cells 完全相等；`waybill1_cells_rot` 与 `waybill1_cells` 的 tables（除 rotation 字段）与 98 个 cells 完全相等。
- cells 覆盖率：发票 2/2 表、53 格；运单 2/2 表、98 格（合计 4/4 表、151 格）。单元格文本非空：发票 33/53、运单 52/98；单元格 polygon 覆盖 53/53、98/98；块 polygon 覆盖 48/48、4/4（均 4 点）。
- 路径（当前产物）：
  - worktree：`C:\pro\src\paddleOCR\.orca\workspaces\paddleOCR\walleye\samples\ir\invoice1_cells_rot\`、`...\samples\ir\waybill1_cells_rot\`
  - 共享副本：`C:\pro\src\paddleOCR\.orca\ir-samples\invoice1_cells_rot\`、`...\ir-samples\waybill1_cells_rot\`
  - 旧目录 `invoice1_cells`、`waybill1_cells`、`invoice1`、`waybill1` 均保留未动。
- 每个新样例目录含：`ocr_ir.json`、`markdown.md`、`postprocess_markdown.md`、`pages/page_*.png`、`raw/`（含 `table_*.json`（含 rotation 元数据）、`table_crops/`、`table_run_stats.json`、`meta.json`）、`block_images/`（运单为空目录）、`run_stats.json`。
- 旧基线 raw（`samples/ir/invoice1/raw`，meta 中 `cell_bbox/polygon=false`）用新代码 `--from-raw` 重建仍合法：capabilities 保持 false，不产出 cells/polygons。
- 运单 `p0-t1` 是 1.8 把整张运单表单识别为一个 table 块（bbox ≈ 整页），表格模型将其拆成 97 个字段框，逻辑网格 36×19 较粗；仍如实输出 cells + 短占位 HTML。
- 校验：MinerU `workbench/core/ocr_ir.py::validate_ir`（只读加载，`PYTHONDONTWRITEBYTECODE=1`）对 worktree 与 `.orca/ir-samples` 两份当前样例均 **0 error**（扩展字段 `rotation_deg`/`rotation_source` 兼容）；本仓库 `schema.validate_ir` 0 error；`--from-raw` 重建与原 `ocr_ir.json` 完全一致。

---

## 5. 测试（P0-4）

```bat
cd C:\pro\src\paddleOCR\.orca\workspaces\paddleOCR\walleye
C:\paddleocr-vl\venv\Scripts\python.exe -m unittest discover -s paddleocr_ir/tests -t . -v
```

结果：**Ran 105 tests — OK**（纯 Python，不 import paddleocr/paddlex；只需 Pillow + pypdfium2）。

覆盖（新增/更新）：
- `test_mapping.py`：label→type 全表、capability 矩阵（`cell_bbox=true, polygon=true`）；
- `test_tables.py`：表格 HTML→n_row/n_col（rowspan/colspan/畸形/嵌套表/空表）；
- `test_normalize.py`：bbox 归一化、IoU、包含度匹配；
- `test_cells.py`：`block_quad`→polygon 归一化/点序保留/clamp/点数<3/共线→null；矩形 polygon 四角；`cluster_positions`；cells 逻辑网格（2×3、rowspan/colspan、重叠检测框大者优先、空行空列压缩、退化框丢弃）；OCR 文本归属与多文本排序、HTML 转义；HTML 网格与 cells 一致（parse_table_grid 往返）；无框/缺结果→not ok；
- `test_rotation.py`（新增）：`normalize_angle`；`block_quad`→倾斜角（真实 p2 竖长 quad ≈0、真实 p0 小倾斜、人为倾斜 ±10/25/-30° 返回修正角、90° 旋转仍为 0、非法 quad→None）；PIL 旋转逆映射（90/180/270/任意角往返、真实 p2 发票号 cell 映射回页坐标、两步旋转组合、任意角映射为旋转四角）；`map_table_res_to_original`（空 steps 不变、旋转后 cell_box_list/rec_boxes/rec_polys 映射、不修改入参）；`build_rotated_table_cells`（转正空间建 1×2 网格后映射到页、polygon/bbox 一致、HTML 往返、空 steps 等价于 `build_table_cells`、非法 steps→not ok）；`text_quality`（好/乱码/空）；`choose_best_rotation`（p2 实测分值→270、运单 1×1 小图→0、正立表→0、无 0° 候选/空输入）；
- `test_adapter.py`：上一版全部用例 + block_quad→polygon（含退化/无 quad）、`polygons=False`、表格记录→cells + `html`/`html_vl18` 分离与 `cells_source`、`cells=False` 回退 1.8 HTML、`polygons=False` 时 cell polygon 为 null、表格识别失败回退、旋转元数据（`rotation_deg`/`rotation_source`；转正 1×2 网格映射回页后 bbox/polygon 正确）；
- `test_schema.py`：字段/类型、重复 `(page, order)`、capability 校验、polygon（≥3 点、[0,1]、非退化、`polygon=false` 时非空报错）、table_cells（id 格式/唯一、table_id/page、row/col/span、bbox 必填、polygon）、cells 与 `n_row/n_col` 网格一致性与单元格重叠检查、`rotation_deg`/`rotation_source` 扩展字段校验、单元格越界 table bbox 拒绝（容差内通过）；
- `test_cli.py`：`--pages` 解析；`--from-raw` 全流程（含 cells/polygons 重建、postprocess 开关、失败非 0）。

---

## 6. 已知限制与差距

1. **单元格只覆盖 `table` 块**：cells 来自 1.8 `table` 块的裁剪图；非表格块只有 `bbox` + `polygon`，无单元格概念。
2. **单元格 polygon 是矩形四角**（RT-DETR-L 单元格检测只给轴对齐框）；块 polygon 来自 1.8 `block_quad`（4 点）。旋转矫正后单元格 polygon 是转正四角映射回页坐标的环（90° 倍数下仍是轴对齐矩形四角；若 `block_quad` 触发任意角去斜则是旋转四边形，bbox 取其 AABB）。不做编造。
3. **单元格文本来自 PP-OCRv4 OCR**（表格模型管线），与 1.8 VLM 的文本/HTML 可能不同；`tables[].html` 是表格模型 cells 生成的 HTML（与 cells 同源），1.8 HTML 保留在 `tables[].html_vl18`（可用于对照/回退，但**不能**与 cells 混用——网格不一致）。
4. **表格结构质量**：表格检测网格是物理单元格；1.8 VLM HTML 可能行数更多/不同（如发票 p0：6×7 vs 16×6）。运单整页表单被 1.8 判为 table 后得到 36×19 粗网格（97 格、17 个空占位）；网格中可能出现空占位 `<td></td>`（发票 p0-t0 5 个、运单 p0-t1 17 个），这是保持 HTML 矩形网格与 `row/col` 对齐所必需。
5. **重叠检测框**按面积大者优先保留（与 PaddleX 检测序优先不同但确定性）；被丢弃的嵌套小框不输出（发票 p0 20→17、运单 p0-t1 121→97）。
6. **网格聚类容差**为自适应：`max(5, min(20, 0.0075×表格长边))` px；小表等价 PaddleX 固定 5 px。测试可用 `tolerance=` 覆盖。
7. **`confidence`** 仍仅为版面检测分数（`layout_only`），非识别置信度。跨后端口径（与 MinerU 侧对齐）：`layout_only` = 版面/检测分弱信号、**未校准**，不是识别置信度；MinerU 的 basic 档另有 OCR 识别分（`confidence_source=ocr_rec_mean`），PaddleOCR 后端没有识别分。
8. **`parent_table`** 仍未填（null）；`figure_title`→`table_caption`、`footnote/vision_footnote`→`table_footnote` 保留 `source_label`。
9. **chart/seal 默认不识别**（仅裁图）；`--chart`/`--seal` 可开（未在样例验证）。
10. **显存**：1.8 阶段峰值 20.4–21.1 GB（含约 8.4 GB 桌面基线）；表格 worker 为独立子进程、在 1.8 管线关闭后启动，峰值 15.9–16.3 GB（含基线）；两阶段不叠加，整套流程在 24 GB 卡上通过。若机器上还有其他 GPU 占用，1.8 阶段余量约 3 GB，需注意。
11. **表格模型额外缓存**约 1.15 GB（`~/.paddlex/official_models`，含 SLANeXt 两个结构模型 698 MB——`TableRecognitionPipelineV2` 初始化时加载但在 cells→HTML 模式下不使用）。
12. **MinerU 导入侧注意**：`workbench/core/ir_artifacts.py::copy_ir_bundle` 早期只复制 `pages[].image` 与 `images/`，**不复制 `block_images/`**；MinerU 侧已在工作台提交 `94aaae88` 修复（导入时复制 `block_images/`，实测 200），此处保留记录。
13. **旋转矫正的限制**：(a) 1.8 的 `block_quad` 对 90° 横放的表仍是轴对齐矩形，**无法**由 quad 推出 90° 方向，方向依赖 `PP-LCNet_x1_0_doc_ori` 分类器（对 4 张真实裁剪图实测正确）；若分类器误判且置信 ≥0.5 且该方向 OCR 质量 ≥0.6，则不会触发多方向回退——可用 `rotation_source=orientation_classifier` 追溯。(b) 多方向回退只在分类器不可用/低置信或首轮质量 <0.6 时触发，选优需挑战者超过现任 +0.15。(c) `block_quad` 的倾斜去斜（≥3°）使用任意角旋转 + 逆映射，单元格 polygon 为旋转四边形、bbox 为 AABB；本次样例未触发（skew 均 <0.5°），仅单测覆盖。(d) 旋转矫正只作用于表格 cells 的坐标；`blocks[].bbox/polygon`（1.8 输出）不做旋转。(e) 单元格越界校验容差为 `max(12px, 1% 页长边)`（来自裁剪 padding/取整，非零），超出即校验失败。
14. **未修改** `C:\pro\src\customMineru`、7861 工作台、主工作区 `C:\pro\src\paddleOCR` 的 main 分支（仅向 `.orca/ir-samples/` 复制样例）。代码在当前 Orca worktree 中，未做 git commit。
15. **跨后端能力口径（2026-12-31 与 MinerU 侧工作台提交 `f5d8d091` 对齐）**：PaddleOCR-VL 后端 = `confidence="layout_only"`（仅 PP-DocLayoutV4 版面分，未校准）、`polygon=true`（块级 4 点多边形 + 单元格矩形四角）、`cell_bbox=true`、`multi_page_postprocess=["merge_tables","relevel_titles"]`（1.8 `restructure_pages`，确定性）。MinerU 侧各档：flash `confidence=none, polygon=false, multi_page_postprocess=[]`；basic `confidence=layout_only`（另有 OCR 识别分弱信号 `confidence_source=ocr_rec_mean`）、`polygon=true`（仅单元格，来自 UNet TSR 结构多边形）、`multi_page_postprocess=[]`；standard/advanced `confidence=layout_only`（仅布局分）、`polygon=false`（块级 quad 未进公开 model_json，如实 null/false）、`multi_page_postprocess=[]`。多页后处理取值两边不同名、不冲突：Paddle 侧是确定性合并（默认开启），MinerU 侧是 LLM 辅助的 `["title_leveling","cross_page_table_cell_merge"]`（per-task 开关，需 OpenAI 兼容 LLM，无 LLM 时工作台 409/禁用）。
