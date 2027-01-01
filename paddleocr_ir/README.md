# PaddleOCR-VL-1.8 运行时 + 公共 IR（ocr-ir/1）适配器 — 交付文档

本目录是 PaddleOCR 侧的交付物：把 PaddleOCR-VL-1.8 的 per-page 结果（**外加表格识别模型给出的单元格框**）
映射为公共 IR `ocr-ir/1`，提供 MinerU `table-workbench` 可直接调用的 CLI（以及可选的 127.0.0.1:7870 HTTP 包装）。
前端（定位/提示词/复核/下载）由 MinerU 侧负责，不在本目录内。

- 代码目录：`paddleocr_ir/`（本目录）
- 样例（worktree 内，**当前产物：带 cells+polygon+旋转矫正**）：`samples/ir/invoice1_cells_rot/`、`samples/ir/waybill1_cells_rot/`
- 轻量探测结果（`--probe`，ocr-probe/1）：`samples/probe/invoice1.json`、`samples/probe/waybill1.json`（`--orientation off` 对照：`samples/probe/*_orientation_off.json`）
- 独立 cells 模块样例（`cells-module/1`）：`samples/cells_module/{invoice1/page_0,invoice1/page_2,waybill1/page_0}/`（共享副本：`C:\pro\src\paddleOCR\.orca\cells-module-samples\`）
- Jev 试点：输入 `samples/jev/inputs/{invoice1,waybill1}/`、分数 `samples/jev/scores_paddleocr_vl_{invoice1,waybill1}.json`、粗检 `samples/jev/rank_check_{invoice1,waybill1}.json` 与说明 `samples/jev/README.md`（Jev Q8_0 服务 18599 实跑；已复制到 `C:\pro\src\paddleOCR\.orca\jev-samples\`）
- 样例（共享副本，供 MinerU `POST /api/import-ir` 导入）：
  - `C:\pro\src\paddleOCR\.orca\ir-samples\invoice1_cells_rot`
  - `C:\pro\src\paddleOCR\.orca\ir-samples\waybill1_cells_rot`
  - 上一版（无旋转矫正，保留对比）：`ir-samples\invoice1_cells`、`ir-samples\waybill1_cells`（worktree：`samples/ir/invoice1_cells`、`waybill1_cells`）
  - 更早基线（无 cells、无 polygon，保留）：`ir-samples\invoice1`、`ir-samples\waybill1`

---

## 1. 结论速览

| 项 | 结果 |
| --- | --- |
| 运行时路径 | **Windows 原生**（未走 WSL2/Docker）：`paddlepaddle-gpu==3.2.1`（cu129）+ `paddleocr 3.8.0` + `paddlex 3.8.0`；默认推理引擎 `paddle`、VL 后端 `native`（见 2.5） |
| 轻量探测 `--probe` | `ocr-probe/1`：pypdfium2 文本层/页尺寸 + 可选 `PP-LCNet_x1_0_doc_ori`（CPU）方向抽样；**不加载 1.8/表格管线、不占显存**；实测发票 2.59 s / 运单 2.33 s（auto），`--orientation off` 68 ms / 60 ms（见 3.12） |
| 设备/引擎/VLM 后端开关 | `--device cpu|gpu|gpu:0|...`（`gpu` 规范化为 `gpu:0`）、`--engine paddle|paddle_static|paddle_dynamic|transformers|onnxruntime`、`--vl-backend native|vllm-server|sglang-server|fastdeploy-server|mlx-vlm-server|llama-cpp-server`（非 native 必须 `--vl-server-url`）；记录在 `backend.engine/device/vl_backend`（见 2.5、3.4） |
| 单元格坐标路径 | **PaddleOCR-VL-1.8 块级结果 + 表格块裁剪后跑 `TableRecognitionPipelineV2`（表格分类 + RT-DETR-L 单元格检测 + 默认 PP-OCRv6 OCR，`--ocr-engine ppocrv4` 可回退）**，独立子进程或常驻 worker 执行；逻辑网格/HTML/文本由 `paddleocr_ir/cells.py` 确定性重建；每格附 OCR 识别置信度 `confidence`/`confidence_source`（见 3.10、3.16） |
| 旋转表格矫正 | 页级：`--doc-orientation auto`（默认）用 Paddle doc preprocessor（`PP-LCNet_x1_0_doc_ori`）旋转页面并把所有块/版面坐标逆映射回原页帧，`rotation_auto=true`（见 3.16）；表格级：`block_quad` 倾斜（≥3°）先去斜；方向由 `PP-LCNet_x1_0_doc_ori` 判定；分类器不可用/低置信或 OCR 质量可疑时回退 0/90/180/270 多方向评分选优。网格在转正后的图像空间构建（阅读方向），单元格 bbox/polygon 经逆旋转+平移映射回页坐标（见 3.11） |
| 多边形路径 | 块：1.8 raw `block_quad`（4 点，原序）归一化；单元格：检测框矩形四角（旋转表映射后为页坐标下的矩形四角，不编造四边形） |
| 独立 cells 模块 | `python -m paddleocr_ir.cells_cli --page-image <page_i.png> --manifest <manifest.json> --output-dir <dir>` → `cells_result.json`（`cells-module/1`）；复用 table_worker + cells 逻辑，不加载 1.8；单表失败/超时不阻断（见 3.13） |
| Jev 区域质量分试点 | `jev_prepare` 生成区域 PNG + `payloads.json`（整块完整候选：text/公式/同源表格 HTML）；`jev_score` 支持 `/v1/rm/score`（8030）、OpenAI 兼容 `minicpm_ocr_jev`、llama.cpp `/v1/systemone`（Jev Q8_0 实测 `127.0.0.1:18599`），只认 `verdict=="scored"`、丢弃 0.0/-1.0，仅相对排序；实测 invoice 39/39、waybill 4/4 scored，PIL 渲染（无 Playwright），table/formula `render_degraded`（见 3.14） |
| 适配器入口 | `C:\pro\src\paddleOCR\.orca\workspaces\paddleOCR\walleye\paddleocr_ir\cli.py`（配 venv python：`C:\paddleocr-vl\venv\Scripts\python.exe`）；入口命令未变，旋转矫正默认开启、无需新参数 |
| IR 顶层字段 | `schema_version: "ocr-ir/1"`；`tables[]` 可选扩展 `rotation_deg` / `rotation_source`；`backend` 可选扩展 `device` / `vl_backend` |
| capabilities | issue #8 后默认：`block_bbox/cell_bbox/reading_order/html_tables/polygon/block_polygon/page_image/image_crops=true`，`confidence="layout_only"`，`chart_to_table=true, seal=true, formula=true, rotation_auto=true, region_status=true, native_text_layer=false, region_score="none", streaming=false, kie=false, chart_seal_default_image=false`，`language`=58 个代码（见 3.6/3.16）；`--no-cells/--no-polygons/--no-chart/--no-seal/--doc-orientation off` 可关/降级并如实反映 |
| 几何标记 | `blocks[].geometry_flags`（可选扩展，仅标记不改坐标）：`bbox_shorter_than_content` = 文本类块内容 ≥2 非空行且 bbox 高度 h<45px 或 h<页内中位数×1.3（200 DPI）；实测 invoice 3 个（p0-b11/p1-b11/p1-b17）、waybill 0 个（见 3.15） |
| issue #8 能力补齐（item 28） | ① `language` 58 语种（PP-OCRv6 4+46 + 1.8 八种民族文字，出处见 3.16）；② `formula=true`（case_formula.jpg 实测 5 个 display_formula 输出 LaTeX）；③ chart/seal **默认开启**（发票印章出文本；chart 图表→markdown 表；`--no-chart/--no-seal` 关并置 `chart_seal_default_image=true`）；④ `--doc-orientation auto` 页级方向矫正（发票 p2 检出 270°，块/cell 坐标映射回原页，p2 表仍 4×9 rot270、cells 53 不变；p2 版面块 8→4、发票总块 48→44）；⑤ `blocks[].status`（ok/skipped_seal/skipped/skipped_no_vlm；1.8 无真块级失败，近似）、`pages[].status`；⑥ `table_cells[].confidence/confidence_source`（ppocrv6_rec/ppocrv4_rec；发票 36/53、运单 51/98 非空格有分）；⑦ KIE 需 LLM→`kie=false`（item 31 实测 PP-ChatOCRv4 提示循环可用，见 3.18；推荐 KIE 留平台提示词模式）；Jev 留给平台侧→`region_score="none"`；streaming 保持 false；⑧ vl_gguf warm 发票 **10.09 s / 8.18 GB**、运单 13.14 s / 8.18 GB（≤15 s/≤12 GB 不回退），单测 322（见 3.16） |
| `structure` 子档 POC（item 29，PP-StructureV3 无 VLM） | `--pipeline structure`：直接用 PaddleOCR 3.8 `PPStructureV3`（PP-DocLayout_plus-L 版面 + PP-OCRv6 det/rec + SLANeXt/SLANet_plus 表格结构 + RT-DETR 单元格 + 页级方向），**不 import/不初始化 0.9B VLM**，输出同契约 `ocr-ir/1`（`backend.profile="structure"`，`vl_backend="none"`）。实测：发票1 GPU 12.6 s / CPU **24.9 s**（v1.8 native 34.8 s；v1.8 vl_gguf warm 10.1 s）、提运单1 GPU 12.7 s / CPU **18.8 s**（v1.8 62.0 s）；cells 44（p0 17 + p2 27，p2 仍 4×9/rot270）、运单 99（CPU 92）；`polygon/block_polygon/formula/chart_to_table/seal=false`（PP-StructureV3 仅返回轴对齐框；formula 因 tokenizers 缺 `from_buffer` 无法初始化），`cell_bbox/reading_order/html_tables/rotation_auto/region_status=true`，`multi_page_postprocess=[]`，`language`=PP-OCRv6 50 语；KunOCR/本仓 validate 0 error（见 3.17） |
| KIE 可行性评估（item 31） | PP-ChatOCRv4 的 KIE 核心 = 文本+表格 prompt→OpenAI 兼容 LLM；本机 8080 `qwen2.5-14b-instruct` **实测通过**：发票1 IR 3 键 `{发票号码:4200027963, 开票日期:12/03/2026, 价税合计:105,802.60美元}` **3.9 s**（text 1.5 s + table 0.28 s）；5 键（含不存在字段）4.5 s（缺失键不进 `chat_res`、列入 `missing_keys`）；structure IR 3.4 s；运单 2/4 键 7.6 s。官方 `PPChatOCRv4Doc` 类因 venv 缺 `paddlex[ie]`（langchain*/qianfan；openai 已装）无法实例化；**MLLM(PP-DocBee) 不需要**、retriever 可关（`use_vector_retrieval=False`）、版面/OCR 可复用现有 IR 的 `visual_info`。**推荐：KIE 归平台提示词模式 / 独立后处理，adapter 保持 `kie=false` 不加 `--kie`**；提供可选 POC `paddleocr_ir/kie_poc.py`（不改主 CLI/IR），报告见 3.18 |
| 单栈性能 POC（item 25） | ① **1.8 BF16 GGUF + llama.cpp（b11901 CUDA 12.4）`--vl-backend llama-cpp-server` 已实测**：发票 3 页 VLM 阶段 19.8→**4.2 s**（4.7×），整卡峰值 **6.0–6.3 GB**（含 server ~2.6GB + 桌面 ~2.4GB），整条 CLI（含表 worker 10.3 s）warm **19.9 s** / server 冷启动首跑 33.7 s；`--no-cells --no-polygons` 快档 **9.87 s**。② `--ocr-engine ppocrv6`：单元格文本 v6 整体更优（发票 MinerU 一致率 0.957→0.988、exact 39→49/53；运单 0.709→0.796），耗时/显存无实质增量。③ `--line-polys`（PP-StructureV3 行框 + 文本匹配归属）：发票 3 个 flagged 块 **7/7 行全部找回**（2/2、4/4、2/2）→ 能根治"bbox 只框首行"，扩展字段需 MinerU 登记（见 §7） |
| MinerU 严格校验 | `invoice1_cells_rot`、`waybill1_cells_rot`（item 28 新样例）、`item28/{formula,chart,chart_off}`、`line_polys/invoice1`、`line_polys/waybill1` 在 KunOCR/MinerU `validate_ir()` 与本仓 schema 下均为 **0 error**；`samples/ir_v4_backup/*` 旧样例保持兼容 |
| 初始化优化 / v6 默认（item 26） | ① **`--ocr-engine` 默认改 `ppocrv6`**（`--ocr-engine ppocrv4` 仍可回退；`cells_cli` 同步加 `--ocr-engine`）；`samples/ir/*_cells_rot` 已用 v6 重跑（旧 v4 备份 `samples/ir_v4_backup/`）。② 表 worker 改用 **slim 组件化管线**（同一 PaddleX v2 推理逻辑但跳过未使用的 SLANeXt_wired/wireless）：init 7.9→**6.3 s**（含 paddlex import 1.8 s；模型加载 cls 1.2 + RT-DETR wired/wireless 1.29/1.27 + OCR ~0.8），4 表 `table_res` 与原 v6 **逐字节一致**。③ 新增**常驻表 worker** `table_worker.py --serve --port 18621` + `--table-worker-url <url|auto>`：第二次运行表阶段 init≈0、wall 10.3→**0.56 s**，常驻占 ~1.5–1.9 GB；与 llama 18610 同卡空闲整卡 ~6.6–7.1 GB。④ **目标达成**：llama warm + 常驻表 worker，发票 3 页总 **10.1 s**（首跑 11.3 s；POC 19.9 s）、运单 **13.5 s**（POC 22.3 s），整卡峰值 **7.8–8.0 GB**（≤15 s / ≤12 GB）；仅 slim 子进程（无常驻）18.5 s 未达（见 §7.4） |
| 单测 | 322 项全部通过（纯 Python，不需要安装 PaddleOCR；probe/jev/line_polys/worker/issue8 测试不依赖 paddle 与服务） |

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

### 2.5 推理引擎与设备（`--engine` / `--device` / `--vl-backend`）

正常解析模式支持以下开关（全部经 `runner.validate_engine_args` 校验，非法值 **exit 1** + stderr）：

| 参数 | 取值 | 默认 | 行为 |
| --- | --- | --- | --- |
| `--device` | `cpu`、`gpu`、`gpu:0`、`gpu:1`、`xpu`… | 不传 → PaddleOCR 默认（本机 `gpu:0`） | 透传 `PaddleOCRVL(device=...)`；同时透传给表格识别子进程（`TableRecognitionPipelineV2(device=...)`）与 worker 内方向分类器。**规范化**：`gpu`（或 `cuda`）→ `gpu:0`，记录在 `backend.device`；`gpu:0` 原样；`cpu` 原样 |
| `--engine` | `paddle`（默认）、`paddle_static`、`paddle_dynamic`、`transformers`、`onnxruntime` | `paddle` | 透传 `PaddleOCRVL(engine=...)`；取值与 `paddleocr._common_args.SUPPORTED_INFERENCE_ENGINE_LIST` 一致。记录在 `backend.engine` |
| `--vl-backend` | `native`（默认）、`vllm-server`、`sglang-server`、`fastdeploy-server`、`mlx-vlm-server`、`llama-cpp-server` | `native` | 非 native 时透传 `PaddleOCRVL(vl_rec_backend=..., vl_rec_server_url=..., vl_rec_api_model_name=...)`；`native` 不显式传（保持 PaddleOCR 默认）。记录在 `backend.vl_backend` |
| `--vl-server-url` | URL，如 `http://127.0.0.1:8118/v1` | 无 | **当 `--vl-backend` 非 native 时必填**，否则 exit 1 |
| `--vl-api-model-name` | 字符串，可选 | 无 | 非 native 时透传 `vl_rec_api_model_name` |

- `backend` 块示例（实测 `--device gpu:0 --engine paddle --no-cells --no-polygons` 小图冒烟）：
  ```json
  {"id": "paddleocr_vl", "profile": "v1.8", "engine": "paddle", "device": "gpu:0",
   "vl_backend": "native", "version": "paddleocr 3.8.0",
   "models": {"layout_detection": "PP-DocLayoutV4", "vl_recognition": "PaddleOCR-VL-1.8-0.9B"}}
  ```
  旧样例（`invoice1_cells_rot` 等，本轮之前的产物）的 `backend.engine` 记录的是旧语义的 VL 后端（`"native"`），仍为合法字符串；新跑结果统一写 `engine`（推理引擎）+ `vl_backend` + `device`。
- `doc.options` 同步记录 `engine` / `device` / `vl_backend`。
- 非 native VL 后端时，表格识别仍在本机 Paddle 子进程执行（与 VL 后端无关）；`--no-cells` 可完全跳过。

**支持矩阵**（摘自仓库 `docs/version3.x/pipeline_usage/PaddleOCR-VL.md`「PaddleOCR-VL 推理方式与硬件支持矩阵」；✅ 支持 / 🚧 适配中 / ❌ 不支持）：

| 推理方式 | NVIDIA GPU | x64 CPU | Apple Silicon | AMD GPU | 昆仑芯 XPU | 海光 DCU | 华为昇腾 NPU |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PaddlePaddle（`--engine paddle`，本地） | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | 🚧 |
| Transformers（`--engine transformers`，本地） | ✅ | ✅ | 🚧 | 🚧 | 🚧 | 🚧 | 🚧 |
| PaddlePaddle + vLLM（`--vl-backend vllm-server`） | ✅ | ❌ | ❌ | ✅ | 🚧 | ✅ | ✅ |
| PaddlePaddle + SGLang（`sglang-server`） | ✅ | ❌ | ❌ | 🚧 | 🚧 | 🚧 | 🚧 |
| PaddlePaddle + FastDeploy（`fastdeploy-server`） | ✅ | ❌ | ❌ | 🚧 | ✅ | 🚧 | 🚧 |
| PaddlePaddle + MLX-VLM（`mlx-vlm-server`） | ❌ | ❌ | ✅ | ❌ | ❌ | ❌ | ❌ |
| PaddlePaddle + llama.cpp（`llama-cpp-server`） | ✅ | ✅ | 🚧 | 🚧 | 🚧 | 🚧 | 🚧 |
| Transformers + vLLM/SGLang/FastDeploy | ✅ | ❌ | ❌ | 🚧 | 🚧 | 🚧 | 🚧 |
| Transformers + MLX-VLM | ❌ | ❌ | ✅ | ❌ | ❌ | ❌ | ❌ |
| Transformers + llama.cpp | ✅ | ✅ | 🚧 | 🚧 | 🚧 | 🚧 | 🚧 |

实测与未实测说明（本机）：
- **实测**：`--device gpu:0 --engine paddle`（680×70 小图 5.5 s，`backend={"engine":"paddle","device":"gpu:0","vl_backend":"native"}`）与 `--device cpu --engine paddle`（同图 init 29.5 s + predict 23.4 s = 53.0 s，`device="cpu"`）均可运行；CPU 上跑 1.8 非常慢（每页数十秒~分钟级），仅作设备可用性冒烟，不建议生产使用。
- **未实测（本机没有对应依赖/服务）**：`transformers` 引擎（`hf` 不可达、未装 transformers 的推理栈）、`vllm-server`/`sglang-server`/`fastdeploy-server`/`mlx-vlm-server`（需外部推理服务；vLLM/SGLang/FastDeploy 在 Windows 上不能原生运行，需 Docker/远端服务）。参数透传与校验已用 mock 单测覆盖（`test_engine_args.py`）。
- **`llama-cpp-server` 已实测（item 25，2027-01-01）**：本机 `llama.cpp b11901`（CUDA 12.4 构建）+ 官方 **PaddleOCR-VL-1.8 BF16 GGUF**（0.9B）+ mmproj，`--vl-backend llama-cpp-server --vl-server-url http://127.0.0.1:18610/v1 --vl-api-model-name PaddleOCR-VL-1.8-0.9B`；VLM 阶段 4.2 s（发票 3 页）、整卡峰值 6.0–6.3 GB，详见 §7.1。

---

## 3. 适配器（P0-2）

### 3.1 代码结构与入口

```
paddleocr_ir/
  cli.py          # CLI 入口（可 python cli.py 直接执行，或 python -m paddleocr_ir）
  runner.py       # 运行时驱动：1.8 预测 + 多页后处理 + 调用表格识别子进程 + 写 IR
  table_worker.py # 表格识别 worker（单元格检测 + 文本 OCR；含旋转矫正 block_quad 去斜 + PP-LCNet_x1_0_doc_ori 方向判定 + 多方向回退）；默认用 slim 组件化管线（同 PaddleX TableRecognitionV2 推理代码，跳过未用的 SLANeXt_wired/wireless；失败回退公共 TableRecognitionPipelineV2）；manifest.ocr_engine=ppocrv6（默认）|ppocrv4 选择单元格文本 OCR 模型（PP-OCRv6_medium_det/rec 或 PP-OCRv4_server_det/rec_doc）；支持两种模式：`table_worker.py <manifest.json>` 一次性子进程（默认由 runner 自动用），`table_worker.py --serve --port 18621` 常驻 HTTP（GET /health、POST /run）
  line_worker.py  # 子进程（--line-polys，item 25 POC）：PP-StructureV3 最小配置（仅文本检测/识别，关表格/公式/图表/印章/区域/方向）输出每页 dt_polys 行框 + 文本
  structure_runner.py # `--pipeline structure`（item 29 POC）：PP-StructureV3 直接产 ocr-ir/1（无 VLM；layout+OCR+表格结构/单元格+页级方向；能力与映射见 3.17）
  kie_poc.py      # item 31 KIE 可行性 POC（不接主 CLI）：读 ocr_ir.json → ChatOCRv4 text/table KIE prompt → OpenAI 兼容 LLM（复用 PaddleX OpenAIBotChat + GenerateKIEPrompt；见 3.18）
  adapter.py      # 纯 Python：per-page 结果 + 表格识别记录 + 页图 -> ocr-ir/1
  cells.py        # 纯 Python：block_quad/cell box -> polygon；cells 逻辑网格 + HTML 生成 + OCR 文本归属；旋转角估计/逆旋转映射/质量评分/方向选优
  mapping.py      # label -> 公共 type 映射、capabilities
  normalize.py    # bbox 归一化、layout score 匹配（IoU/包含度）
  tables.py       # HTML 表格 -> 逻辑网格 / n_row,n_col（rowspan/colspan 容错，stdlib）
  schema.py       # ocr-ir/1 校验器（含 polygon、table_cells、cells↔HTML 网格一致性）
  serve.py        # 可选 HTTP 包装（127.0.0.1:7870）
  probe.py        # 轻量探测 `--probe`（ocr-probe/1；pypdfium2 + 可选 CPU 方向分类，不加载 1.8/表格管线）
  cells_module.py # 独立 cells 模块纯逻辑（manifest 解析/坐标系校验/区域裁剪/结果组装与校验，cells-module/1）
  cells_cli.py    # 独立 cells 模块 CLI（`python -m paddleocr_ir.cells_cli`；复用 table_worker.py + cells.py，不依赖 1.8）
  jev_prepare.py  # Jev 试点：从 ocr_ir.json 生成区域 PNG + payloads.json（整块完整候选）
  jev_score.py    # Jev 试点：打分脚本（/v1/rm/score 默认、OpenAI 兼容可选；只认 verdict=scored）
  jev_rank.py     # Jev 试点：与 MinerU 参考按页+IoU 配对做相对排序粗检（有分数后用）
  jev_render.py   # Jev 试点：systemone 路线候选文本渲染（tracecell.render 优先，PIL 回退；公式/表格降级）
  tests/          # 335 项 unittest（离线，不需要 PaddleOCR）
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
# 正常解析模式
python cli.py --input <pdf|img> --output-dir <dir>
              [--pages 1-3,5]              # 1 起页码，逗号分隔/区间；不传=全部
              [--pipeline v1.8|structure]  # 默认 v1.8（PaddleOCR-VL VLM）；structure=PP-StructureV3 无 VLM 档（见 3.17）
              [--pipeline-version v1.8]    # 默认 v1.8（仅 v1.8 档）
              [--no-postprocess]           # 跳过 restructure_pages
              [--no-cells]                 # 跳过表格识别：table_cells=[]，tables[].html=1.8 HTML，cell_bbox=false
              [--no-polygons]              # 不输出 polygon：blocks/table_cells 的 polygon 全为 null，polygon=false
              [--chart|--no-chart] [--seal|--no-seal] [--deform]
                                           # chart/seal 识别默认 ON（issue #8 起）；--no-* 关闭并如实降级 capabilities/status
              [--doc-orientation auto|off] # 页级方向矫正（默认 auto：PP-LCNet_x1_0_doc_ori，坐标逆映射回原页；off 关闭）
              [--dpi 200]                  # PDF 渲染 DPI
              [--device cpu|gpu|gpu:0|...] # 透传 PaddleOCRVL 与表格 worker；gpu 规范化为 gpu:0（见 2.5）
              [--engine paddle|paddle_static|paddle_dynamic|transformers|onnxruntime]
              [--vl-backend native|vllm-server|sglang-server|fastdeploy-server|mlx-vlm-server|llama-cpp-server]
              [--vl-server-url <url>]      # 非 native VL 后端必填
              [--vl-api-model-name <name>] # 可选
              [--ocr-engine ppocrv6|ppocrv4] # 表格单元格文本 OCR 模型（默认 ppocrv6；ppocrv4 回退；见 §7.2/§7.4）
              [--table-worker-url <url|auto>] # 使用常驻表 worker（table_worker.py --serve，默认端口 18621；auto=探测）；默认每次起子进程（见 §7.4）
              [--line-polys]               # POC：PP-StructureV3 行框归属到文本块 -> blocks[].line_polygons（见 §7.3）
              [--no-crop]                  # 不裁剪 image/chart/seal 块
              [--stats-json <path>]        # 耗时/峰值显存
              [--from-raw <out>/raw]       # 离线模式：从已保存 raw 结果（含表格识别记录）重建 IR，不加载 PaddleOCR

# 轻量探测模式（ocr-probe/1；不加载 1.8/表格管线，见 3.12）
python cli.py --probe <pdf|img> [--pages 1-3] [--json-out <path>]
              [--orientation auto|off] [--max-orient-pages 5] [--dpi 200]
```

- 成功 exit 0，stdout 最后一行打印 JSON 摘要（`--probe` 模式为完整 ocr-probe/1 JSON，或用 `--json-out` 写文件）；失败 exit 1，stderr 打印 `[paddleocr_ir] ERROR: ...`；运行日志走 stderr。
- `--pages` 按 1 起解析，`pages[]` 只包含所选页且 `index` 保留原页号，`source.page_count` 仍为文档总页数。
- `--no-cells` / `--no-polygons` 实测：发票第 3 页 `--pages 3 --no-cells --no-polygons` → `cell_bbox=false, polygon=false, table_cells=[], tables[0].html == html_vl18 (4×9), block polygon 全 null`，校验通过，不启动表格 worker。
- **已确认的参数组合**（MinerU 工作台按子档位/设备传入）：
  - `--input <f> --output-dir <d> --no-cells --no-polygons`（v1.8 仅块级/快速档）：`capabilities.cell_bbox=false, polygon=false`；`table_cells=[]`；`tables[].html` 回退 1.8 HTML；`blocks[].polygon=null`；不启动表格 worker；`schema_valid=true`。可再叠加 `--device cpu|gpu|gpu:0`、`--engine …`、`--vl-backend …`。
  - `--device cpu` 与 `--device gpu` / `--device gpu:0`：均接受；`gpu` 规范化为 `gpu:0` 并记入 `backend.device`（真实冒烟见 2.5）。
  - `--engine paddle|paddle_static|paddle_dynamic|transformers|onnxruntime` 与 `--vl-backend native|vllm-server|sglang-server|fastdeploy-server|mlx-vlm-server|llama-cpp-server`；非 native 无 `--vl-server-url` → exit 1；非法值 → exit 1。
  - `--pipeline structure`：走 PP-StructureV3；`--device/--engine/--ocr-engine/--doc-orientation/--pages/--dpi/--no-cells/--no-crop/--stats-json/--from-raw` 生效；`--vl-backend/--vl-server-url/--pipeline-version/--chart/--seal/--line-polys/--no-polygons/--table-worker-url` 被忽略（日志提示）；`--from-raw` 可从 structure 的 `raw/meta.json` 精确重建。
  - `--ocr-engine ppocrv6`（默认）/`ppocrv4`；`--table-worker-url http://127.0.0.1:18621|auto`（不可达/未开自动回退子进程，日志有 warning；`stats.table_recognition.worker_mode=persistent_http|subprocess`、`worker_url`）；`--table-worker-url` 也记录在 `doc.options.table_worker_url`。
  - `--probe` 模式：只认 `--probe/--pages/--json-out/--orientation/--max-orient-pages/--dpi`；若同时传入 `--device`/`--no-cells`/`--no-polygons`/`--engine`/`--vl-backend` 等解析模式参数会被**接受并忽略**（不报错；probe 固定用 CPU 方向分类、不加载 1.8）；probe 不需要 `--output-dir`/`--input`。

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
| `backend` | `{"id":"paddleocr_vl", "profile":"v1.8", "engine":"paddle", "device":"gpu:0", "vl_backend":"native", "version":"paddleocr 3.8.0", "models":{"layout_detection":"PP-DocLayoutV4","vl_recognition":"PaddleOCR-VL-1.8-0.9B"}}`；`engine`=推理引擎（`paddle`/`transformers`/…），`device`=解析后的设备（`gpu`→`gpu:0`），`vl_backend`=VL 后端（`native`/`vllm-server`/…）。旧样例里 `engine` 曾写 `"native"`（旧语义），仍合法 |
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
| `geometry_flags` | [str]（可选扩展） | 见 3.15；新产物每块均输出（无标记为 `[]`），校验器接受缺失/`null` 以兼容旧 IR；当前枚举仅 `"bbox_shorter_than_content"` |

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

默认运行（issue #8，item 28 起；native 或 llama-cpp-server，默认 `--ocr-engine ppocrv6`）：

```json
{
  "block_bbox": true,
  "cell_bbox": true,
  "reading_order": true,
  "html_tables": true,
  "confidence": "layout_only",
  "polygon": true,
  "block_polygon": true,
  "page_image": true,
  "image_crops": true,
  "multi_page_postprocess": ["merge_tables", "relevel_titles"],
  "chart_seal_default_image": false,
  "region_status": true,
  "region_score": "none",
  "streaming": false,
  "kie": false,
  "rotation_auto": true,
  "native_text_layer": false,
  "language": ["zh", "zh-Hant", "en", "ja", "fr", "de", "it", "es", "pt", "nl", "pl", "ro", "cs", "sv", "no", "da", "fi", "hu", "tr", "vi", "id", "ms", "az", "af", "bs", "hr", "cy", "et", "ga", "is", "ku", "lt", "lv", "mt", "mi", "oc", "sk", "sl", "sq", "sw", "tl", "uz", "la", "sr-Latn", "ca", "eu", "gl", "lb", "rm", "qu", "bo", "mn-Mong", "ug", "kk", "ii", "ko", "za", "bca"],
  "chart_to_table": true,
  "seal": true,
  "formula": true
}
```

- 各键随本次运行参数如实变化：`--no-cells` → `cell_bbox=false`；`--no-polygons` → `polygon=false, block_polygon=false`；`--no-chart` → `chart_to_table=false`；`--no-seal` → `seal=false`；`--doc-orientation off` → `rotation_auto=false`；`chart_seal_default_image = (not chart_enabled and not seal_enabled)`（表示 chart/seal 仅作裁图不识别）。
- `confidence="layout_only"`：`blocks[].confidence` 仍是版面检测分（弱信号，未校准）；单元格 OCR 置信度独立放在 `table_cells[].confidence` + `confidence_source`，不改变该键口径。
- `region_score="none"`：适配器不输出 `blocks[].region_score*`（Jev 由平台/sidecar 另行打分并置 `independent`）；`kie=false`（PP-ChatOCRv4 需 LLM）；`streaming=false`；`native_text_layer=false`（VLM 档无原生文本层）。详见 3.16 与 6.3。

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

### 3.12 轻量探测 `--probe`（`ocr-probe/1`，item 11）

用于场景自适应路由的快速探测。**不 import / 不加载 PaddleOCR-VL-1.8 与表格识别管线**，只使用 pypdfium2（页数、页尺寸、文本层与逐字坐标、200 DPI 渲染）、PIL（图片输入）以及按需加载的 6.6 MB `PP-LCNet_x1_0_doc_ori` 方向分类器（`DocImgOrientationClassification(device="cpu")`，仅 `--orientation auto` 时）；不占显存。

```
paddleocr_ir/cli.py --probe <pdf|img> [--pages 1-3,5] [--json-out <path>]
                    [--orientation auto|off] [--max-orient-pages 5] [--dpi 200]
```

- 不传 `--json-out`：ocr-probe/1 JSON 打到 stdout；传 `--json-out`：写入该文件（stdout 空，stderr 打印写入路径）。
- 成功 exit 0；输入不可读/解析失败、非法 `--orientation` / `--max-orient-pages`、非法 `--pages` → exit 1 + stderr `[paddleocr_ir] ERROR: ...`。
- 支持 PDF 与图片（png/jpg/jpeg/bmp/tif/tiff/webp）；其它扩展名如实写 `native_format`（如 `docx`），`page_count=0`、其余指标为零并写 notes。
- `--pages` 为 1 起页码/区间：`text_layer`、`table_hint`、`script_hint` 与方向抽样都基于所选页；`source.page_count` 与 `source.page_sizes` 始终描述整份文档（notes 中注明选择）。
- `--orientation auto`（默认）：从所选页中确定性等距抽样至多 `--max-orient-pages`（默认 5）页，渲染 200 DPI 页图后 CPU 方向分类；`--orientation off`：跳过（`orientation_source="skipped"`，不 import paddle，毫秒级）。
- 解析模式参数（`--device`/`--no-cells`/`--no-polygons`/`--engine`/…）在 probe 模式下被接受并忽略；probe 不需要 `--input`/`--output-dir`。

**输出 JSON（schema `ocr-probe/1`）字段定义**

| 字段 | 类型 | 定义 |
| --- | --- | --- |
| `schema_version` | str | 固定 `"ocr-probe/1"` |
| `source.file` | str | 输入绝对路径 |
| `source.sha256` | str | 文件 SHA-256（64 位 hex） |
| `source.page_count` | int | 文档总页数（图片=1；不支持的格式=0） |
| `source.page_sizes` | [[int,int]×N] | 每页 200 DPI 渲染像素尺寸 `ceil(pt×200/72)`（与 pypdfium2 `page.render(scale=200/72)` 输出一致；图片为像素尺寸） |
| `native_format` | str | `pdf` / `image` / 其它扩展名（小写，无点） |
| `text_layer.pages_with_text` | int | 所选页中文本层非空白字符数 ≥ **20** 的页数（`MIN_TEXT_CHARS_PER_PAGE`） |
| `text_layer.ratio` | float | `pages_with_text / 所选页数`（0–1，4 位小数） |
| `text_layer.chars_total` | int | 所选页文本层非空白字符总数 |
| `text_layer.chars_per_page_avg` | float | `chars_total / 所选页数`（1 位小数） |
| `text_layer.garbled_ratio` | float | 非空白字符中 U+FFFD 或 Unicode 类别 Cc/Cf/Co/Cs/Cn 的占比（粗判，6 位小数） |
| `scanned` | bool | `text_layer.ratio < 0.1`（`SCANNED_TEXT_RATIO_THRESHOLD`；notes 中写明阈值与实际值）；不支持的格式为 false |
| `doc_orientation_dist` | {"0","90","180","270": int} | 抽样页中分类器置信 ≥0.5 的页按标签计数（标签 = 使页面正立所需 PIL 逆时针角度）；低置信/失败页不计数、记入 notes |
| `orientation_source` | str | `"PP-LCNet_x1_0_doc_ori"`（分类器已运行）/ `"skipped"`（off、无页、不支持的格式、`--max-orient-pages 0`）/ `"unavailable"`（模型加载失败，notes 说明） |
| `orientation_sampled_pages` | int | 被计入 `doc_orientation_dist` 的页数（即高置信抽样页数） |
| `table_hint` | str | 文本层字符框呈列对齐表格（≥3 行、每行 ≥3 段、≥3 个 x 列各出现在 ≥3 行）→ `"likely"`；扫描件/无文本层/prose → `"unknown"`；`"known"` 为保留枚举，本探测不输出 |
| `script_hint.cjk_ratio` | float | 汉字（常用 U+4E00–9FFF / 兼容 U+F900–FAFF + 生僻）占非空白文本层字符比例 |
| `script_hint.latin_ratio` | float | 拉丁字母占比 |
| `script_hint.rare_char_ratio` | float | 生僻汉字（CJK 扩展 A U+3400–4DBF、B–F U+20000–2FA1F、G–H U+30000–323AF）占比 |
| `script_hint.scripts` | [str] | 检出的脚本族（`han`/`latin`/`cyrillic`/`greek`/`kana`/`hangul`/`arabic`/…/`other`），无文本层为 `[]` |
| `notes` | [str] | 阈值说明、页选择、抽样说明、低置信/失败页、不支持格式等 |
| `elapsed_ms` | int | 端到端耗时（毫秒） |

**实测（`samples/probe/`，本机）**

| 输入 | 模式 | 结果要点 | elapsed_ms |
| --- | --- | --- | --- |
| `发票1.pdf`（3 页扫描件） | `--orientation auto` | `scanned=true`，text_layer 全 0；`doc_orientation_dist={"0":2,"90":0,"180":0,"270":1}`，`orientation_sampled_pages=3`，`orientation_source=PP-LCNet_x1_0_doc_ori`；`table_hint=unknown`；`script_hint.scripts=[]` | **2589** |
| `发票1.pdf` | `--orientation off` | 同上但 `orientation_source=skipped`、分布全 0 | **68** |
| `提运单1.pdf`（1 页扫描件） | `--orientation auto` | `scanned=true`；`dist={"0":1,...}`，sampled 1 | **2333** |
| `提运单1.pdf` | `--orientation off` | skipped | **60** |

- 显存：运行前后 `nvidia-smi --query-gpu=memory.used` 均为 ~7841–7843 MiB（无变化；方向分类器固定 CPU）。
- 两份样例 PDF 均为**无文本层扫描件**（pypdfium2 抽取 0 字符），故 `text_layer` 全 0、`scanned=true`、`table_hint=unknown`、`script_hint` 为空数组。文本层路径（ratio/garbled/script_hint/table_hint=likely、页选择）由单测用合成文本层 PDF（Helvetica 段落 + 3 列表格）与纯函数覆盖（`test_probe.py`）。
- 耗时构成：auto 首次调用包含 import paddle（~1.4 s）+ 方向模型加载（~0.8 s）+ 逐页渲染/分类（~0.06 s/页）；off 模式仅 pdfium 解析（毫秒级）。`--max-orient-pages 1` 可进一步降低大文档抽样成本。
- 输出文件：`samples/probe/invoice1.json`、`samples/probe/waybill1.json`、`samples/probe/invoice1_orientation_off.json`、`samples/probe/waybill1_orientation_off.json`（worktree 内；未复制到 `.orca/ir-samples`）。

### 3.13 独立 cells 模块 CLI（`cells-module/1`，item 16-A）

任何后端（如 miniCPM-OCR）都可单独调用：输入**一张页图**（通常就是 IR 的 `pages[].image`，200 DPI）+ 若干表格区域，输出单元格级 bbox/polygon/文本/同源网格 HTML。**不 import / 不加载 PaddleOCR-VL-1.8 管线**；复用 `table_worker.py`（表格识别 + 方向判定 + 去斜）、`cells.py`（逻辑网格/同源 HTML/旋转逆映射）、`cells_module.py`（schema 与校验）。

```
<venv python> -m paddleocr_ir.cells_cli --page-image <page_i.png> --manifest <manifest.json> \
    --output-dir <dir> [--json-out <path>] [--device gpu:0|cpu] [--timeout 300] [--crop-pad 8]
```

**输入 manifest.json**

```json
{
  "page": 0,
  "page_image": "page_i.png",
  "coordinate_frame": "page_image_px",
  "rotation": {"total_angle": 0, "applied": false},
  "tables": [
    {"id": "p0-t0", "bbox": [219, 1216, 1539, 1857],
     "polygon": [[219.9, 1216.4], [1538.0, 1216.9], [1539.2, 1857.0], [219.4, 1856.8]]}
  ]
}
```

- `page`：0 起 IR 页索引（默认 0）；`page_image`：相对 manifest 目录或绝对路径；可用 `--page-image` 覆盖（两者都给时 `--page-image` 优先；都没有 → 致命错误）。
- `coordinate_frame`：仅支持 `"page_image_px"`（省略视为该值；其它值致命错误）。**所有 `bbox`/`polygon` 都在传入页图的像素坐标系里**；调用方保证若页级已摆正，则传入摆正后的页图与坐标（本模块不做页级方向判定，只做表格级裁剪方向分类与 `tables[].polygon` 去斜）。
- `rotation`：可选，仅原样回显在输出 `page_rotation`（`applied=true` 表示调用方已把图和坐标对齐到摆正帧）。
- `tables[]`：`id` 必填且唯一；`bbox` = `[x0,y0,x1,y1]` 页图像素（约定：由 IR 归一化 bbox × `pages[].width/height` 得到；反向会先规整）；`polygon` 可选（≥3 点，页图像素，语义同 1.8 `block_quad`，仅用于 ≥3° 倾斜去斜；格式非法则忽略）。
- 单表 bbox 非法/越界 → 该表 `status="error"`（不致命）；manifest 结构问题（非 JSON、缺 `tables`、id 缺失/重复、`page` 非法、`coordinate_frame` 非法、缺页图）→ 致命 exit 1。

**输出 `<output-dir>/cells_result.json`（schema `cells-module/1`）**（`--json-out` 另写一份相同内容；stdout 一行 JSON 摘要）

```json
{
  "schema_version": "cells-module/1",
  "page": 0,
  "page_image": "<resolved absolute path>",
  "page_width": 1652, "page_height": 2341,
  "coordinate_frame": "page_image_px",
  "cell_bbox_source": "paddle_table_module",
  "page_rotation": {"total_angle": 0, "applied": false},
  "tables": [
    {"id": "p0-t0", "status": "ok", "error": null,
     "n_row": 6, "n_col": 7, "html": "<table>...</table>",
     "rotation_deg": 0.0, "rotation_source": null,
     "source_bbox_px": [219, 1216, 1539, 1857],
     "cells": [
       {"cell_id": "p0-t0-r0c0", "row": 0, "col": 0, "row_span": 1, "col_span": 1,
        "bbox_px": [219.6, 1222.4, 509.2, 1283.7], "bbox": [0.1329, 0.522, 0.3082, 0.5483],
        "polygon_px": [[...]], "polygon": [[...]], "text": "Marks&Numbers", "html": "Marks&amp;Numbers"}
     ]}
  ]
}
```

- `status="ok"` 时：`n_row/n_col/html` 与 `cells[]` 同源同网格（`tables[].html` 由与 cells 同一逻辑网格生成，圆括号空洞占位 `<td></td>`）；`cell_id = {table_id}-r{row}c{col}`；`bbox`/`polygon` 归一化到 `page_width/page_height`，`bbox_px`/`polygon_px` 为同一数值 × 页图宽高（2 位小数）；`rotation_deg`/`rotation_source` 记录该表的旋转矫正（0 或 90/180/270，来源 `orientation_classifier`/`multi_direction`/`block_quad` 组合），raw 记录在 `<output-dir>/raw/<table_id>/table_<table_id>.json`。
- `status="error"` 时：`error` 为非空文案，`n_row/n_col/html=null`，`cells=[]`；`source_bbox_px` 尽量保留（bbox 非法时为 null）。
- 越界校验：单元格 bbox 必须落在 `source_bbox_px` 内，容差 `max(12px, 1% × 页长边)`（与 ocr-ir/1 schema 相同）；超出则整表 `status="error"` 并写明越界像素。
- 原始 worker 产物：`<output-dir>/raw/<table_id>/{table_manifest.json, table_run_stats.json, table_<id>.json, table_crops/<id>.png}`。

**失败语义与退出码**

| 场景 | 行为 | exit |
| --- | --- | --- |
| manifest/参数/页图不可读、`coordinate_frame` 非法、缺 `page_image` | 不写结果，stderr `[cells_cli] ERROR: ...` | 1 |
| `tables: []` | 写结果（`tables: []`），不启 worker | 0 |
| 部分表成功、部分 `status=error`（bbox 越界、worker 运行错误、单表超时） | 写结果，失败表记录 error，其它表照常输出 | 0 |
| 全部表因单表错误/超时失败（非初始化失败） | 写结果，全部 `status=error` | 0 |
| **全部表**因表格识别管线无法初始化而失败（worker 进程起不来/初始化失败，无任何结果产生） | 写结果便于诊断，stderr `ERROR: table recognition pipeline could not be initialized` | 1 |

- 每张表在独立 `table_worker.py` 子进程中运行（`--timeout` 默认 300 s 为**单表**超时；进程隔离使单表崩溃/超时可被终止且不影响其它表；每表含表格管线初始化 ~7.5 s）。`--device` 透传并规范化（`gpu`→`gpu:0`）；`--crop-pad` 默认 8 px。

**实跑验证（`samples/cells_module/`，与 `ocr_ir.json` 逐格一致）**

| 输入页图 | manifest tables | 结果 | 与 `invoice1_cells_rot`/`waybill1_cells_rot` 的 `table_cells` 对比 |
| --- | --- | --- | --- |
| `invoice1 .../pages/page_0.png` | `p0-t0` | 17 cells，6×7，rotation 0°，9.5 s | **完全一致**（17/17 格：cell_id/row/col/span/bbox/polygon/text/html；n_row/n_col/html/rotation 一致） |
| `invoice1 .../pages/page_2.png` | `p2-t0` | 36 cells，**4×9**，rotation **270°**（orientation_classifier），8.5 s | **完全一致**（36/36 格） |
| `waybill1 .../pages/page_0.png` | `p0-t0` + `p0-t1` | 1 + 97 cells，rotation 0°，8.3 s + 9.8 s | **完全一致**（98/98 格） |

样例目录：`samples/cells_module/{invoice1/page_0,invoice1/page_2,waybill1/page_0}/`（`manifest.json` + `cells_result.json` + `raw/`）；共享副本 `C:\pro\src\paddleOCR\.orca\cells-module-samples\`。manifest 中 `bbox` 按约定由 IR 归一化 bbox × 页图宽高得到（与 `source_bbox_px` 相同），`polygon` 由块 polygon × 页图宽高得到。

### 3.14 Jev 区域质量分试点（item 16-B）

- **数据**：最新样例 `invoice1_cells_rot`、`waybill1_cells_rot`（`.orca/ir-samples/`）。
- **输入准备**（`paddleocr_ir/jev_prepare.py`，已执行）：
  - `samples/jev/inputs/<doc>/<block_id>.png`：按块 bbox 从 200 DPI 页图（`pages[].image`，与 IR 同帧）裁出的区域 PNG；
  - `samples/jev/inputs/<doc>/payloads.json`（`jev-payloads/1`）：`items[] = {block_id, page, type, category, text_field, candidate, candidate_chars, image_file, image_base64, region_bbox_px}`，`skipped[] = {block_id, page, type, reason}`。
  - **类别与候选**（整块完整候选，不截断/不用片段）：`table` → `category="table"`，候选 = 同源网格完整 HTML `tables[].html`（块↔表经 `tables[].block_id`）；`formula` → `category="formula"`，候选 = 完整 LaTeX `text`；其余文本类块 → `category="text"`，候选 = 完整 `text`。空文本、空表 HTML、seal/image/chart、无 bbox → 跳过并记 `reason`。
  - 实跑：`invoice1` 39 items（37 text + 2 table，9 skipped：5 空文本块 + 2 空 header + 2 seal）；`waybill1` 4 items（2 text + 2 table，0 skipped）。`--check-only` 校验通过（每请求 ≤64 条：invoice 1 批 39 条、waybill 1 批 4 条；candidate 字符总量 3802 / 5167）。
  - 说明：PaddleOCR-VL-1.8 的 `blocks[].text` 本身即整块完整文本，表格候选为与 cells 同源的完整网格 HTML，不存在短答片段，无需做“片段→完整候选”对齐。
- **打分脚本**（`paddleocr_ir/jev_score.py` + `jev_render.py`，支持三条路线 `--api`）：
  - `rm_score`（默认）：`POST http://127.0.0.1:8030/v1/rm/score`（`--url` 或 env `JEV_URL` 覆盖；`{"input_form":"ternary","items":[{case_id,image(无 data: 前缀),ocr_text,category}]}`，≤64 条/请求自动分批），字段以 miniCPM-OCR 仓库 `docs/minicpm_ocr_jev_docker_api_zh.md` 为准；
  - `openai_chat`：`POST <--openai-url | $JEV_OPENAI_URL | $JEV_BASE_URL + /chat/completions>`，body 含 `model`（`--model`/`$JEV_MODEL`/`MiniCPM-OCR-Jev`）、`messages`（data URI 图片 + 文本）与顶层 `minicpm_ocr_jev={"mode":"score","threshold":0.5,"items":[...]}`，`stream=false`；解析 `choices[0].message.content` 的 JSON；
  - `systemone`（别名 `llama_cpp`，llama.cpp GGUF Jev）：`llama-server -m MiniCPM-OCR-Jev-Q4_K_M.gguf --mmproj mmproj-model-f16.gguf -c 8192 --port 18499`；`POST ${JEV_SYSTEMONE_URL:-http://127.0.0.1:18499/v1/systemone}`（`--url` 可给基址，自动补 `/v1/systemone`），body `{"state": <完整候选文本>, "files": ["data:image/png;base64,<原图裁剪>", "data:image/png;base64,<候选文本渲染图>"], "questions": {"consistency": {"type": "choice", "criteria": {"0": null, "1": null}}}}`；分数取 `answers.consistency.probabilities["1"]`（>0 且 ≤1 记为 scored，0.0 视为失败）。**图像顺序固定为原图在前、渲染图在后**（`render_env.image_order`，单测断言）。候选渲染图由 `jev_render.py` 生成：`--render auto`（默认）**仅当** `tracecell.render` 可导入且 Playwright 可用时才用 TraceCell（`--tracecell-src`/`TRACECELL_SRC` 或已装 `tracecell[render]`；Chromium 同官方 `render_label.py` 参数 18px/行高 2.0/官方字体栈/白边裁 16px），否则用 jev_render 的 PIL 回退（同几何参数、本地 CJK 字体如 Microsoft YaHei；绝对分偏移、排序稳定；避免 TraceCell 自带 PIL 在 Windows 落到无中文的 Pillow 内置字体）；`--render tracecell` 可强制 TraceCell、`--render pil` 强制 PIL；**formula/table 候选按纯文本渲染（官方 KaTeX/HTML 表格渲染未实现）→ 条目 `render_degraded=true`，仅相对参考**（`summary.note` 注明）。`--jobs`（默认 4）并发、逐条落盘、断点续跑（已有 scored 的 block 跳过；`--no-resume` 关闭）；请求超时默认 600 s；
  - **只认 `verdict == "scored"` 的 `prob_yes`**（systemone 以合法概率为 scored）；非 scored 或 `0.0`/`-1.0`/越界 → 丢弃并记入 `failed[]`；**仅相对排序**：不做绝对阈值判定（官方样例中正确表格转写也可能 ~0.04 分），输出 `summary.note` 明示；
  - 输出 `jev-scores/1`：`scores[]` 含 `block_id, category, candidate_digest{chars,sha256_12,preview}, candidate_chars, region_score, verdict, model`（systemone 另含 `render_backend, render_degraded`）；顶层含 `model, api_mode, endpoint, render_env, batches, summary{total_items,scored,failed,by_category,note}, failed[]`。`rm_score/openai_chat` 的 `render_env` 为 `GET <base>/healthz` 快照（render/scorer/backend/settings）；`systemone` 的 `render_env` 含 `health(/health)`、`models(/v1/models)`、`render_backend`、`render_params`、`image_order`、`degraded_categories`；
  - `--check-only` 离线校验并打印计划（systemone 计划含 `render_backend/degraded_items/jobs/image_order`）；`--check-service` 探测健康端点（rm_score: `/healthz`；systemone: `/health` + `/v1/models`，若加载的模型 id 不含 `jev` 则 ok=false + warning，提示该 llama-server 不是 Jev decision model）；服务不可达 → exit 1 + 指引。链路可用 TraceCell `scripts/verify_against_official.py`（`references/jev_official/` 三组官方样例）验证请求格式/图像顺序/取分。
- **相对排序粗检**（`paddleocr_ir/jev_rank.py`，有分数后运行）：`python -m paddleocr_ir.jev_rank --scores <jev-scores json> --paddle-ir <ocr_ir.json> --reference <MinerU ocr_ir.json 或 document_blocks.json> --out <json>` — 按页 + bbox IoU 配对，文本相似度（去标签归一化 + SequenceMatcher）vs `region_score` 的 Spearman；`note` 声明仅初步观察、不标定阈值。
- **当前结果（2026-12-31 实测）**：Jev decision model 服务在 `http://127.0.0.1:18599`（`C:/models/minicpm-ocr/jev/MiniCPM-OCR-Jev-Q8_0.gguf` + mmproj，Vulkan，-ngl 99，ctx 32768；18499 仍是 MiniCPM-OCR-1.0 VLM 返回 501，8030 Docker 不可达）。用 `--api systemone --url http://127.0.0.1:18599 --tracecell-src C:\pro\src\traceCell\TraceCell --render auto --jobs 4 --timeout 600` 实跑：
  - 渲染：Playwright/Chromium 不可用（`playwright_available=false`，TraceCell 源码可导入但无 Chromium）→ `render_backend="pil_fallback"`（jev_render PIL，Microsoft YaHei，官方几何参数）；`render_env` 记录 `playwright_available/tracecell_importable/render_note/render_params`；table/formula 候选 `render_degraded=true`（纯文本渲染，仅相对参考）。
  - **invoice1：39/39 scored、0 failed（2.96 s）**；region_score min 0.0000 / median 0.9568 / max 0.9974（text 37：median 0.9643；table 2：0.0018 / 0.0036 降级）；**waybill1：4/4 scored、0 failed（1.43 s）**；min 0.0000 / median 0.0192 / max 0.9750（text 2：0.0381 / 0.9750；table 2：0.0000 / 0.0004 降级）。model = `C:/models/minicpm-ocr/jev/MiniCPM-OCR-Jev-Q8_0.gguf`。
  - 低分 text 块观察（发票）：多为 candidate 与裁剪区域不一致而非乱码——① 1.8 块内容跨多行但 bbox 只框首行（p0-b11 0.0000、p1-b17 0.0002、p1-b11 0.0004，MinerU 参考也只有首行）；② 真实错字（p1-b15 0.031、p1-b16 0.014、p1-b19 0.084、p1-b20 0.014）；③ 裁剪过紧截字（waybill p0-b3 0.038，与 MinerU 相似度 0.957 但 27px 裁剪切掉字形上下沿）；④ 多列线性化（p1-b2 0.315，与 MinerU 相似度 0.995，但 "Remit To" 两列被拼成一行渲染）。
  - 相对排序粗检（`jev_rank.py`，参考 = MinerU basic IR `customMineru/.orca/workbench/20261231-215341-9bac60`（发票）、`20261231-221115-de13fc`（运单））：invoice n_pairs 36（3 个未配对：p0-b10/p2-b1/p2-b7），Spearman all **0.6366** / text **0.5624**（table n=2 相似度同为 0 无法算）；与 MinerU 文本相似度 ≥0.95 的 26 对中 25 对 text 分数 ≥0.86（median 0.972，例外 p1-b2）。waybill n_pairs 3（p0-b1 小表 MinerU 并入大表未配对），Spearman all 0.5 / text -1.0（n=2：p0-b3 剪辑分低；p0-b0 0.975 对 MinerU 参考 `')'`（参考文本缺失）相似度 0.05——Jev 与 Paddle 一致、与参考相反）。样本小，仅初步观察：Jev 同时惩罚区域图像与候选（含渲染/布局）不一致，不等价于纯文本准确率，不标定阈值。
  - 产物：`samples/jev/scores_paddleocr_vl_invoice1.json`、`scores_paddleocr_vl_waybill1.json`、`rank_check_invoice1.json`、`rank_check_waybill1.json`（已复制到 `C:\pro\src\paddleOCR\.orca\jev-samples\`，含 inputs 与 README）。

- **官方 SDK 打分服务 18500（`--api rm_score --url http://127.0.0.1:18500`，2026-12-31 追加）**：18500 是 FastAPI SDK 服务（`/healthz`: `render.pipeline=v8.5`、`katex=0.16.47`、`template_md5=9aab68e8…`、`served_model=…MiniCPM-OCR-Jev-Q8_0.gguf`），与 8030 Docker 同为扁平 `/v1/rm/score` 契约（OpenAPI `ScoreRequest/ScoreItem`；`image` base64 无前缀；响应 `results[].{case_id,category,verdict,prob_yes,prob_no,detail}`；verdict 实测小写 `scored`/`precheck_reject`/`encode_error`/`render_error`；服务端内部按 16 条分批但单请求可接受 >16 条）。既有 `--api rm_score --url 18500` 直接可用；加固了 verdict 大小写不敏感、`score` 字段回退与 SDK `/healthz` 字段记录（`served_model/prompt_selfcheck/threshold_default`）。实测（同源网格 HTML 候选，`scores_paddleocr_vl_*_sdk18500.json`）：invoice 39/39 scored（9.0 s；text mean 0.7578/median 0.9642；table 0.00196/0.01230）、waybill 4/4 scored（2.37 s；text 0.0418/0.9710；table 0.000008/0.000408）；与 18599/PIL 对比 text 几乎一致（Δ 多 <0.02，max −0.061/+0.037），低分 text 块不变（p0-b11 0.0000、p1-b17 0.0002、p1-b11 0.0003、p1-b16 0.0134、p1-b20 0.0101、p1-b15 0.0139、p1-b19 0.1206、p1-b2 0.3318）→ PIL 渲染不是低分主因。**与 miniCPM 报告自洽**：他们 table mean 0.390/0.0009 来自 **1.8 VLM HTML `tables[].html_vl18`** 候选（`--table-html vl18`：invoice `p0-t0` 0.01007、`p2-t0` 0.76921 → mean 0.3896；waybill 0.00149/0.00029 → mean 0.00089）；同源网格 HTML 下 table 仍近 0（复杂表 p0-t0 6×7 合并单元格 + p2-t0 OCR 错字），18500 只在候选 HTML 质量好时（p2-t0 旋转表）显著提升。rank_check（18500 分数 vs MinerU 参考）：invoice all 0.6128/text 0.5359（36 对）；waybill all 0.5/text -1.0（3 对）；vl18 候选版 invoice all 0.5961。产物：`samples/jev/scores_paddleocr_vl_{invoice1,waybill1}_sdk18500.json`、`..._sdk18500_html_vl18.json`、`rank_check_*_sdk18500*.json`、`inputs_vl18/`（均已复制到 `.orca/jev-samples/`）。

### 3.15 `blocks[].geometry_flags`（item 19）

1.8 上游 `parsing_res_list` 有 text 块的 `block_bbox` 只框首行、但 `block_content` 跨多行（如发票 p0-b11 高 30px 两行、p1-b11 高 28px 四行、p1-b17 高 30px 两行）。按与 MinerU 侧约定，适配器**只打标记、不改 bbox/polygon**（不伪造坐标）。

- 字段：`blocks[].geometry_flags` —— 字符串数组（可选扩展）。新产物每个块都输出（无标记为 `[]`）；`schema.validate_ir` 接受缺失或 `null`（旧 IR 兼容）。
- 允许枚举（`mapping.ALLOWED_GEOMETRY_FLAGS`，可扩展）：`"bbox_shorter_than_content"`。校验：必须为字符串数组、元素属于枚举、不得重复；非法值报错。
- 启发式（只在 `blocks[].type == "text"` 或 `source_label` 属于文本类 `text/vertical_text/content/abstract/algorithm/reference/reference_content/aside_text` 时计算；`formula`/`table`/`image`/`seal`/`chart`/`header`/`footer`/`doc_title`/`paragraph_title` 等一律不打）：
  1. `text` 按 `\n` 切分的**非空行数 ≥ 2**，且
  2. 像素 bbox 高度 `h = source_bbox_px[3] - source_bbox_px[1]`（200 DPI 帧）满足
     **`h < 45`**（`mapping.GEOMETRY_BBOX_SHORT_HEIGHT_PX = 45.0`）**或**
     **`h < 页内块高中位数 × 1.3`**（`GEOMETRY_BBOX_MEDIAN_RATIO = 1.3`；中位数取同页所有带 `source_bbox_px` 的块的高度中位数：偶数个取中间两数平均）。
  → 追加 `"bbox_shorter_than_content"`。无 bbox、空文本、单行不标。
- 实测（重跑后 `invoice1_cells_rot` / `waybill1_cells_rot`）：
  - invoice1：**3 个** —— `p0-b11`（2 行，h=30，页 0 中位 37）、`p1-b11`（4 行，h=28，页 1 中位 34）、`p1-b17`（2 行，h=30，页 1 中位 34）；页 2 中位 545、无多行 text 块 → 0。
  - waybill1：**0 个**（无多行 text 块；页 0 中位 69.5）。
  - 其余块 `geometry_flags=[]`；`blocks` 的 `bbox`/`polygon`/`text` 等与重跑前完全一致，`tables`/`table_cells`（53 / 98 格）完全一致，`p2-t0` 仍 4×9 / rotation 270°。
- `--from-raw` 从 `raw/` 重建时按同一启发式重新生成，重建结果与原 `ocr_ir.json` 完全一致（单测覆盖）。
- 限制：这是**标记启发式**，不改坐标、不做行级 bbox 拆分（根治需行级定位，如 PP-StructureV3 文本行/或从 page 画线重建行框）；阈值针对 200 DPI 页图；`h` 用外接矩形高度，旋转/倾斜框不适用（仅按轴对齐 bbox 高度计）；中位数包含非文本块（按同页全部块计，如发票页 2 的大表会抬高该页中位数）。MinerU 侧当前 `ocr_ir.py::validate_ir` 尚未登记该字段（按其现有实现不拒绝未知字段，0 error；若后续加严格字段白名单需登记 `geometry_flags` 枚举 `bbox_shorter_than_content`）。

### 3.16 issue #8 能力补齐（item 28，2027-01-01）

**A1 语种 `language`（58 码，所有 profile 一致）**：`zh, zh-Hant, en, ja`（PP-OCRv6 核心 4 语）+ 46 拉丁语系 `fr, de, it, es, pt, nl, pl, ro, cs, sv, no, da, fi, hu, tr, vi, id, ms, az, af, bs, hr, cy, et, ga, is, ku, lt, lv, mt, mi, oc, sk, sl, sq, sw, tl, uz, la, sr-Latn, ca, eu, gl, lb, rm, qu`（`docs/version3.x/algorithm/PP-OCRv6/PP-OCRv6.md §四`；代码 `paddleocr/_utils/langs.py LATIN_LANGS - {"pi"}` + `_PPOCRV6_LANGS`；表格单元格 OCR 默认 PP-OCRv6）+ 8 少数民族文字 `bo, mn-Mong, ug, kk, ii, ko, za, bca`（`PaddleOCR-VL-1.8.md` CMLOCRBench：藏文、传统蒙古文、维吾尔语、哈萨克语、凉山规范彝文、朝鲜语、壮语、白语；`bca`=Central Bai）。1.8 文档另称 MDPBench 17 语种（文档未逐一列名，不臆造列表）。

**A2 公式 `formula=true`**：用 docs 示例图 `case_formula.jpg`（`samples/item28_assets/`，含 5 行超几何函数公式）实测 1.8：11 blocks，其中 **5 个 `formula`（source_label=`display_formula`）** 输出 LaTeX（如 `$$ F_{J}(x;\nu):=x_{0}^{\frac{(n-1)d}{2}-|\nu|}\prod_{i\in J}\left(\frac{x_{i}}{x_{0}}\right)^{\frac{d}{2}-\nu_{i}}\cdots $$`）。label 映射已含 `formula/display_formula/inline_formula/formula_number→formula`（本次只观测到 display_formula）。样例 `samples/item28/formula/`（native，16.6 s，predict 11.2 s）。

**A3 chart/seal 默认开启**（`--no-chart` / `--no-seal` 可关；`--chart/--seal` 保留兼容）：
- seal：发票1 默认运行 p1-b22、p2-b6（doc-orient 后 p2-b3）印章块文本非空（如 `广州欧华国际货运代理有限公司成都分公司\n业务专用章`）；`--no-seal` 时全文空、`status="skipped_seal"`、`capabilities.seal=false`。样例见 `samples/ir/invoice1_cells_rot/` 与 trial `samples/perf_poc/item28_try_p2_noseal/`。
- chart：`chart_parsing_02.png`（docs `chart_parsing` 示例图，`samples/item28_assets/`）默认运行 chart 块输出 markdown 表格文本（`年份 | 数值 (深色部分) | 数值 (浅色部分)\n2018 | 9.87 | 104.22 ...`），markdown 中为 `<table>`；`--no-chart` 时 `status="skipped"`、text 空、`chart_to_table=false`。样例 `samples/item28/chart/`、`samples/item28/chart_off/`。
- `chart_seal_default_image` 语义：`= (not chart_enabled and not seal_enabled)` —— true 表示本次 chart/seal 仅裁图不识别；默认全开后为 **false**（与 miniCPM 一致）。**建议 MinerU/KunOCR 侧**：按「是否默认只出图」更新文案/徽标；若仍按旧语义（默认 true）展示需改为 false。
- 影响：vl_gguf warm 发票 10.09 s（item 26 10.11 s，seal 识别未显著增加；page1 1.23 s）、峰 8.18–8.25 GB；native 发票 34.8 s（item 26 34.5 s）。开启后 seal 文本进入 IR 与 markdown；chart 仅在含 chart 块时触发 Chart Recognition prompt。

**A4 页级方向矫正 `--doc-orientation auto|off`（默认 auto；`rotation_auto=true`）**：`PaddleOCRVL(use_doc_orientation_classify=True, use_doc_unwarping=False)`（`PP-LCNet_x1_0_doc_ori`，未启用 UVDoc 去畸变）。Paddle 在旋转后图像上做版面/VLM，`runner.map_doc_preprocessor_result` 把 `parsing_res_list` 的 `block_bbox/block_quad/block_polygon_points`、`layout_det_res.boxes` 的 `coordinate/quad` 逆映射回原页像素帧：`90°:(x,y)→(W−y,x)`、`180°:(x,y)→(W−x,H−y)`、`270°:(x,y)→(y,H−x)`（由 `cv2.getRotationMatrix2D` 仿射逆推，单测用真实 p2 向量校验：processed `[190,521,2077,733]` → original `[521,278,733,2165]` = 归一化 `[0.315375,0.118047,0.443705,0.919321]`）；`raw/p{i}_res.json` 恢复 `width/height` 为原页尺寸并记录 `doc_preprocessor_res.{angle,processed_width,processed_height,mapped_to_original}`；`stats.doc_orientation.pages[]` 记每页角度。发票实测角度 `[0, 0, 270]`。
- 与表格级矫正不冲突：p2 表块 bbox 映射回原页为竖向区域 → 从原页裁剪后在 table worker 中仍被 `PP-LCNet_x1_0_doc_ori` 判为 **270°** 并转正；`tables[].rotation_deg=270°`、网格 `4×9`、`table_cells` 53→53 文本/HTML 全同；p2 cell bbox 因旋转重采样偏移 ≤0.0011（≈2.5 px），p0 完全一致。
- 版面变化（如实）：p2 在转正页面上 1.8 输出 4 块（`doc_title` 合并原 3 个 text 块，原 p2-b7 `业务专用章` 并入 seal 块），发票总 blocks 48→**44**；`--doc-orientation off` 恢复原 8 块布局（`rotation_auto=false`，无 `doc_preprocessor_res`）。p0/p1 angle=0，输出与之前一致（seal 文本除外）。

**A5 `native_text_layer=false`**：适配器所有档不产出原生文本层（VLM 识别）；平台 `text_layer` 档的 `native_text_layer=true` 属 KunOCR 侧，两边口径一致。

**B1 块/页 `status`（`region_status=true`）**：`blocks[].status ∈ ok|failed|skipped_no_vlm|skipped_seal|skipped`（缺省=ok）；`pages[].status ∈ ok|partial_failed|failed`。映射：seal 块 `--no-seal`→`skipped_seal`，chart 块 `--no-chart`→`skipped`，`image/header_image/footer_image`→`skipped_no_vlm`，其余（text/title/table/formula/footnote/…）→`ok`。**近似说明**：1.8 是整页流程、无逐块重试/失败，适配器**不会伪造 `failed`**（仅枚举保留；若未来有 failed 则页按 partial_failed/failed 聚合）；`doc.status_counts` 汇总本次计数。发票默认：`ok 42, skipped_no_vlm 2`（p0-b0/p1-b0 header_image）；`--no-seal --pages 3`：`ok 3, skipped_seal 1`。

**B2 单元格置信度**：`table_cells[].confidence`（0–1 float 或 null）+ `table_cells[].confidence_source`（`"ppocrv6_rec"` / `"ppocrv4_rec"`，取自本次 `--ocr-engine`）。口径：该单元格归属的 OCR 文本框（`table_ocr_pred.rec_scores`，归属规则同文本，重叠 ≥0.5）的分数**均值**；空文本、无归属框或分数缺失/非法 → `confidence=null` 且 `confidence_source=null`。`blocks[].confidence` 不变（版面分）。发票 36/53 非空格有分（0.9928–1.0，17 个空占位 null）；运单 51/98 有分（0.4069–1.0）；`confidence_source="ppocrv6_rec"`。**待 MinerU 登记**：`table_cells[].confidence`、`table_cells[].confidence_source`（KunOCR 当前 `validate_ir` 已接受，0 error）。

**B3 KIE**：`kie=false`（保持）。PaddleOCR 3.8 `PP-ChatOCRv4` 需要 LLM（`LLM_Chat` 默认 ernie/qianfan，`MLLM_Chat` 默认 PP-DocBee）；item 31 已用本机 8080 的 qwen2.5-14b（OpenAI 兼容）做组件级实测，见 3.18：KIE 推荐归平台提示词模式，adapter 不加 `--kie`、`kie` 保持 false。

**B4 Jev region_score**：适配器**不内联** Jev，`capabilities.region_score="none"`、不输出 `blocks[].region_score*`；建议由平台侧/sidecar 调用 `paddleocr_ir.jev_prepare + jev_score + jev_rank`（或 miniCPM Jev 18599/18500）后写入 `region_score/region_score_source="minicpm-ocr-jev"/region_score_category/region_score_verdict` 并把 capabilities 置 `independent`（只认 `scored`，非 scored 不给分；table 分只作弱证据、不设阈值）。不加 `--jev-url`：避免把 10 s 档拖成 Jev 轮询、且 Jev 服务归属 miniCPM/平台。

**B5 streaming**：保持 `streaming=false`；阶段进度事件需平台事件通道、收益低，本次不做。

**字段口径（需 MinerU 登记/确认）**：`capabilities` 新键（`block_polygon, region_status, region_score, streaming, kie, rotation_auto, native_text_layer, language, chart_to_table, seal, formula`）、`chart_seal_default_image` 语义、`blocks[].status`、`pages[].status`、`table_cells[].confidence`、`table_cells[].confidence_source`、`doc.status_counts`（可选）。KunOCR 现有 `workbench/core/ocr_ir.py::validate_ir` 对上述样例均返回 **0 error**。

### 3.17 `structure` 子档 POC（PP-StructureV3 无 VLM，item 29，2027-01-01）

开关：`--pipeline structure`（默认仍 `v1.8`，现有 1.8 路径不变）。不 import/不初始化 `PaddleOCRVL`；直接调用 PaddleOCR 3.8 `PPStructureV3` 产出同契约 `ocr-ir/1`（`ocr_ir.json`/`markdown.md`/`pages/`/`raw/`/`block_images/`；不写 `postprocess_markdown.md`，`doc.postprocess_markdown=null`）。

**最小配置**（`structure_runner._create_structure_pipeline`）：
`PPStructureV3(use_doc_orientation_classify=<--doc-orientation auto>, use_doc_unwarping=False, use_textline_orientation=False, use_seal_recognition=False, use_chart_recognition=False, use_formula_recognition=False, use_table_recognition=True, use_region_detection=False, text_detection_model_name=<PP-OCRv6_medium_det|PP-OCRv4_server_det>, text_recognition_model_name=<PP-OCRv6_medium_rec|PP-OCRv4_server_rec_doc>, device=<--device>, engine=<--engine>)`。
- 加载模型：`PP-DocLayout_plus-L`（版面）、`PP-OCRv6_medium_det/rec`（页面 OCR + 表格 OCR；`--ocr-engine ppocrv4` 换 `PP-OCRv4_server_det/rec_doc`）、`PP-LCNet_x1_0_table_cls`、`SLANeXt_wired` + `SLANet_plus`（表格结构，产 `pred_html`）、`RT-DETR-L_wired/wireless_table_cell_det`（单元格）、`PP-LCNet_x1_0_doc_ori`（页级方向）。
- **formula 关闭**：本机 `PP-FormulaNet_plus-L` 的 UniMERNet 解码器需要 `tokenizers.Tokenizer.from_buffer`，已装 tokenizers 无该方法，`use_formula_recognition=True` 初始化直接 `AttributeError` → 关掉并如实 `formula=false`（未装/升级包）。chart/seal 关闭（POC 不需要 extra 模型）；region detection 关闭（不下载 PP-DocBlockLayout）。
- 页面坐标：与 v1.8 同样的页级方向矫正——`--doc-orientation auto`（默认）时 PP-StructureV3 DocPreprocessor 旋转页面，`runner.map_doc_preprocessor_result`（已扩展）把 `parsing_res_list`、`layout_det_res`、`overall_ocr_res`、`table_res_list`（cell_box_list/rec_boxes/rec_polys）全部逆映射回原页帧并恢复 `width/height`、记录 `doc_preprocessor_res.{angle,processed_width,processed_height,mapped_to_original}`；`rotation_auto=true`（off 时 false）。
- 表格：`tables[].html` = 由 PP-StructureV3 的 `table_res_list`（cell_box_list + table_ocr_pred，已映射回页坐标）经 `cells.py` 重建的**同源逻辑网格 HTML**；PP-StructureV3 自带（SLANeXt/SLANet_plus 结构模型）HTML 保留在 `tables[].html_vl18`（回退/对照，不参与 cells 一致性）。页级旋转时网格在转正（processed）帧构建后逆映射回原页（`rotation_deg`/`rotation_source="doc_orientation"`，p2 仍 4×9/270°）。`cells_source="pp_structurev3_table"`；`table_cells[].confidence/confidence_source` 同 v1.8 口径（`ppocrv6_rec`/`ppocrv4_rec`）。`--no-cells` 时跳过 cells，`tables[].html=html_vl18`（PP-StructureV3 原生 HTML）、`cell_bbox=false`。
- 块：`parsing_res_list` 直接映射（label→公共 type、text=block_content、order=block_order 缺省按数组序）；`layout_det_res` 打分 → `blocks[].confidence`（`confidence="layout_only"`）；**无 quad** → `polygon=false, block_polygon=false`，块/单元格 polygon 均为 null（不编造）。`blocks[].status`/`pages[].status` 同 v1.8 近似（image/chart/seal 不送识别：image→`skipped_no_vlm`、seal→`skipped_seal`、chart→`skipped`）。
- `backend={"id":"paddleocr_vl","profile":"structure","engine":...,"device":...,"vl_backend":"none","version":"paddleocr 3.8.0","models":{layout,text_detection,text_recognition,table_classification,table_structure,table_cells_detection}}`；`multi_page_postprocess=[]`（无跨页后处理）；`chart_seal_default_image=true`；`chart_to_table/seal/formula=false`；`region_status=true`、`region_score="none"`、`streaming=false`、`kie=false`、`native_text_layer=false`、`rotation_auto=<auto>`；`language`=PP-OCRv6 50 码（`ppocrv4` 时 `["zh","en"]`）。
- `--from-raw` 支持：`raw/meta.json` + `raw/p*_res.json` + `raw/table_*.json` 可精确重建（实测 rebuild 与原始 `ocr_ir.json` blocks/tables/cells/capabilities/backend 全等）。

**实测（2027-01-01，默认 `--ocr-engine ppocrv6`、`--doc-orientation auto`；GPU 时机器上另有空闲 llama 18610 + 常驻表 worker 18621 + 桌面，整卡基线约 8.0–8.2 GB）**：

| 文档/设备 | 总耗时 | init（含 import+模型加载） | render | predict（逐页） | 整卡峰值 | blocks | tables / cells | 方向角 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 发票1 GPU `gpu:0` | **12.59 s** | 8.91 s | 0.18 s | 3.28 s（2.61/0.36/0.32） | 13.61 GB（含 ~8.1 GB 空闲服务/桌面；结构档增量 ~5.5 GB） | 27 | 2 / **44**（p0 6×8=17、p2 **4×9=27**，rot 270） | [0,0,270] |
| 发票1 CPU `cpu` | **24.95 s** | 7.20 s | 0.23 s | 17.09 s（8.40/3.48/5.22） | —（CPU 不占显存；采样 8.4 GB 为既有 GPU 服务） | 27 | 2 / 44 | [0,0,270] |
| 提运单1 GPU | **12.72 s** | 9.11 s | 0.14 s | 3.34 s | 12.13 GB（含 ~8.1 GB 空闲服务/桌面） | 2 | 1 / **99**（37×19） | [0] |
| 提运单1 CPU | **18.84 s** | 7.12 s | 0.09 s | 11.34 s | — | 2 | 1 / **92**（34×19；CPU/GPU 单元格检测结果不同） | [0] |
| 对照 v1.8 native（item 28 默认） | 34.81 / 61.99 s | 5.4 / 5.0 | — | 20.3 / 47.8 | 18.0 / 18.9 GB（含空闲服务） | 44 / 4 | 2/53、2/98 | [0,0,270]/[0] |
| 对照 v1.8 vl_gguf warm（item 28） | 10.09 / 13.14 s | 4.7 / 4.7 | — | 4.2 / 6.6 | 8.18 / 8.18 GB（含 llama+worker+桌面） | 44 / 4 | 2/53、2/98 | [0,0,270]/[0] |

- 校验：4 份 structure IR（发票/运单 × GPU/CPU）在本仓 `schema.validate_ir` 与 KunOCR `workbench/core/ocr_ir.py::validate_ir` 均 **0 error**。
- 与 v1.8 粗对比（无金标，只比结构/文本相似度，**不宣称谁更准**；`samples/structure_poc/compare_v18.json`）：
  - 发票：blocks 27 vs 44（结构档版面更粗：无 `doc_title`（用 `paragraph_title`），p1 10 vs 23 块）；同页 IoU≥0.3 的文本类块 20 对，文本平均相似 **0.8297**；tables 2/2（p0 6×8 vs 6×7，p2 4×9 同）；cells 44 vs 53（非空 37 vs 36），空间 IoU≥0.3 匹配 42 对，cell 文本平均相似 **0.8347**（median 1.0，非空完全相等 25）；markdown 长度 3805 vs 11557（结构档 markdown 更短、表格以 HTML 输出）。
  - 运单：blocks 2（1 table + 1 text）vs 4（表头/两表/脚注）；同页匹配 1 对文本 相似 0.8758；tables 1（37×19，99 格）vs 2（1×1 + 36×19，98 格）；空间匹配 98 对 cell，文本平均相似 **0.9437**（median 1.0，非空完全相等 23）；markdown 3687 vs 687（结构档把整页表单拆成一张大表 + 文本更完整）。
  - 大字文本样本：发票标题/公司名/日期等在结构档 p0-b1..b7 均正确识别（如 `ARLANXEO Emulsion Rubber France S.A.S`、`Proforma InvoiceNo.4200027963Date 12/03/2026`），但分行/合并粒度与 v1.8 不同（如 p1 结构档把印章与文本分开、没有 doc_title）；运单结构档整页作为 1 张表 + 1 段文本。
- `--ocr-engine ppocrv4` 也实测可用（发票 p0：`PP-OCRv4_server_det/rec_doc`、`confidence_source="ppocrv4_rec"`、`language=["zh","en"]`；模型更大，整卡峰值 16.7 GB）。
- 结论：**适合作为无 VLM / CPU 可用 / 冷启动快档**——无需 llama-server/0.9B VLM 与表格 worker，CPU 24.9 s（发票）/18.8 s（运单）、GPU 冷启动 12.6/12.7 s（发票相比 v1.8 native 提速 2.8×、运单 4.9×；GPU 冷启动与 v1.8 vl_gguf warm 10.1/13.1 s 接近，但无需常驻 VLM 服务、显存增量更小）；代价是块粒度更粗、无 polygon、无公式/图表/印章识别、无跨页后处理、cells 网格与 v1.8 不同（p0 6×8 vs 6×7、运单 37×19 vs 36×19），文本与 v1.8 粗相似 ~0.83–0.94。建议作为 KunOCR `reserved_profiles["structure"]` 的独立档位暴露（`profile="structure"`），默认仍 v1.8；若要提升，可后续做常驻 structure worker（init 7–9 s 是当前 GPU 冷启动主要开销）。

### 3.18 PP-ChatOCRv4 KIE 可行性评估（item 31，2027-01-01）

**源码结论**（`paddleocr/_pipelines/pp_chatocrv4_doc.py`、`paddlex/inference/pipelines/pp_chatocr/pipeline_v4.py`、`PP-ChatOCRv4-doc.yaml`、`components/chat_server/openai_bot_chat.py`、`components/prompt_engineering/generate_kie_prompt.py`、`components/retriever/*`）：
- `PPChatOCRv4Doc` 由 `visual_predict`（内部是 LayoutParser：RT-DETR-H_layout_3cls 版面 + PP-OCRv4_server_det/rec_doc + SLANet_plus 表结构 + seal OCR；`use_formula_recognition=False`）→ `build_vector`（可选）→ `mllm_pred`（可选）→ `chat(key_list, visual_info, ...)` 组成；`predict()` 直接报错，必须按顺序调。
- LLM：`SubModules.LLM_Chat` / `chat(chat_bot_config=...)` 走 `OpenAIBotChat`（`api_type="openai"`，需 `model_name`、`base_url`、`api_key`；`openai` 包已装 3.77.0；`end_point` 支持 `chat_completion`（默认）或 `completion`）；`temperature=0.001`、`top_p=0.001`。**支持本地 OpenAI 兼容 LLM**（docs 2.2 示例即 `api_type: openai` + `base_url`）。
- MLLM：`MLLM_Chat`（默认 PP-DocBee2@`http://127.0.0.1:8080/v1/chat/completions`）**不是必需**：`chat()` 只在 `use_mllm_predict=True 且 mllm_predict_info 非空 且 strategy!="llm_only"` 时做 LLM/MLLM 融合；不调用 `mllm_pred` / `use_mllm_predict=False` 时纯 LLM 结果直接返回。`mllm_pred` 还限制 PDF 不支持。
- Retriever：`LLM_Retriever` 默认 qianfan `embedding-v1`（需 qianfan/langchain + 云端 key）；`chat(use_vector_retrieval=False)`（或 `vector_info=None`）时走全量文本拼接分支，不调用 retriever。但 `PP_ChatOCRv4_Pipeline.__init__(initial_predictor=True)` 会无条件 `inintial_retriever_predictor`（默认 qianfan → 需 qianfan/langchain）。
- **本机依赖现状**：`paddlex[ie]` extra **未安装**——缺 `langchain`、`langchain-core`、`langchain-community`、`langchain-openai`、`langchain-text-splitters`、`qianfan`（`openai`、`ftfy`、`imagesize`、`lxml`、`openpyxl`、`premailer`、`shapely`、`scipy`、`sklearn`、`tokenizers`、`opencv-contrib-python` 已在）；`PP_ChatOCRv4_Pipeline` 被 `@pipeline_requires_extra("ie")` 拦截，`PPChatOCRv4Doc()` 直接 `RuntimeError: A dependency error occurred during pipeline creation`。需 `pip install "paddlex[ie]"` 才能用官方管线类（本次未装，避免改共享 venv）。
- 输入/输出：`visual_info` 可直接由外部构造（`decode_visual_result` 的形状：`normal_text_dict`（`words in <label>: content`，跳过 table/formula）、`table_html_list`、`table_text_list`、`table_nei_text_list`）；`chat()` 返回 `{"chat_res": {key: value}}`；文本 stage 用 `text_kie_prompt_v2`（全量 OCR 文本 + key 列表），表格 stage 用 `table_kie_prompt_v2`（每个 table HTML，仅当 `len(html) <= min_characters-500`，默认 min_characters=3500），已找到的 key 从后续 stage 移除；值为 `"大模型调用失败"/"未知"/"未找到关键信息"/"None"/""` 视为失败不写入（**缺失 key 不出现在 chat_res 中**，无 null 占位）；解析用 `OpenAIBotChat.fix_llm_result_format`（去 ```json 围栏/取首个 `{}`，失败走正则兜底）。

**最小 POC（已提交，不接主 CLI）**：`paddleocr_ir/kie_poc.py` 复用 PaddleX 自己的 `OpenAIBotChat` + `GenerateKIEPrompt`（`text_kie_prompt_v2`/`table_kie_prompt_v2`，与 `PP_ChatOCRv4_Pipeline.chat` 同一套 prompt/合并逻辑），输入改为现成 `ocr_ir.json`（`build_visual_info_from_ir` 等价 `decode_visual_result`；文本跳过 table/formula 块并拼接同 label 文本；表格用 `tables[].html` 或 `html_vl18` + cells 文本；`table_nei_text_list` 为空）。因此**不需要 `paddlex[ie]`、不需要 PP-DocBee、不需要 retriever、不需要额外版面/OCR 模型**，只依赖已装的 `openai`。命令：

```bat
%PY% -m paddleocr_ir.kie_poc --list-models --base-url http://127.0.0.1:8080/v1
%PY% -m paddleocr_ir.kie_poc --ir samples/ir/invoice1_cells_rot/ocr_ir.json ^
  --keys "发票号码,开票日期,价税合计" --base-url http://127.0.0.1:8080/v1 ^
  --model qwen2.5-14b-instruct --out samples/kie_poc/invoice1_basic.json
%PY% -m paddleocr_ir.kie_poc --ir samples/ir/waybill1_cells_rot/ocr_ir.json ^
  --keys "提单号,发货人,收货人,起运地" --base-url http://127.0.0.1:8080/v1 ^
  --model qwen2.5-14b-instruct --min-characters 8000 --out samples/kie_poc/waybill1_kie.json
```
（`--model` 省略时取 `GET {base_url}/models` 首个 id；`--table-html html|html_vl18` 选表格候选；`--min-characters` 同 ChatOCRv4 默认 3500，大于该值-500 的 table HTML 会被跳过——运单表格 HTML 4308 字符需调大才走表格 prompt。）

**实测（本机 8080 llama-server，model `qwen2.5-14b-instruct` Q4_K_M GGUF，由 MinerU 侧提供；只读调用，未启停该服务）**：

| 输入 IR / keys | 耗时 | chat_res | missing_keys | 说明 |
| --- | --- | --- | --- | --- |
| invoice1_cells_rot（v1.8）/ 发票号码,开票日期,价税合计 | **3.95 s**（init/openai 2.33 + text 1.53 + table[0] 0.28） | `{"发票号码":"4200027963","开票日期":"12/03/2026","价税合计":"105,802.60美元"}` | [] | text 阶段取到号码/日期（价税合计="未知"），table[0] 表格 HTML 取到 105,802.60（单位按 prompt 规则补） |
| invoice1_cells_rot / 发票号码,开票日期,价税合计,收货人,不存在的字段 | **4.54 s** | `{"发票号码":"4200027963","开票日期":"12/03/2026","收货人":"SYMTAKE CHEMICAL (HK) Co., Ltd.","价税合计":"105,802.60 USD"}` | `["不存在的字段"]` | 不存在的 key 不进 chat_res；text 取 3 个、table[0] 取 价税合计、table[1] 无新增 |
| invoice1 structure IR（PP-StructureV3 档）/ 同一组 3 键 | **3.41 s** | `{"发票号码":"4200027963","开票日期":"12/03/2026","价税合计":"105,802.60元"}` | [] | 说明 KIE 可复用任一 profile 的 IR；同一金额单位由 LLM 推断为“元”（prompt 规则要求补单位） |
| waybill1_cells_rot / 提单号,发货人,收货人,起运地（`--min-characters 8000`） | **7.57 s**（text + 2 个 table prompt 0.95/2.33 s） | `{"提单号":"2151-037739","发货人":"Symtake Chemical (HK) Co., Ltd. 新慶化学(奇港)有限公司 Unit1612, 16/F.,39 Sal Yee Street Mong Kok，HONG KONG 香港旺角说衣街39号黄金时代广场16楼1612"}` | `["收货人","起运地"]` | 俄文/中文复杂表单也能抽到部分字段；缺失字段如实不进 chat_res |

- 产物：`samples/kie_poc/{invoice1_basic,invoice1_4keys,invoice1_structure_ir_kie,waybill1_kie}.json`（含每阶段 prompt/raw_content/parsed/consumed_keys/seconds）与 `.log`。

**结论与建议：推荐 3（KIE 归平台提示词模式 / 独立后处理），adapter 不内联 `--kie`、`kie` 保持 false**：
1. PP-ChatOCRv4 用本地 OpenAI 兼容 LLM 做 KIE **技术上可行**：核心只是「OCR 文本+表格 HTML + prompt → chat LLM → JSON」。本机 8080 的 qwen2.5-14b 实测 3 键 3.4–4.0 s、5 键 4.5 s、运单 7.6 s；无需 MLLM/PP-DocBee，无需额外视觉模型（若复用现有 IR 作 visual_info），也不需要 `paddlex[ie]`（用 `kie_poc.py` 组件路线）；官方 `PPChatOCRv4Doc` 类要装 `paddlex[ie]`（langchain*/qianfan）且其 `visual_predict` 会额外下载 RT-DETR-H_layout_3cls 等模型，收益低。
2. 不加进 adapter 主 CLI 的理由：(a) KIE 依赖外部 LLM 可用性与模型选择，会让 IR 产出不确定/可用性耦合；(b) ChatOCRv4 prompt 规则要求“补单位/改写”，LLM 可能补错单位（同一金额实测出现 `美元`/`USD`/`元`）且**无引文核验**；KunOCR 平台提示词模式已有 IR 语料→LLM→JSON+quote 核验，且负责审计/账本，质量闭环更合适；(c) 现有 IR 已含全部所需文本/表格 HTML，KIE 是纯后处理，无需改 `ocr-ir/1` 或 capabilities；adapter `kie=false` 继续如实。
3. 若后续要“官方管线”的完整 ChatOCRv4（含其 visual_predict / MLLM 融合）：需 `pip install "paddlex[ie]"` 并下载 RT-DETR-H_layout_3cls 等模型，另配本地 embedding（`use_vector_retrieval=False` 可免；默认 qianfan 需云端 key）与可选 PP-DocBee；就 KIE 目标而言不划算。`kie_poc.py` 可作为平台提示词模式的参考 prompt/解析实现或回退方案。
4. 风险/遗留：LLM 输出非确定（temperature 0.001）；单位/数值格式由 LLM 生成，需平台 quote 核验/人工复核；缺失 key 不写入 chat_res（需调用方用 `missing_keys`/keys-to-check 判断）；长文本 >3500 字符仅告警可能截断；table HTML 长度 > min_characters-500 会被跳过（运单需调大）；`table_nei_text_list` 恒空（IR 无邻域文本）；未测官方 `PPChatOCRv4Doc` 全管线（ie extra 未装）。

---

## 4. 样例（全部来自真实运行）

| 样例 | 输入 | 页数 | blocks | tables（有 cells 的表） | cells 数 | 块 polygon | 单元格 polygon | 耗时 / 1.8 峰值 / worker 峰值 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `invoice1_cells_rot`（**当前，item 28 默认：v6 + chart/seal on + doc-orientation auto**） | `发票1.pdf` | 3/3 | **44**（p2 4 块；含 2 seal 识别文本） | 2/2 | **53**：`p0-t0` 17（6×7，5 空占位）、`p2-t0` 36（**4×9**，270° 矫正，0 洞） | 44/44（4 点） | 53/53（矩形 4 角） | **34.8 s** / 18030 MB* / 12453 MB*（native；slim 子进程 init 6.16 s；*含同时在跑的 llama 18610+常驻 worker 18621+桌面 ~7 GB） |
| `waybill1_cells_rot`（**当前，item 28 默认**） | `提运单1.pdf` | 1/1 | 4 | 2/2 | **98**：`p0-t0` 1（1×1）、`p0-t1` 97（36×19，17 空占位） | 4/4（4 点） | 98/98（矩形 4 角） | **62.0 s** / 18920 MB* / 12473 MB*（native；*同上含空闲服务） |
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
- 说明（item 28 重跑，2027-01-01，当前）：默认改为 `--ocr-engine ppocrv6` + chart/seal 默认 ON + `--doc-orientation auto` 后重跑：`invoice1_cells_rot/ocr_ir.json` sha1 `6e5ef622ae2e…`、`waybill1_cells_rot/ocr_ir.json` sha1 `071e7f3536ed…`（仅 worktree；`.orca/ir-samples` 仍为 item 26 版本，待 bot 决定同步）。相对 item 26：cells 53/53、98/98 文本与 HTML 全同（p2 cell bbox 偏移 ≤2.5px）；p2 版块 8→4（doc_title 合并、seal 合并）、发票块数 48→44；两枚印章块文本非空；`table_cells` 增 `confidence/confidence_source`；`blocks[].status`、`pages[].status`、capabilities 新键；p2 表仍 4×9/270°。两份 IR 在 schema/KunOCR validate 均 0 error。新增 issue #8 证据样例：`samples/item28/formula/`（case_formula.jpg，5 个 display_formula LaTeX）、`samples/item28/chart/`（chart_parsing_02.png，chart→markdown 表）、`samples/item28/chart_off/`（--no-chart → chart skipped）；源图在 `samples/item28_assets/`。
- 说明（item 26 重跑，2027-01-01）：`invoice1_cells_rot` / `waybill1_cells_rot` 已用当前默认（`--ocr-engine ppocrv6`、native 1.8、slim 表 worker 子进程）重跑覆盖：`ocr_ir.json` sha1 发票 `67a879141d23…`、运单 `701c3c77c8f2…`；旧 v4 版备份在 `samples/ir_v4_backup/{invoice1_cells_rot,waybill1_cells_rot}`（sha1 `f45e79e9dd54…` / `e61ae49fcaeb…`）。与 v4 备份差异：table_cells 文本 12 格（发票）/45 格（运单）变化、`tables[].html` 2/2 表变（文本变化）、其余（blocks/tables bbox/html_vl18/table_cells bbox/capabilities/markdown）完全一致；与 POC v6 产物（`samples/ocr_engine_v6/`）逐字段完全一致（cells 53/53、98/98、grid/vl18 HTML 全同）。共享副本 `.orca/ir-samples/*_cells_rot` 已同步（sha1 相同），两份 IR 在我们的 schema 与 MinerU `validate_ir` 均 0 error。`samples/cells_module/*` 也已用默认 v6 重跑（17/17、36/36、98/98 与主样例一致）。
- 说明（item 19 重跑）：`invoice1_cells_rot`/`waybill1_cells_rot` 已用当前代码重跑并覆盖（含 `blocks[].geometry_flags`；同时 `backend` 现为 `engine=paddle, device=gpu:0, vl_backend=native`、`doc.options` 增 engine/device/vl_backend——这些是 item 11 的字段更新；blocks 的 bbox/polygon/text、tables、table_cells、pages、markdown、postprocess 与重跑前完全一致）；其余样例目录未动。
- 每个新样例目录含：`ocr_ir.json`、`markdown.md`、`postprocess_markdown.md`、`pages/page_*.png`、`raw/`（含 `table_*.json`（含 rotation 元数据）、`table_crops/`、`table_run_stats.json`、`meta.json`）、`block_images/`（运单为空目录）、`run_stats.json`。
- `structure` 子档样例（item 29，`--pipeline structure`，GPU `gpu:0`）：`samples/structure_poc/invoice1/`（27 blocks、2 表/44 cells、p2 4×9 rot270、`backend.profile=structure`）、`samples/structure_poc/waybill1/`（2 blocks、1 表/99 cells）；CPU 对照 `samples/structure_poc/invoice1_cpu/`（44 cells）、`waybill1_cpu/`（92 cells）；汇总 `samples/structure_poc/compare_v18.json`、`*_gpu_stats.json`/`*_cpu_stats.json`；源 PDF 同前，未复制到 `.orca`。
- 独立 cells 模块样例：`samples/cells_module/{invoice1/page_0,invoice1/page_2,waybill1/page_0}/`（`manifest.json`、`cells_result.json`、`raw/<table_id>/...`）；共享副本 `C:\pro\src\paddleOCR\.orca\cells-module-samples\`（见 3.13；item 26 已用默认 v6 重跑，与当前 `*_cells_rot` 的 `table_cells` 逐格一致）。
- Jev 试点输入：`samples/jev/inputs/{invoice1,waybill1}/`（`<block_id>.png` + `payloads.json`）与运行说明 `samples/jev/README.md`（见 3.14；Jev 服务未就绪，无分数文件）。
- 旧基线 raw（`samples/ir/invoice1/raw`，meta 中 `cell_bbox/polygon=false`）用新代码 `--from-raw` 重建仍合法：capabilities 保持 false，不产出 cells/polygons。
- 运单 `p0-t1` 是 1.8 把整张运单表单识别为一个 table 块（bbox ≈ 整页），表格模型将其拆成 97 个字段框，逻辑网格 36×19 较粗；仍如实输出 cells + 短占位 HTML。
- 校验：MinerU `workbench/core/ocr_ir.py::validate_ir`（只读加载，`PYTHONDONTWRITEBYTECODE=1`）对 worktree 与 `.orca/ir-samples` 两份当前样例均 **0 error**（扩展字段 `rotation_deg`/`rotation_source` 兼容）；本仓库 `schema.validate_ir` 0 error；`--from-raw` 重建与原 `ocr_ir.json` 完全一致。

---

## 5. 测试（P0-4）

```bat
cd C:\pro\src\paddleOCR\.orca\workspaces\paddleOCR\walleye
C:\paddleocr-vl\venv\Scripts\python.exe -m unittest discover -s paddleocr_ir/tests -t . -v
```

结果：**Ran 344 tests — OK**（纯 Python，不 import paddleocr/paddlex；只需 Pillow + pypdfium2；probe/jev/line_polys/worker-url 测试不依赖 paddle 与服务，方向分类/HTTP 用 mock）。

覆盖（新增/更新）：
- `test_mapping.py`：label→type 全表、capability 矩阵（`cell_bbox=true, polygon=true`）；
- `test_tables.py`：表格 HTML→n_row/n_col（rowspan/colspan/畸形/嵌套表/空表）；
- `test_normalize.py`：bbox 归一化、IoU、包含度匹配；
- `test_cells.py`：`block_quad`→polygon 归一化/点序保留/clamp/点数<3/共线→null；矩形 polygon 四角；`cluster_positions`；cells 逻辑网格（2×3、rowspan/colspan、重叠检测框大者优先、空行空列压缩、退化框丢弃）；OCR 文本归属与多文本排序、HTML 转义；HTML 网格与 cells 一致（parse_table_grid 往返）；无框/缺结果→not ok；
- `test_rotation.py`：`normalize_angle`；`block_quad`→倾斜角；PIL 旋转逆映射（90/180/270/任意角往返、真实 p2 cell 映射、两步组合）；`map_table_res_to_original`；`build_rotated_table_cells`；`text_quality`；`choose_best_rotation`；
- `test_adapter.py`：上一版全部用例 + block_quad→polygon、`polygons=False`、表格记录→cells + `html`/`html_vl18`、`cells=False` 回退 1.8 HTML、表格识别失败回退、旋转元数据；
- `test_schema.py`：字段/类型、重复 `(page, order)`、capability、polygon、table_cells、cells↔n_row/n_col 网格一致性与重叠、`rotation_deg`/`rotation_source`、单元格越界 table bbox 拒绝（容差内通过）；`backend.device`/`vl_backend` 可选字段类型校验；
- `test_cli.py`：`--pages` 解析；`--from-raw` 全流程（含 cells/polygons 重建、postprocess 开关、失败非 0）；
- `test_probe.py`（新增，不依赖 paddle）：`text_layer_metrics`（阈值 20、ratio、空白不计、scanned<0.1）、`garbled_ratio`（U+FFFD/控制符/私用区）、`script_hint`（latin/han/生僻 Ext B/cyrillic 混合与空文本）、`table_hint_from_char_boxes`（列对齐表格→likely、prose→unknown、行数不足、空/畸形）、`sample_page_indices`（等距抽样/max 1/0）、`summarize_orientation`（分布、低置信/失败/非规范标签入 notes）、`probe_input`（图片输入、off 不 import paddle、auto 用 mock 分类器、模型不可用→unavailable、不支持格式、非法参数、合成文本层 2 页 PDF 的文本层/table_hint/页选择/方向抽样）、probe CLI（stdout vs `--json-out`、忽略解析参数、非法值 exit 1）；
- `test_engine_args.py`：`validate_engine_args`（默认、`--device` 规范化 `gpu`/`GPU`/`cuda`→`gpu:0`、`cpu`、非法 engine/vl-backend、非 native 必填 url）、`_make_pipeline` kwargs 透传（native 不传 `vl_rec_*`、非 native 传 `vl_rec_backend/vl_rec_server_url/vl_rec_api_model_name`、transformers、chart/seal/deform，mock `paddleocr`）、`_backend_info` 记录 engine/device/vl_backend（mock）、backend schema 校验、`--no-cells --no-polygons` 组合（capabilities 均为 false、tables[].html 回退 html_vl18、block polygon null、validate_ir 通过）、CLI 参数组合解析与透传（mock `run_pipeline`）、非法 engine/vl-backend/缺 url → exit 1 且不 import paddle；
- `test_cells_module.py`（新增）：manifest 解析（相对/绝对页图、`--page-image` 覆盖、page/rotation/polygon、反向 bbox 规整、非法 bbox 为单表错误而非致命、id 缺失/重复/坐标系非法等致命错误、非法 polygon 忽略）、`clamp_region_to_page`（内缩/页边 clamp/部分重叠 clamp/越界/过小）、`table_bbox_tolerance`/`cells_overflow_px`、`cell_res_to_table_entry`（bbox_px/polygon_px/归一化、失败→error 条目）、`build_cells_result`/`validate_cells_result`（合法与各类非法文档）；
- `test_cells_cli.py`（新增）：致命错误 exit 1（缺 manifest/JSON 非法/schema 错/页图缺失/非法 timeout）、空表不启 worker、单表成功、部分失败与超时隔离（exit 0 且其它表照常）、全单表错误仍 exit 0、全部 worker 初始化失败 exit 1 且仍写结果、bbox 越界为表级错误且不启 worker、polygon 传 worker/`--device gpu` 规范化/`--crop-pad 0`、`--json-out` 副本与 `--page-image` 覆盖；并用真实样例页图 + 真实 raw worker 记录（mock worker 写回）验证 `invoice1 p0-t0`(17 格)/`p2-t0`(36 格, 270°)/`waybill1 p0-t0+p0-t1`(98 格) 与 `ocr_ir.json` 的 `table_cells` **逐格完全一致**；
- `test_jev.py`（新增）：`jev_prepare`（类别/候选映射、完整候选不截断、table 用同源 HTML、空文本/非文本/缺表跳过、PNG 裁剪与 base64 一致、CLI）、`jev_score`（payload 校验、64 条分批、rm_score/openai 请求体、响应解析、只认 scored 且丢弃 0.0/-1.0/越界、缺结果→missing_result、摘要 by_category、URL 解析/healthz 推导、mock HTTP 的 rm_score/openai_chat/分批/连接错误、`--check-only`/`--check-service`/写文件/不可达提示）、`jev_rank`（归一化与相似度、平均秩与 Spearman、IoU 配对、Paddle 候选映射、MinerU IR/document_blocks 参考、`run_rank_check` 与 CLI）；systemone/渲染：`jev_render`（PIL 渲染 PNG/裁剪/空文本、`resolve_renderer` 优先 tracecell/强制 tracecell 缺失报错/pil 强制、降级类别）、`jev_score` systemone（api 别名、URL/基址规范化、请求体 `files` 顺序=原图在前渲染图在后、`answers.consistency.probabilities['1']` 解析、0.0 丢弃/解析错/服务错入 failed、resume 跳过已 scored、并发 jobs 与 on_progress 逐条落盘、连接错误中断并保留已完成项、`--check-only` 计划含 render_backend/degraded_items/image_order、CLI 写文件与 llama-server 提示、`--check-service` 识别非 jev 模型并 ok=false）。
- `test_line_polys.py`（item 25/26，共 30 项）：`normalize_ocr_engine` 合法/非法值、`OCR_ENGINE_MODELS`（ppocrv4/ppocrv6 对应模型名）、`table_worker.build_pipeline_kwargs`（v4 不覆盖默认、v6 传 `PP-OCRv6_medium_det`/`PP-OCRv6_medium_rec`）、`run_table_recognition` 写 manifest 的 `ocr_engine/ocr_models`、CLI `--ocr-engine` 非法值 exit 1（不加载 paddle）/透传 `ocr_engine`+`line_polys`；`line_worker.build_ppstructure_kwargs`（重阶段全关）、`_extract_ocr_lines`（畸形过滤）、`run_line_recognition` manifest；`line_text_match_score`；`attribute_line_polys`（bbox 内 pass1、同行右侧 bbox 外 pass2、空文本邻块 reassign、有文本主张不被抢、无关文本不归属、非文本块排除、图/页尺度缩放、阅读序）；`build_ir` 输出 `line_polygons`/`doc.line_polys`、缺省不输出、无记录空列表、schema 拒绝非法/非文本块非空；`--from-raw` 重建还原 line_polygons；item 26：默认 engine=ppocrv6（`normalize_ocr_engine(None)`、`run_pipeline` 默认参数、CLI 默认、`table_worker.DEFAULT_OCR_ENGINE`）、`--ocr-engine ppocrv4` 可回退、`resolve_table_worker_url`（off 值/auto/显式 URL/不可达回退+warning）、`_run_table_recognition_remote` 响应解析（records/stats/worker_mode/worker_url/请求体 ocr_engine）、常驻 worker 失败回退子进程、`--table-worker-url` 透传与解析；
- `test_kie_poc.py`（item 31，新增 9 项）：`format_key`（与 ChatOCRv4 一致的逗号/全角逗号/空白处理）、`build_visual_info_from_ir`（跳过 table/formula、同 label 合并、空文本跳过、html/html_vl18、cells 文本）、`related_text_from_visual_info`、`merge_parsed_results`（失败值过滤、key 消耗、未知 key 忽略）、`run_kie` 伪组件流程（text+table 合并、剩余 key 递减、超长 table 跳过、空 keys、LLM 异常/content None）、CLI（`--list-models` 不可达返回 2；mocked 组件下 `--ir/--keys/--out/--drop-prompts` 全流程）；
- `test_structure.py`（item 29，新增 13 项）：`build_structure_capabilities`（auto/off、cells、v6 50 语/v4 2 语、polygon/formula/seal/chart false、multi_page_postprocess=[]）、`build_structure_backend`（profile=structure, vl_backend=none, device 规范化, 模型清单）、`build_structure_table_records`（HTML 精确匹配/包含度匹配/未匹配跳过/processed+rotation 透传）、`run_structure_pipeline` 端到端（fake pipeline：IR 校验、文件产物、status、cells 置信度/来源、`--no-cells` 回退原生 HTML、angle=270 页旋转的块/表格/cell 逆映射与 2×1 upright 网格、`--from-raw` 重建一致）、CLI `--pipeline structure` 透传/默认 v1.8 不触发 structure；
- `test_issue8.py`（item 28，新增 26 项）：`SUPPORTED_LANGUAGES`（4+46+8=58、去重、含 zh/en/bo/ug）、default_capabilities 保守默认、formula label 映射；`block_status_for`/`page_status_from_block_statuses`（seal on/off、chart on/off、image/header_image/footer_image、ok/partial_failed/failed）、build_ir 状态计数与 `pages[].status`；单元格 `confidence`（均值、缺失/非法→null、rotated 保留、`confidence_source` 来自 record/options、`blocks[].confidence` 仍为版面分）；`map_doc_preprocessor_result`（90/180/270 逆映射公式、真实 p2 向量 `[190,521,2077,733]→[521,278,733,2165]`、processed dims、无 preprocessor 原样、输入不被修改）；CLI `--no-chart/--no-seal/--doc-orientation` 解析与透传、非法值、`_make_pipeline` 参数；schema：新 capabilities 类型/region_score/language、status 枚举、cell confidence 范围与 source 类型；
- `test_geometry_flags.py`（新增）：启发式纯函数（多行+矮框标记、单行/高框/空行、非文本块不打、text-like `source_label`、绝对阈值 45px 边界、中位数 ×1.3 边界（h=130 不标、129 标）、奇偶中位数与缺 bbox、每页中位数独立、所有块均有 `geometry_flags` 列表）、adapter 集成（仅文本类多行矮框标记，bbox/polygon 不变）、schema（合法枚举/空/`null`/缺失通过；未知值、非数组、非字符串元素、重复值报错）、`--from-raw` 重建生成一致标记且二次重建字节相同。

---

## 6. 已知限制与差距

1. **单元格只覆盖 `table` 块**：cells 来自 1.8 `table` 块的裁剪图；非表格块只有 `bbox` + `polygon`，无单元格概念。
2. **单元格 polygon 是矩形四角**（RT-DETR-L 单元格检测只给轴对齐框）；块 polygon 来自 1.8 `block_quad`（4 点）。旋转矫正后单元格 polygon 是转正四角映射回页坐标的环（90° 倍数下仍是轴对齐矩形四角；若 `block_quad` 触发任意角去斜则是旋转四边形，bbox 取其 AABB）。不做编造。
3. **单元格文本来自 OCR**（表格模型管线）：**默认 `--ocr-engine ppocrv6`**（PP-OCRv6_medium_det + PP-OCRv6_medium_rec，item 26 起默认）；`--ocr-engine ppocrv4` 可回退到 PP-OCRv4_server_det + PP-OCRv4_server_rec_doc（旧样例与 `samples/ir_v4_backup/`）。只替换表格管线 GeneralOCR 子模型的 det/rec，cells/网格/HTML 结构逻辑不变；与 1.8 VLM 的文本/HTML 可能不同；`tables[].html` 是表格模型 cells 生成的 HTML（与 cells 同源），1.8 HTML 保留在 `tables[].html_vl18`（可用于对照/回退，但**不能**与 cells 混用——网格不一致）。
4. **表格结构质量**：表格检测网格是物理单元格；1.8 VLM HTML 可能行数更多/不同（如发票 p0：6×7 vs 16×6）。运单整页表单被 1.8 判为 table 后得到 36×19 粗网格（97 格、17 个空占位）；网格中可能出现空占位 `<td></td>`（发票 p0-t0 5 个、运单 p0-t1 17 个），这是保持 HTML 矩形网格与 `row/col` 对齐所必需。
5. **重叠检测框**按面积大者优先保留（与 PaddleX 检测序优先不同但确定性）；被丢弃的嵌套小框不输出（发票 p0 20→17、运单 p0-t1 121→97）。
6. **网格聚类容差**为自适应：`max(5, min(20, 0.0075×表格长边))` px；小表等价 PaddleX 固定 5 px。测试可用 `tolerance=` 覆盖。
7. **`confidence`** 仍仅为版面检测分数（`layout_only`），非识别置信度。跨后端口径（与 MinerU 侧对齐）：`layout_only` = 版面/检测分弱信号、**未校准**，不是识别置信度；MinerU 的 basic 档另有 OCR 识别分（`confidence_source=ocr_rec_mean`），PaddleOCR 后端没有识别分。
8. **`parent_table`** 仍未填（null）；`figure_title`→`table_caption`、`footnote/vision_footnote`→`table_footnote` 保留 `source_label`。
9. **chart/seal 默认不识别**（仅裁图）；`--chart`/`--seal` 可开（未在样例验证）。
10. **显存**：历史基线（桌面/其他服务占 ~8 GB 时）1.8 阶段整卡峰值 20.4–21.1 GB、表格 worker 15.9–16.3 GB；2027-01-01 无其他服务、桌面基线 ~2.4 GB 时复测：native 1.8 阶段整卡峰值 13.3–14.2 GB（增量 ~10.9–11.9 GB），表 worker 9.4–9.5 GB（增量 ~7.0 GB）；两者均为独立进程/阶段、不叠加。llama.cpp 后端整卡更低（§7.1）。若机器上还有其他 GPU 占用，native 1.8 阶段余量约 3 GB，需注意。
11. **表格模型额外缓存**约 1.15 GB（`~/.paddlex/official_models`，含 SLANeXt 两个结构模型 698 MB——`TableRecognitionPipelineV2` 初始化时加载但在 cells→HTML 模式下不使用）。
12. **MinerU 导入侧注意**：`workbench/core/ir_artifacts.py::copy_ir_bundle` 早期只复制 `pages[].image` 与 `images/`，**不复制 `block_images/`**；MinerU 侧已在工作台提交 `94aaae88` 修复（导入时复制 `block_images/`，实测 200），此处保留记录。
13. **旋转矫正的限制**：(a) 1.8 的 `block_quad` 对 90° 横放的表仍是轴对齐矩形，**无法**由 quad 推出 90° 方向，方向依赖 `PP-LCNet_x1_0_doc_ori` 分类器（对 4 张真实裁剪图实测正确）；若分类器误判且置信 ≥0.5 且该方向 OCR 质量 ≥0.6，则不会触发多方向回退——可用 `rotation_source=orientation_classifier` 追溯。(b) 多方向回退只在分类器不可用/低置信或首轮质量 <0.6 时触发，选优需挑战者超过现任 +0.15。(c) `block_quad` 的倾斜去斜（≥3°）使用任意角旋转 + 逆映射，单元格 polygon 为旋转四边形、bbox 为 AABB；本次样例未触发（skew 均 <0.5°），仅单测覆盖。(d) 旋转矫正只作用于表格 cells 的坐标；`blocks[].bbox/polygon`（1.8 输出）不做旋转。(e) 单元格越界校验容差为 `max(12px, 1% 页长边)`（来自裁剪 padding/取整，非零），超出即校验失败。
14. **未修改** `C:\pro\src\customMineru`、7861 工作台、主工作区 `C:\pro\src\paddleOCR` 的 main 分支（仅向 `.orca/ir-samples/` 复制样例）。代码在当前 Orca worktree 中，未做 git commit。
15. **跨后端能力口径（2026-12-31 与 MinerU 侧工作台提交 `f5d8d091` 对齐）**：PaddleOCR-VL 后端 = `confidence="layout_only"`（仅 PP-DocLayoutV4 版面分，未校准）、`polygon=true`（块级 4 点多边形 + 单元格矩形四角）、`cell_bbox=true`、`multi_page_postprocess=["merge_tables","relevel_titles"]`（1.8 `restructure_pages`，确定性）。MinerU 侧各档：flash `confidence=none, polygon=false, multi_page_postprocess=[]`；basic `confidence=layout_only`（另有 OCR 识别分弱信号 `confidence_source=ocr_rec_mean`）、`polygon=true`（仅单元格，来自 UNet TSR 结构多边形）、`multi_page_postprocess=[]`；standard/advanced `confidence=layout_only`（仅布局分）、`polygon=false`（块级 quad 未进公开 model_json，如实 null/false）、`multi_page_postprocess=[]`。多页后处理取值两边不同名、不冲突：Paddle 侧是确定性合并（默认开启），MinerU 侧是 LLM 辅助的 `["title_leveling","cross_page_table_cell_merge"]`（per-task 开关，需 OpenAI 兼容 LLM，无 LLM 时工作台 409/禁用）。
16. **`--probe` 的限制**：(a) 文本层/表格提示只对 PDF 与图片做；其它格式只回扩展名、sha256、`page_count=0`，其余为零并写 notes；(b) 两份真实样例均为**无文本层扫描件** → `text_layer` 全 0、`scanned=true`、`table_hint=unknown`、`script_hint.scripts=[]`；probe 自身不做 OCR/版面推断，文本层分支由合成 PDF 单测覆盖；(c) `table_hint=likely` 是文本层字符框几何启发式（≥3 行 × 每行 ≥3 段 × ≥3 个 x 列各出现在 ≥3 行），不是表格检测模型；`known` 是保留枚举、本 probe 永不输出；(d) 方向分类固定 CPU、按 `--max-orient-pages`（默认 5）等距抽样；置信 <0.5 或分类失败的页只记入 notes、不计入 `doc_orientation_dist`/`orientation_sampled_pages`；(e) `scanned` 阈值为 `text_layer.ratio < 0.1`（页计文本层的门槛：≥20 个非空白字符），均已写入 notes；(f) `script_hint` 比值分母为全部非空白字符（数字/标点也计入），故 CJK+拉丁+其它之和可小于 1；(g) auto 模式首次调用含 import paddle（~1.4 s）+ 方向模型加载（~0.8 s），大文档可加 `--max-orient-pages 1`。
17. **引擎 / 设备 / VL 后端开关的实测边界**：`--engine paddle` + `--device gpu:0`（5.5 s 小图冒烟）与 `--device cpu`（init 29.5 s + 680×70 小图 predict 23.4 s，共 53.0 s）**已实测**，`backend.engine/device/vl_backend` 记录正确；`--engine transformers`、`--vl-backend vllm-server|sglang-server|fastdeploy-server|mlx-vlm-server` **未实测**（本机无 transformers 推理栈、HF 不可达、无外部推理服务；vLLM/SGLang/FastDeploy 在 Windows 需 Docker/远端服务），参数校验与透传由 mock 单测覆盖；**`--vl-backend llama-cpp-server` 已用 1.8 BF16 GGUF 实测（§7.1）**；非 native VL 后端时表格识别仍走本机 Paddle 子进程（`--no-cells` 可跳过）；`--no-cells --no-polygons` 与 `--device gpu|cpu` 的组合已实测/单测（见 3.2）。
18. **独立 cells 模块（`cells-module/1`）的限制**：(a) 每张表在独立 `table_worker.py` 子进程中运行，每表含表格管线初始化 ~7.5–8 s（invoice p0 9.5 s / p2 8.5 s；waybill 2 表 8.3+9.8 s）——换取单表崩溃/超时隔离；(b) 只做表格级方向矫正与 `polygon` 倾斜去斜，不做页级方向判定（调用方保证页图与坐标同帧；`rotation` 仅回显）；(c) 单元格越界容差与 ocr-ir/1 相同 `max(12px, 1% 页长边)`（来自裁剪 padding 8 px/取整），超出即该表 `status="error"`；(d) 单表 `status="error"` 时整体仍 exit 0，只有 manifest/页图/参数非法或**全部表**因管线无法初始化失败才 exit 1；(e) `--crop-pad`、`--timeout`、`--device` 可调；输出含 MinerU 侧约定的 `tables[].id/status/error/html/n_row/n_col/cells[]`，另附 `rotation_deg/rotation_source/source_bbox_px/page_rotation` 等扩展字段；(f) 与 1.8 主流程样例对比：4/4 表、151/151 格逐格完全一致（bbox/polygon/text/html/cell_id/span），因复用同一 worker/网格/旋转/映射实现。
19. **Jev 试点的遗留**：(a) 已用 Jev decision model（llama.cpp `/v1/systemone`，`127.0.0.1:18599`，Q8_0 GGUF）实跑 invoice1/waybill1，全部 scored（39/39、4/4）；分数与粗检见 3.14 与 `samples/jev/README.md`；8030 Docker 仍不可达、18499 仍是 OCR 1.0 VLM（501）。(b) 渲染为 **PIL 回退**（本机无 Playwright/Chromium；TraceCell 源码可导入但其自带 PIL 在 Windows 只落到无中文的内置字体，故 auto 下仅在 Playwright 可用时才用 TraceCell）；绝对分相对官方渲染器有偏移，只有相对排序有意义；(c) table/formula 候选 `render_degraded=true`（纯文本渲染，非官方 KaTeX/HTML 表格）——本次 invoice 2 table 得 0.0018/0.0036、waybill 2 table 得 0.0000/0.0004，**不可解读绝对值**，且 Jev 对表格降级渲染几乎恒给极低分；(d) 低分 text 块不一定表示乱码：Jev 同时惩罚 candidate 与区域图像不一致（多行合并但 bbox 只框首行、bbox 裁剪截字、多列线性化、PIL 渲染差异），因此不能当纯 OCR 文本准确率；与 MinerU 参考的 Spearman（发票 0.64 / 运单 0.5，n 很小）仅初步观察，不标定阈值；(e) 三条路线（rm_score / openai_chat / systemone）中仅 systemone 与真实服务联调过（18599）；rm_score/openai_chat 仍为 mock 单测覆盖；(f) `jev_rank` 参考可用 MinerU workbench 任务的 `output/ocr_ir.json`（或 `document_blocks.json`）。
20. **`geometry_flags` 的限制（item 19）**：仅是对 1.8 `parsing_res_list` 的**标记启发式**，不修改 `bbox`/`polygon`，也不做行级 bbox 拆分（根治待行级定位）；仅对文本类块计算（text/vertical_text 等），formula/table/image 等不打；阈值为 200 DPI 像素帧的 `h < 45` 或 `h < 页内块高中位数×1.3`（中位数含同页全部带 bbox 的块，发票页 2 大表会把该页中位数抬到 545）；以轴对齐 bbox 高度计，旋转/倾斜块不适用；旧样例（`invoice1`/`invoice1_cells`/`waybill1`/`waybill1_cells`）未重跑、无该字段，校验器兼容。MinerU 侧 `ocr_ir.py::validate_ir` 目前未登记该字段（不拒绝未知字段，实测 0 error），若其后增加未知字段/枚举校验需登记 `geometry_flags: ["bbox_shorter_than_content"]`。行级定位 POC 见 §7.3（`--line-polys`，可覆盖 invoice 全部 3 个 flagged 块）。

### 6.1 item 25（性能 POC）遗留与风险

1. **llama.cpp 后端**：(a) 用的是官方 **BF16** GGUF（0.9B：936 MB + mmproj 882 MB），不是量化版；更低位宽（Q8/Q4）GGUF 官方未发布，需自行量化（未做）。(b) 本机 llama.cpp 构建为 GitHub release **b11901 CUDA 12.4 zip**；zip 不含 CUDA runtime，需从 venv 的 `nvidia-cuda-runtime-cu12` / `nvidia-cublas-cu12` 复制 `cudart64_12.dll`、`cublas64_12.dll`、`cublasLt64_12.dll` 到 exe 目录（`C:/models/minicpm-ocr/llama` 的 CUDA 13.4 zip 无 CUDA 13 runtime，`--list-devices` 为 none）。(c) **server 首次请求有 ~11 s 预热**（首图编码/CUDA graph），仅进程内第一次；服务常驻后忽略，CLI 每跑一次冷 server 会计入（发票 33.7 s）。(d) 整条 CLI 目标 ≤15 s **未达**（warm 19.9 s）：VLM 4.2 s 已达标，剩余为客户端 init 4.7 s + 表 worker 10.3 s（init 7.9 s）固定开销；快档 `--no-cells --no-polygons` 9.87 s 达标。(e) VLM 输出与 native 非逐字符一致（发票 44/48 块完全相同，最小相似 0.913；运单大表块 `html_vl18` 相似 0.386），但 layout、grid HTML、cells 53/98 全同；仅影响 1.8 原始 VLM 文本/HTML（如 Jev 候选 `html_vl18`）。
2. **`--ocr-engine ppocrv6`**：(a) 只换表格管线 GeneralOCR 的 det+rec 模型名，`n_row/n_col`/cells bbox/网格不变，但 grid HTML 4/4 表因文本变化而不同；`html_vl18` 不变。(b) 发票 12 格变化全部更优（空格/®/缺失数字补全）；运单 45 格变化中 19 更优、2 更差（如 p0-t1-r14c16 `3Ha`→`3`）、43 持平；很多西里尔小字行两者都不可读，v6 并非全面胜出——item 26 起设为默认，若需要可 `--ocr-engine ppocrv4` 回退（同样支持 `cells_cli --ocr-engine ppocrv4`）。(c) 两次 v6 发票跑分出现 1.8 阶段 predict 35 s 的异常（同命令第三次复测 20.75 s 正常、输出逐字节相同），判定为当时机器/GPU 瞬时争用，非 `--ocr-engine` 影响。(d) Jev 对比因 18500 离线（connection refused）**未执行**（18599 为 systemone 路线，未用于替代；v6 默认后 Jev 候选 grid HTML 会使用 v6 文本）。(e) `cells_cli` 已在 item 26 增加 `--ocr-engine`（默认 ppocrv6，manifest 透传 `ocr_engine`）。
3. **`--line-polys`**：(a) POC：新增可选扩展字段 `blocks[].line_polygons`（归一化 4 点行多边形列表；非文本类块为 null），**不修改** `bbox/polygon/geometry_flags`；我们 `schema.validate_ir` 已校验，MinerU `validate_ir` 容忍但**未登记/不消费**，需 MinerU 侧登记后才能用于补全坐标或渲染。(b) 归属启发式：pass1 中心包含/≥50% 面积覆盖；pass2 仅当块文本行未被覆盖时，按 `line_text_match_score≥0.7` + 邻接约束（同行横距 ≤max(120,3h) 或同列纵距 ≤max(60,2h)）从**无文本主张**的块（如 1.8 的空文本块 p0-b12/p1-b12/b13/b14/p1-b18）回收行；5 行被回收，那些空块 `line_polygons=[]`。(c) 仅对文本类块（`TEXT_LIKE_LABELS`）生效：waybill1 4 个块全是 `table_caption/table/table_footnote`，属文本类 0 个 → `--line-polys` 在运单上为 no-op（148 行未归属）。(d) 6 个文本块行框数与块文本行数不等（VLM 合并/换行差异：p0-b7 6 vs 4、p0-b8 2 vs 1、p1-b2 6 vs 5、p1-b3 2 vs 1、p1-b19 4 vs 3、p1-b20 1 vs 2），若后续用行框重写块 polygon 需定义取舍规则。(e) PP-StructureV3 最小配置仍会加载 PP-DocLayout_plus-L（结果仅用 `overall_ocr_res`）；worker 独立子进程 init ~4.9 s + 每页 0.2–1.0 s，发票总耗时 +7.0 s，峰值 10.8 GB（整卡，含父进程残留缓存）。(f) 行框归属质量仅在两份样例的 invoice（3 页）上验证；未做 MinerU 侧消费与跨页合并。

### 6.2 item 26（v6 默认 + 初始化优化）遗留与风险

1. **slim 表管线依赖 PaddleX 私有类**：`table_worker.py::build_slim_pipeline` 使用 `paddlex.inference.pipelines.table_recognition.pipeline_v2._TableRecognitionPipelineV2` + `load_pipeline_config("table_recognition_v2")`，只跳过 SLANeXt_wired/wireless 的模型加载；任何导入/构造失败都会回退公共 `TableRecognitionPipelineV2`（并打 warning）。升级 paddlex 时需回归 `samples/ir/*_cells_rot` 对拍（当前 4/4 表 `table_res`/rotation 与原 v6 逐字节一致，cells 53/53、98/98 一致）。slim 模型加载时间：table cls 1.2 s + RT-DETR wired 1.29 s + wireless 1.27 s + OCR ~0.8 s（+ paddlex import 1.8 s）——进一步下降需常驻。
2. **常驻表 worker（`--serve`）**：(a) 单进程 `ThreadingHTTPServer` + 全局锁，请求**串行**处理（一次一个 manifest；并发调用会排队）；无鉴权，仅绑定 `127.0.0.1`；`/health` 返回 loaded engines/impl。(b) 首次 `/run` 负载内才加载管线（~6.6 s 含方向模型），之后同 engine 复用（`pipeline_cached=true`, init≈0）；若同一 worker 同时服务 v6 与 v4 会各自加载一套 OCR 模型（显存叠加），默认只用 v6。(c) 常驻占整卡约 1.5–1.9 GB（与 llama server 2.6 GB、桌面 2.6 GB 同卡空闲整卡 6.6–7.1 GB）；与 **native 1.8（~11–12 GB）** 同卡时整卡峰值实测 17.8 GB（仍 < 24.5 GB 但余量小，且表 worker 与 1.8 阶段显存叠加了——原先子进程模式是分时复用；若用 native 建议用子进程模式，或确认显存余量）。(d) 适配器 `--table-worker-url <url|auto>` 显式启用（默认仍起子进程）；不可达/请求失败自动回退子进程并 warning；`auto` 探测 `http://127.0.0.1:18621/health`（1 s 超时）；`stats.table_recognition.worker_mode/worker_url/pipeline_impl/pipeline_cached` 记录。(e) `cells_cli` 仍每表起一次性子进程（未接常驻），已有 `--ocr-engine`。(f) 常驻进程需人工启停（`table_worker.py --serve --port 18621 --device gpu:0`；本次测完已停）。
3. **客户端 init 4.6–4.9 s 未优化**：breakdown：paddle import 0.92 s + paddlex import 1.63 s + paddleocr import 0.08 s + `PaddleOCRVL(...)` 构造 2.18 s（PP-DocLayoutV4 加载 + VLM client 初始化）；本轮未做懒加载/常驻客户端 daemon（收益已由常驻表 worker 覆盖，达 ≤15 s）。若还要压到 <10 s 需客户端常驻或把 import 延迟化（风险高，未做）。
4. **v6 默认**：`samples/ir/invoice1_cells_rot`、`waybill1_cells_rot` 与 `.orca/ir-samples/` 已更新为 v6 结果（sha1 见 §4；旧 v4 备份在 worktree `samples/ir_v4_backup/`，未放 .orca）。依赖 grid HTML/cell 文本的 Jev 候选会随之变化；MinerU 侧如需旧口径可传 `--ocr-engine ppocrv4`。`.orca/ir-samples` 外的旧样例（`invoice1`/`invoice1_cells`/`waybill1`/`waybill1_cells`）保留 v4 历史产物未重跑；`samples/ocr_engine_v6/`、`samples/perf_poc/`、`samples/line_polys/` 为 POC 产物保留在 worktree（未入库）。
5. **llama 首请求预热**：item 25 记录过 ~11 s 首请求延迟（首日实测）；item 26 重启后首请求只慢 ~1 s（run1 predict 5.2 vs 4.24 s）。冷启动风险仍在，常驻部署建议启动后发一次预热请求。

### 6.3 item 28（issue #8 能力补齐）遗留与风险

1. **默认行为变化**：chart/seal 默认 ON、`--doc-orientation auto` 默认 ON；发票默认样本 blocks 48→44（p2 8→4：doc_title 合并、原 p2-b7 印章文本块并入 seal）、两枚 seal 块文本非空、`table_cells` 增 confidence 字段；`--doc-orientation off` 与 `--no-seal --no-chart` 可回退旧布局/旧文本行为（capabilities 如实降级）。依赖旧块数/旧 markdown 的对比基线需更新。`.orca/ir-samples` 未同步（worktree 已更新，待 bot 决定）；`samples/ir_v4_backup` 与 `samples/ocr_engine_v6` 保留历史对照。
2. **p2 单元格 bbox 微偏移**：页级旋转是 cv2 双三次重采样 + 表 worker 再旋转，p2 36 格的 bbox 与旧样例最大差 0.0011 归一化（≈2.5px），文本/HTML/网格/rotation 完全一致；若下游做逐像素对比需知悉。p2 版面块合并后 `geometry_flags` 等按新块重算（本次 p2 无 flag）。
3. **status 为近似**：1.8 整页流程不提供逐块失败/重试；`failed`/`partial_failed`/`failed`(page) 仅按 KunOCR 枚举保留，正常运行只会出现 `ok/skipped*/skipped_no_vlm`。若 VLM 返回空文本（如极小图块）仍记 `ok`（不臆造 failed）。
4. **cell confidence 口径**：为 OCR rec score 的**均值**（未校准、不是概率校准置信度）；仅非空且归属到单元格的 OCR 框有分；空单元格为 null。不能与 `blocks[].confidence`（layout 分）混用；`capabilities.confidence` 仍 `layout_only`。
5. **KIE / region_score / streaming**：`kie=false`（PP-ChatOCRv4 需 LLM；item 31 实测本地 8080 LLM 可用但推荐 KIE 留平台提示词模式，见 3.18）；`region_score="none"`（Jev 由平台/sidecar 打分；适配器未加 `--jev-url`）；`streaming=false`（无真流式，不做阶段事件）。
6. **doc unwarping 未启用**：只启用方向分类（`use_doc_unwarping=False`，UVDoc 未装/未测）；倾斜/透视矫正仅依赖 1.8 PP-DocLayoutV4/表格去斜，不宣称透视矫正。
7. **chart 输出形态**：chart 块 `text` 为 markdown 管道表（如 `年份 | 数值 ...`），`markdown` 中由 1.8 渲染为 `<table>`；未写入 blocks[].html（仅 table 块有 html）。样例基于 docs 示例图 `chart_parsing_02.png`（625×570 纯图表图，不含正文页）；未在复杂多图页验证。
8. **language 口径**：58 码中 46 拉丁+4 核心来自 PP-OCRv6（表格单元格 OCR），8 民族文字来自 1.8 CMLOCRBench 文档；1.8 MDPBench 17 语未列名未逐一计入代码；`bca` 为白语采用的 ISO 639-3 代码（Central Bai），如需平台标准码表可映射。是否将表格 OCR 支持的 50 语与 VLM 语种分列标注由 MinerU 侧决定（当前合并为一个列表）。

### 6.4 item 29（structure 子档 POC）遗留与风险

1. **formula 不可用**：PP-StructureV3 的 `PP-FormulaNet_plus-L` 解码器（UniMERNetDecode）调用 `tokenizers.Tokenizer.from_buffer`，本机 tokenizers 版本无该方法 → 已关闭公式识别并如实 `formula=false`；若后续升级 tokenizers 可重开并回归（未装包）。
2. **能力缺口**：`polygon/block_polygon=false`（PP-StructureV3 只给轴对齐 bbox，无 quad）；`chart_to_table=false`、`seal=false`（未启用）；`multi_page_postprocess=[]`（无跨页合并/标题层级）；`confidence` 仍为版面分（`layout_only`），单元格 rec 置信度独立；`native_text_layer=false`。
3. **块粒度与 v1.8 不同**：发票 27 vs 44 块（无 doc_title；p1 10 vs 23），运单 2 vs 4 块（整页 1 表 + 1 文本，无 caption/脚注拆分）；依赖 v1.8 块数的下游需按 profile 区分；文本粗相似 0.83–0.94，未做金标评测，不宣称更准。
4. **表格**：cells 由 PP-StructureV3 的 cell_box_list/OCR 经同源网格重建（`cells_source="pp_structurev3_table"`），网格维度与 v1.8 不同（p0 6×8 vs 6×7；运单 37×19 GPU / 34×19 CPU vs 36×19），CPU/GPU 的单元格检测结果不同（92 vs 99）；`tables[].html_vl18` 在 structure 档里实际存 PP-StructureV3 结构模型（SLANeXt/SLANet_plus）原生 HTML（命名沿用契约，README/报告已说明），`tables[].html` 为同源网格 HTML。
5. **init 开销**：PP-StructureV3 一次性初始化模型 7.1–9.1 s（CPU 7.1–7.2、GPU 8.9–9.1），GPU predict 仅 3.3 s；未做常驻 structure worker（如需要可仿 table_worker --serve）。wrapper 有已知配置怪癖：即便关闭 doc orientation 仍会加载 PP-LCNet_x1_0_doc_ori / textline_ori 模型（不影响结果，只增加 init/显存）。
6. **flag 交互**：`--pipeline structure` 忽略 `--vl-backend/--vl-server-url/--pipeline-version/--chart/--seal/--line-polys/--no-polygons/--table-worker-url`（日志 note）；`--device`（cpu/gpu:0）、`--engine`（透传 PaddleX）、`--ocr-engine`（v6 默认/v4）、`--doc-orientation`（auto/off）、`--pages/--dpi/--no-cells/--no-crop/--stats-json/--from-raw` 生效；structure 模式的 GPU 峰值采样与 v1.8 一样在 init 之后启动，未覆盖模型加载瞬时峰值。
7. **实测环境**：GPU 数值是在 llama 18610 + 常驻表 worker 18621 + 桌面空闲占用 ~8.0–8.2 GB 下测的整卡峰值（13.6/12.1 GB），结构档自身增量约 4–5.5 GB；CPU 数值的 `gpu_peak_mem_mb` 仍按整卡采样（与结构档无关）；未做多文档并发/长文档稳定性测试。

### 6.5 item 31（KIE 评估）遗留与风险

1. **官方 PP-ChatOCRv4 管线类未实测**：`paddlex[ie]` 未安装（缺 langchain*/qianfan），`PPChatOCRv4Doc()` 实例化即 RuntimeError；`kie_poc.py` 走的是 ChatOCRv4 同一套组件（OpenAIBotChat + GenerateKIEPrompt + fix_llm_result_format + 相同合并逻辑），但未验证 `visual_predict`/`build_vector`/`mllm_pred` 全链路（需要额外模型下载与 ie extras）。
2. **LLM 非确定与单位幻觉**：同一发票价税合计在不同 prompt/输入下得到 `105,802.60美元` / `105,802.60 USD` / `105,802.60元`；ChatOCRv4 的 prompt 规则要求 LLM 补单位/作答，存在改写与幻觉风险，必须配平台 quote 核验/人工复核，不能当精确结构化抽取的唯一步骤。
3. **缺失键语义**：ChatOCRv4 把 "未知" 等失败值过滤掉，`chat_res` 只含成功 key（无 null 占位）；调用方需结合 `missing_keys` / 请求 keys 判断。`kie_poc.py` 已同时输出 `missing_keys`、`stages`（prompt/raw/parsed/耗时）。
4. **输入假设**：`visual_info` 由 IR 构造时 `table_nei_text_list` 为空（ChatOCRv4 的表格邻域文本不来自 IR）；长文本超过 min_characters 只告警不截断；表格 HTML 超过 `min_characters-500` 被跳过（默认 3500 会跳过运单 4308 字符表格，POC 实测用 8000）。
5. **服务依赖**：8080 的 `qwen2.5-14b-instruct` 由 MinerU 侧提供（只读调用，未启停）；KIE 时延含 LLM 推理 0.15–2.3 s/次，取决于输出长度与 GPU 占用；无 8080 时 `kie_poc` `--list-models`/自动选模型直接报错退出 2。
6. **未改 capabilities**：adapter 各档 `kie=false` 保持；`kie_poc.py` 不写 IR、不进主 CLI、不声明 `kie=true`。

---

## 7. 单栈性能 POC（item 25，2027-01-01）

环境：RTX 5090 D v2 24.5 GB / 驱动 591.86 / Windows 原生 cu129；测量时**无其他 GPU 服务**（18500/18599 Jev 未运行），`nvidia-smi` 桌面基线 2375–2624 MiB；运行中每 1 s 采样整卡 `memory.used` 取峰值（含基线）。输入：`C:/Users/Administrator/Downloads/发票1.pdf`（3 页）、`提运单1.pdf`（1 页）。产物均在 worktree `samples/perf_poc/`、`samples/ocr_engine_v6/`、`samples/line_polys/`。

### 7.1 VLM 后端 `--vl-backend llama-cpp-server`（PaddleOCR-VL-1.8 BF16 GGUF）

**权重核实**：官方 **PaddlePaddle/PaddleOCR-VL-1.8-GGUF** 存在（HF 与 ModelScope 同仓库），内容为 **BF16 GGUF**：`PaddleOCR-VL-1.8-GGUF.gguf` 935,768,736 B + `PaddleOCR-VL-1.8-GGUF-mmproj.gguf` 881,770,560 B + `chat_template.jinja`（0.9B，和 1.6 同识别架构、仅权重升级；非量化）。已从 ModelScope 下载到 `C:/paddleocr-vl/models/paddleocr_vl_1.8_gguf/`（sha256：模型 `01583c92…f4afac`；mmproj `7562bdda…76ab567`）。仓库 README 给出的 llama-server 启动参数与 `docs/version3.x/pipeline_usage/PaddleOCR-VL.md` 3.1.3 一致（客户端 `--vl_rec_backend llama-cpp-server --vl_rec_server_url .../v1 --vl_rec_api_model_name PaddleOCR-VL-1.8-0.9B`；PaddleX 客户端以 PNG data-URL、`temperature=0`、`max_tokens=PADDLEOCR_VL_MAX_NEW_TOKENS` 调 `/v1/chat/completions`）。

**llama.cpp 构建**：llama.cpp release **b11901** Windows CUDA 12.4 zip（`llama-b11901-bin-win-cuda-12.4-x64.zip`，解压到 `C:/paddleocr-vl/llama/llama-b11901-cu124/`），并从 venv 复制 `cudart64_12.dll` / `cublas64_12.dll` / `cublasLt64_12.dll` 到该目录（zip 不自带 CUDA runtime；`C:/models/minicpm-ocr/llama` 的 CUDA 13.4 构建因无 CUDA 13 runtime `--list-devices` 为空；`mineru_llama_cpp` 自带的是 Vulkan 构建，未用于本次 CUDA 数据）。

**启动命令**（端口 18610，避开 18499/18500/18599/7861/8080）：

```bat
cd C:\paddleocr-vl\llama\llama-b11901-cu124
llama-server.exe --model C:/paddleocr-vl/models/paddleocr_vl_1.8_gguf/PaddleOCR-VL-1.8-GGUF.gguf ^
  --mmproj C:/paddleocr-vl/models/paddleocr_vl_1.8_gguf/PaddleOCR-VL-1.8-GGUF-mmproj.gguf ^
  --alias PaddleOCR-VL-1.8-0.9B --n-gpu-layers 99 --host 127.0.0.1 --port 18610 ^
  --ctx-size 16384 --parallel 1 --temp 0
```

- 服务就绪 ~15 s（首次 CUDA 初始化）；加载后整卡 4.95–5.06 GB（server 自身 ≈2.6 GB：BF16 0.9B 权重 + mmproj + 16k KV）。
- **首次请求额外 ~11 s**（POC 首日实测：首图编码/CUDA graph 预热，仅 server 进程内第一次；`llama-server` 日志 task0 `prompt eval 11025 ms / 167 tok`，后续 prompt eval ~20 ms/块、eval ~80–600 tok/s）。item 26 重启同一 server 后首请求未复现该 11 s（run1 predict 5.2 s vs warm 4.24 s，仅 +1 s）——按最坏情况保留该预留。
- 适配器用法（现有 `--vl-backend` 透传，无需新参数；本次未改其校验逻辑）：

```bat
C:\paddleocr-vl\venv\Scripts\python.exe paddleocr_ir\cli.py --input <pdf> --output-dir <dir> ^
  --vl-backend llama-cpp-server --vl-server-url http://127.0.0.1:18610/v1 ^
  --vl-api-model-name PaddleOCR-VL-1.8-0.9B [--stats-json stats.json]
```

**实测结果**（`samples/perf_poc/llama_*`；`llama_compare.json` 为汇总）：

| 文档/模式 | 总耗时 | 1.8 阶段（init / 3 页 or 1 页 predict） | 表 worker（wall，含 init） | 整卡峰值 1.8 阶段 | 表 worker 阶段整卡峰值 | cells |
| --- | --- | --- | --- | --- | --- | --- |
| 发票 native 基线（复测，冷 init/热 init） | 41.6 / **35.8 s** | 10.5 / 5.2 + 19.8 s（10.65/6.04/3.11） | 10.0 s（init 7.7；0.87/0.35） | 13.3–13.7 GB | 9.4–9.5 GB | 53 |
| 发票 llama（server 冷启动首跑） | 33.7 s | 4.7 + 17.5 s（14.92/1.56/1.04；含首块 11 s 预热） | 10.6 s（init 8.1；1.07/0.47） | **6.04 GB** | 8.58 GB | 53 |
| 发票 llama（warm server） | **19.9 s** | 4.7 + **4.2 s**（2.19/1.17/0.86） | 10.3 s（init 7.9；1.03/0.47） | **6.16 GB** | 8.63 GB | 53 |
| 发票 llama 快档 `--no-cells --no-polygons` | **9.87 s** | 5.2 + 4.2 s | — | **6.18 GB** | — | 0 |
| 运单 native 基线（复测） | 66.2 s | 5.1 + 49.0 s | 11.6 s（init 8.2；0.72/1.77） | 14.2 GB | 9.5 GB | 98 |
| 运单 llama（warm server） | **22.3 s** | 4.6 + **6.6 s** | 10.6 s（init 7.6；0.54/1.50） | **6.16 GB** | 9.18 GB | 98 |
| 运单 llama 快档 `--no-cells --no-polygons` | **11.4 s** | 4.6 + 6.6 s | — | **6.25 GB** | — | 0 |

（native 复测整卡峰值 13.3–14.2 GB 含桌面基线 2.4 GB → 1.8 增量 ~10.9–11.9 GB；llama 模式整卡 6.0–6.3 GB = 桌面 2.4 + llama-server ~2.6 + 客户端 layout/后处理 ~1.0–1.3 GB。）

**IR 一致性（llama warm vs native 复测）**：
- 发票：blocks 48/48 同 id、同 type（bbox 平均 IoU 1.0）；文本 44/48 完全一致，平均相似 0.9974，最小 0.913（p1-b16 `LAWNITZANA 1 B.P.7` vs `LAWNITIANA B.P.7`；p1-b15 `Rubber/Usine de la Wantzenau` vs `Rubbe/Mantzenau`，均属 llama 侧反而更准/更错各半）；tables 网格 HTML **2/2 完全相同**（p0-t0 6×7；p2-t0 4×9、rot 270° 保持）；`html_vl18` p2-t0 相同、p0-t0 仅 colspan 表达差异（sim 0.987）；table_cells **53/53 文本/bbox 完全一致**；`capabilities` 相同；`postprocess_markdown` 相同；`markdown` 因上述 4 块文本略不同。
- 运单：blocks 4/4 同 id/type（IoU 1.0）；文本 2/4 完全一致，p0-b3 footnote 0.936（波兰变音符更好），大表块 p0-b2（整页表单）`html_vl18` sim 0.386（llama 输出明显短，内容不同）；grid HTML 2/2 相同、table_cells **98/98 一致**、rot 0°；`capabilities` 相同。
- 校验：我们的 `schema.validate_ir` 与 MinerU `validate_ir()` 对 4 个 llama 输出（含 2 个快档）均 **0 error**；`capabilities` 与 native 相同、cells 53/98、p2-t0 4×9/270° 不变。

**目标线评估（发票 3 页 ≤ ~15 s、峰值 ≤ ~12 GB）**：
- 显存：**达标**（整卡峰值 6.0–6.3 GB；即便与本地 14B LLM（Q4 ~9–10 GB）同卡，server 2.6 GB + 客户端 ~1.2 GB 也远低于 24 GB）。
- 时间：**整条 CLI warm 19.9 s 未达 ≤15 s**（差 ~5 s）；分解：1.8 init 4.7 s + render 0.2 s + VLM predict **4.2 s** + restructure 0.2 s + 表 worker 10.3 s（其中子进程 init 7.9 s）+ 校验/写盘 ~0.5 s。达成部分：VLM 阶段 19.8→4.2 s（4.7×）；`--no-cells --no-polygons` 快档 9.87 s 达标；若服务常驻并预热（pipeline 预载 + server 已热身，不含表 worker init）估算 ≈ 4.2 + 0.2 + 10.3（仍每次起表 worker）≈ 14.7 s，处于边缘。未达原因：真 VLM 时间已极低，瓶颈转为**固定开销**——表格 worker 子进程加载表管线 ~7.6–8.1 s（不变）与客户端加载 PP-DocLayoutV4/paddle ~4.7 s；llama-server 冷启动首跑再加 ~11 s 预热。后续若要 ≤15 s 全功能，需要常驻表 worker/常驻服务（缓存管线）或并行化，不在本次 POC 范围。
- 其它后端说明（未实测）：vLLM/SGLang/FastDeploy 在 Windows 原生不可用（需 Docker/WSL/Linux）；`transformers` 引擎需 HF 可达且装栈，预期不会优于 native。

### 7.2 PP-OCRv6 单元格文本 `--ocr-engine ppocrv4|ppocrv6`

- 开关：`cli.py --ocr-engine ppocrv6|ppocrv4`（item 25 POC 时默认 `ppocrv4`；**item 26 起默认 `ppocrv6`**，`ppocrv4` 保留回退）→ `runner` 校验并写入 `raw/table_manifest.json`（`ocr_engine`/`ocr_models`）与 `doc.options.ocr_engine`、`run_stats.ocr_engine/ocr_models/table_recognition.ocr_engine/ocr_models`；`table_worker.py` 在 `TableRecognitionPipelineV2(...)` 上仅对 v6 传 `text_detection_model_name="PP-OCRv6_medium_det"`、`text_recognition_model_name="PP-OCRv6_medium_rec"`（paddleocr 3.8 自带，模型缓存 `~/.paddlex/official_models/PP-OCRv6_medium_{det,rec}`）；v4 路径不传任何覆盖（管线默认 `PP-OCRv4_server_det` + `PP-OCRv4_server_rec_doc`）。cells 检测/网格/HTML/旋转逻辑完全复用。
- 命令：在上面的 CLI 命令加 `--ocr-engine ppocrv6`；结果另存 `samples/ocr_engine_v6/{invoice1,waybill1}/`（完整输出）与 `compare_v4_v6.json`。

| 文档 | v4 总耗时 / 1.8 predict / 表 worker（init + 表） / 整卡峰值 / worker 峰值 | v6 总耗时 / 1.8 predict / 表 worker / 整卡峰值 / worker 峰值 |
| --- | --- | --- |
| 发票1 | 35.8 s / 19.79 s / 9.94 s（7.72 + 0.87/0.35） / 13.66 GB / 9.43 GB | 36.5 s / 20.75 s / 9.70 s（7.53 + 0.88/0.32） / 13.91 GB / 8.94 GB |
| 提运单1 | 66.2 s / 49.01 s / 11.62 s（8.20 + 0.72/1.77） / 14.24 GB / 9.48 GB | 66.7 s / 50.60 s / 10.50 s（7.48 + 0.59/1.48） / 14.49 GB / 9.11 GB |

→ 增量耗时在噪声内（表 OCR 仅占表 worker 的 ~1 s 内；VLM 阶段与 `--ocr-engine` 无关；两次 v6 发票曾出现 predict 35 s 的瞬时争用，第三次复测回复 20.75 s 且输出逐字节相同）。显存无实质增量（v6 det/rec 模型与 v4 量级相当）。

**逐格文本差异**：发票 53 格中 41 格相同（其中 17 格两者皆空），12 格不同（全部为 v6 更规范/补齐）：如 `Marks&Numbers`→`Marks & Numbers`、`NetWeight KG`→`Net Weight KG`、`CONTAINER NC`→`CONTAINER NO:`、`Krynac@4975F`→`Krynac® 4975 F`、以及 v4 空而 v6 识别出 `24,358.225`（p0-t0-r4c2）。运单 98 格中 53 格相同（45 皆空），45 格不同：v6 改善了空格/标点/波兰变音符（`CICU8733994 - 45G1 (32.500)`、`Oświadczam, że…`）并填出个别数值，但也变差 2 格（如 p0-t1-r14c16 `3Ha`→`3`，参考 `3HH`；p0-t1-r34c9 `93.506`→`93.50`）且多处西里尔小字两者都不可读；整体 v6 更好但非全面胜出。

**与 MinerU 参考（basic，`ocr_ir.json`）的同源一致率**（按页 + cell bbox IoU≥0.3 一对一匹配，两份匹配集合相同）：

| 文档 | 匹配格 | v4 raw_sim mean / median / ≥0.8 / ≥0.5 / exact | v6 raw_sim mean / median / ≥0.8 / ≥0.5 / exact | 逐格 v6 更好 / v4 更好 / 持平 |
| --- | --- | --- | --- | --- |
| 发票1 | 53/53 | 0.9570 / 1.0 / 50 / 52 / 39 | **0.9877 / 1.0 / 51 / 53 / 49** | **12 / 0 / 41** |
| 提运单1 | 64/98（34 格因网格不同 36×19 vs 参考 37×10 无法匹配，两版相同） | 0.7088 / 0.9494 / 35 / 47 / 31 | **0.7960 / 1.0 / 43 / 57 / 35** | **19 / 2 / 43** |

**同源 HTML 并表**：`tables[].html`（网格）4/4 表都随 cell 文本变化（`grid_html_equal=false`，n_row/n_col 与 cells 不变）；`tables[].html_vl18` 4/4 与 v4 完全相同。

**Jev 对比**：按要求在测量时探测 `http://127.0.0.1:18500`——**连接失败（服务未运行）**，故 Jev 打分对比跳过并在此注明（18599 在线但为 systemone 路线，不替代 18500 SDK）。由于 grid HTML 候选文本已变化，若后续 18500 上线可重跑 `jev_prepare + jev_score` 评估。

**结论**：`--ocr-engine ppocrv6` 在两份样例上**有提升**（发票 12 格变化全部更优、MinerU 相似度 +0.031、exact +10 格；运单 +0.087、exact +4 格，但 2 格回退且小字仍差）；成本可忽略。**item 26 经 MinerU 侧 go 后已设为默认（`ppocrv4` 可回退）**，详见 §7.4。

### 7.3 PP-StructureV3 行级坐标 `--line-polys`（POC）

- 实现：新增 `paddleocr_ir/line_worker.py`（独立子进程，1.8 父进程释放后运行，避免显存叠加）：`PPStructureV3(use_doc_orientation_classify=False, use_doc_unwarping=False, use_textline_orientation=False, use_seal_recognition=False, use_table_recognition=False, use_formula_recognition=False, use_chart_recognition=False, use_region_detection=False, text_detection_model_name="PP-OCRv6_medium_det", text_recognition_model_name="PP-OCRv6_medium_rec", device=...)`；每页输出 `raw/line_p{idx}.json`（`dt_polys_px` 4 点行框 + `rec_texts` + `rec_scores`，页面图像像素帧）。`runner.run_line_recognition` 调度并读回；`adapter.attribute_line_polys` 纯 Python 归属：
  1. pass1：行框中心落在文本类块 bbox 内（或行框面积 ≥50% 被块 bbox 覆盖）→ 归属该块（多块取最小面积）；
  2. pass2：针对块文本行未被 pass1 覆盖的情况（含 bbox 只框首行），在邻近未归属行中按 `line_text_match_score≥0.7`（去非字母数字后完全相等/包含/相似）匹配块文本行；邻近条件：同行（纵重叠 ≥50% 且横距 ≤max(120px, 3×块高)）或同列（横重叠 ≥50% 且纵距 ≤max(60px, 2×块高)）；若该行被另一块"主张"（其自身文本行能匹配该行）则不抢；若在空文本邻块内且该块不主张 → 回收（记 `lines_reassigned_pass2`）；
  3. 块内按阅读序（行中心 y 按 12 px 分桶，同桶按 x）输出归一化 4 点行多边形列表 → `blocks[].line_polygons`（文本类块 list，非文本类块 null）；`doc.line_polys` 记统计；`doc.options.line_polys=true`；`--from-raw` 可从 `raw/line_p*.json` 重建。
- 产物/口径：**不修改** `blocks[].bbox/polygon/geometry_flags/tables/table_cells`；`capabilities` 不变（未新增 capability 键）。可选 IR 扩展字段 `blocks[].line_polygons`：我们 `schema.validate_ir` 已做类型/多边形/非文本块非空校验；MinerU `validate_ir()` 实测 0 error（容忍未知字段）但**尚未登记/消费**，用于补全坐标或渲染前需在 MinerU 侧登记（如 capability/字段声明）。
- 命令：`cli.py --input <pdf> --output-dir samples/line_polys/<doc> --line-polys --stats-json ...`（可与 `--no-cells` 叠加，已验证 `--pages 3 --no-cells --line-polys`）。

**实测（发票1，3 页）**：`samples/line_polys/invoice1/`（含 `raw/line_p*.json`）与 `line_polys_report.json`：
- 耗时/显存：line worker init **4.86 s** + 页面 0.98/0.33/0.23 s（88/35/30 行，共 153 行）= wall **7.00 s**；总耗时 35.8→**42.9 s**（+7.0 s）；line worker 阶段整卡峰值 **10.77 GB**（基线 ~2.6 GB；比 1.8 阶段 13.7 GB 低，未超过 12 GB 线；含父进程释放后残留缓存）；1.8 阶段 predict 19.74 s（无变化）。
- 归属统计：153 行有效；pass1 67 行；pass2 5 行（**全部 5 行为回收**：来自 1.8 的空文本块 `p0-b12`、`p1-b12`、`p1-b13`、`p1-b14`、`p1-b18`）；文本类块 38 个（33 个非空文本块 + 5 个空文本块）；有行框的块 33 个（即全部非空文本块；空文本块 line_polygons=[]）。
- **三个 `bbox_shorter_than_content` 块全部解决（7/7 行）**：

| 块 | 原 bbox px（高） | 块文本（期望行） | 找回行框数 | 行文本（PP-OCRv6 rec） | 文本匹配分 | 补全后外接框 px（高） |
| --- | --- | --- | --- | --- | --- | --- |
| p0-b11 | [230,1933,432,1963]（h=30） | `Condition of delivery` / `FCA La Wantzenau` | **2/2** | 2 行逐字一致；第 2 行在 bbox 右侧同行（x 492–689） | 1.0, 1.0 | [232,1933,689,1962]（h=29，宽 202→457） |
| p1-b11 | [225,1187,632,1215]（h=28） | `ATTN: INT'L DEPT. BILLS SECTION IB-1` / `TEL: +886-2-2581-7111 FAX:+886-2-2567-1907` / `A/C No.: 27108000004897` / `SWIFT : SCSBTWTP` | **4/4** | 4 行（与期望仅空格差异：`TEL:+…`、`SWIFT:SCSBTWTP`） | 1.0×4 | [229,1189,686,1284]（h=95，纵向覆盖 bbox 下方 3 行） |
| p1-b17 | [227,1424,503,1454]（h=30） | `La Wantzenau, 12/03/2026` / `ARLANXEO Emulsion Rubber France S.A.S` | **2/2** | 2 行（第 2 行 OCR 为 `ARLANXEO Emulsior/Rubber France S.ATS`） | 1.0, 0.952 | [230,1429,647,1483]（h=54） |

- 结论：**能解决**——PP-StructureV3 的 `dt_polys` 行框 + 文本匹配/邻近归属能完整找回 3 个 flagged 块的多行内容（行数与块文本一致、文本高度吻合），union 外接框与内容范围相符（p0-b11 需向右扩列、p1-b11 需向下扩 3 行、p1-b17 需下扩 1 行）；`line_polygons` 可直接作为行级坐标供后续补全块 polygon/bbox 或区域渲染。该 POC 下 `geometry_flags` 仍保留（仅标记不改坐标）。
- 局限：①运单1 无文本类块（`table_caption/table/table_footnote`），148 行未归属，`--line-polys` 对运单为 no-op（表格块内行级坐标不属于本 POC 范围）；②6 个文本块行框数与块文本行数不等（VLM 合并/换行：p0-b7 6 vs 4、p0-b8 2 vs 1、p1-b2 6 vs 5、p1-b3 2 vs 1、p1-b19 4 vs 3、p1-b20 1 vs 2），重写块坐标前需制定取舍规则；③空文本块（1.8 版面多切出的块）行框被回收后为 `[]`，若后续要看空块行框需另定共享策略；④PP-StructureV3 最小配置仍加载 PP-DocLayout_plus-L（仅取 OCR 行框）；⑤字段需 MinerU 登记。
- 产物：`samples/line_polys/invoice1/`、`samples/line_polys/waybill1/`、`line_polys_report.json`、`*_stats.json`。

### 7.4 item 26：`--ocr-engine` 默认 v6 + 初始化开销优化（slim 组件化 / 常驻表 worker 18621，2027-01-01）

**1) 默认改 ppocrv6 + 样例重跑**
- `cli.py --ocr-engine` 默认由 `ppocrv4` 改为 **`ppocrv6`**（`--ocr-engine ppocrv4` 可回退）；`runner.normalize_ocr_engine(None)=="ppocrv6"`，`table_worker.DEFAULT_OCR_ENGINE="ppocrv6"`；`cells_cli` 增 `--ocr-engine`（默认 ppocrv6，manifest 透传）；记录位置：`doc.options.ocr_engine`、`run_stats.ocr_engine/ocr_models`、`raw/table_manifest.json`、`table_run_stats.ocr_engine/ocr_models/pipeline_impl`。
- 样例重跑命令（native 1.8，默认参数，slim 子进程；`--stats-json samples/ir/<doc>_stats_item26.json`）：
  `cli.py --input 发票1.pdf --output-dir samples/ir/invoice1_cells_rot`、`--input 提运单1.pdf --output-dir samples/ir/waybill1_cells_rot`。
- 结果：`invoice1_cells_rot` 34.5 s（init 5.18 + predict 20.27；表 worker init 6.25 + 0.83/0.37 = wall 8.37 s；整卡峰值 13.5 GB / worker 8.0 GB）；`waybill1_cells_rot` 63.1 s（predict 48.5；表 worker init 6.32 + 0.55/1.30 = wall 9.07 s；峰值 14.5 GB / worker 8.2 GB）。
- 新 sha1：`samples/ir/invoice1_cells_rot/ocr_ir.json` = `67a879141d23…`（旧 v4 备份 `samples/ir_v4_backup/invoice1_cells_rot` = `f45e79e9dd54…`）；`waybill1_cells_rot/ocr_ir.json` = `701c3c77c8f2…`（旧 `e61ae49fcaeb…`）。已同步 `.orca/ir-samples/{invoice1_cells_rot,waybill1_cells_rot}`（sha1 相同）；两套 IR 在 `schema.validate_ir` 与 MinerU `validate_ir` 均 **0 error**。
- 与 v4 备份差异：cells 文本 12/53（发票）、45/98（运单）变化；`tables[].html`（grid）2/2 表变化；`html_vl18`、blocks、tables bbox/n_row/n_col/rotation、table_cells bbox、capabilities、markdown、postprocess_markdown 完全一致；与 POC v6 产物（`samples/ocr_engine_v6/`）**逐字段一致**（cells 53/53、98/98，HTML 全同）。`samples/cells_module/*` 也已用 v6 默认重跑并同步 `.orca/cells-module-samples`（与主样例 17/17、36/36、98/98 一致）。

**2) 表 worker 初始化优化：slim 组件化管线**
- PaddleX `_TableRecognitionPipelineV2.__init__` 会无条件加载 `SLANeXt_wired/SLANeXt_wireless`（698 MB），但 cells→HTML 路径（`use_wired/wireless_table_cells_trans_to_html=True` 且 e2e=False）从不调用它们。新增 `table_worker.build_slim_pipeline()`：取 `load_pipeline_config("table_recognition_v2")` 副本，关 doc preprocessor/layout detection，按 `--ocr-engine` 设 GeneralOCR det/rec 模型名，子类化 `_TableRecognitionPipelineV2` 只跳过两个 SLANeXt 的 `create_model`；其余（`PP-LCNet_x1_0_table_cls` + `RT-DETR-L_wired/wireless_table_cell_det` + GeneralOCR det/rec + PaddleX 原后处理）完全复用；任何异常回退公共 `TableRecognitionPipelineV2`。`stats.table_recognition.pipeline_impl="slim_components"`。
- init 实测（one-shot worker，含 paddlex import）：**6.25–6.32 s**（原 v6 全量 7.5–8.2 s）；明细：paddlex import 1.8 + table_cls 1.20 + RT-DETR wired 1.29 + wireless 1.27 + GeneralOCR ~0.8；方向模型另 0.33–0.35 s。slim 子进程整卡峰值 8.0–8.2 GB（原 8.9–9.1 GB）。
- 对拍：`samples/ocr_engine_v6/*/raw/table_*.json` 4/4 表（invoice p0-t0/p2-t0、waybill p0-t0/p0-t1）的 `table_res`（cell_box_list/pred_html/table_ocr_pred）与 `rotation` **逐字段完全相等**（`samples/perf_poc/parity_slim/`）。

**3) 常驻表 worker（`table_worker.py --serve`）+ 适配器 `--table-worker-url`**
- 启动：`C:\paddleocr-vl\venv\Scripts\python.exe paddleocr_ir\table_worker.py --serve --host 127.0.0.1 --port 18621 --device gpu:0`（stdlib `ThreadingHTTPServer`，请求串行：`GET /health`、`POST /run`（body 同 table manifest，含 `tables/ocr_engine/stats_path`）→ `{ok, records, stats, wall_seconds}`；每条 table 仍写 `raw_path`）。首个请求懒加载 slim 管线（init 6.607 s 含方向模型 0.349 s），之后同 engine 复用（`pipeline_cached=true`，init≈0）。
- 适配器：`cli.py ... --table-worker-url http://127.0.0.1:18621` 或 `auto`（探测默认 `http://127.0.0.1:18621/health`，1 s 超时）；默认不传仍是每次起子进程；显式 URL 不可达/请求失败自动回退子进程并 warning；`stats.table_recognition.worker_mode/pipeline_impl/pipeline_cached/worker_url/init_seconds` 记录。
- 实测（llama-server 18610 warm + 常驻表 worker 18621 已 warm；默认 v6；整卡显存=桌面 2.6 GB + llama ~2.6 GB + 常驻 worker ~1.5–1.9 GB + 客户端 ~1.2 GB）：

| 场景 | 总耗时 | 分解 | 整卡峰值 | 结论 |
| --- | --- | --- | --- | --- |
| 发票 llama warm + 常驻表 worker（首轮 run1） | **11.30 s** | init 4.70 + render 0.19 + predict 5.22（2.69/1.50/1.02）+ restructure ~0.2 + 表 HTTP 0.72（0.37+0.34） | 7.86 GB | ≤15 s ✅ |
| 发票 llama warm + 常驻表 worker（run2） | **10.11 s** | init 4.60 + render 0.17 + predict 4.24（2.19/1.20/0.85）+ restructure 0.21 + 表 HTTP 0.56（0.38+0.17）+ 杂项 ~0.3 | 7.96 GB | ≤15 s ✅ |
| 发票 llama warm + `--table-worker-url auto` | **10.26 s** | init 4.74 + predict 4.24 + 表 HTTP 0.55 | 7.98 GB | auto 正常解析到 18621 ✅ |
| 运单 llama warm + 常驻表 worker | **13.54 s** | init 4.93 + render 0.09 + predict 6.78 + 表 HTTP 1.50（0.06+1.41） | 7.84 GB | ≤15 s ✅ |
| 发票 llama warm + slim 子进程（无常驻） | 18.49 s | init 4.68 + predict 4.28 + 表 wall 8.79（init 6.45 + 0.99/0.37） | 8.02 GB（含空闲常驻 worker + llama） | ❌（>15 s） |
| 发票 native + 常驻表 worker | 26.64 s | init 5.15 + predict 20.26 + 表 HTTP 0.53 | 17.83 GB（native 与 llama/worker 同卡；worker 阶段峰值 10.9 GB） | native VLM 占主导 |

- 空闲显存（llama 18610 + 常驻表 worker 18621，无任务）：整卡 **6.6–7.1 GB**（桌面基线 2.6 + llama 2.6 + 常驻 worker 1.4–1.9 GB）。作为对照，slim 子进程一次性模式运行表阶段整卡峰值 8.0–8.2 GB（桌面 2.6 + 表模型 ~5.4 GB）。
- **目标评估（发票 3 页 ≤15 s、≤12 GB，llama-cpp-server 常驻 warm）**：**达成**——10.1–11.3 s，整卡峰值 7.9–8.0 GB（较 POC 19.9 s / 6.2 GB 提速 2.0×、显存 +1.8 GB 来自常驻 worker）；运单 13.5 s 也 ≤15 s。分解中剩余固定开销：客户端 init 4.6–4.9 s（paddle import 0.92 + paddlex import 1.63 + paddleocr 0.08 + `PaddleOCRVL(...)` 构造 2.18 s，含 PP-DocLayoutV4 加载）+ VLM predict 4.2 s；表阶段已降至 0.56 s。
- 测完已停止 llama-server(18610) 与常驻 worker(18621)，端口空闲、GPU 回到桌面基线 ~2.6 GB。

### 7.5 item 28 回归（issue #8 新默认，vl_gguf warm）

- 环境：llama-server 18610（已 warm）+ 常驻表 worker 18621（slim_components, cached）+ 桌面基线 ~2.6 GB；默认参数（v6, chart/seal on, doc-orientation auto）。
- 发票1：run1 10.25 s / run2 **10.09 s**（init 4.74 + render 0.18 + predict 4.22 [2.13/1.23/0.87] + restructure ~0.2 + 表 HTTP 0.52），整卡峰值 **8.18–8.25 GB**，cells 53，p2 4×9/270°，doc angles [0,0,270]；与 item 26 基线 10.11 s / 7.96 GB 基本持平（+0.4 GB 来自 seal/doc 识别与 worker 缓存）。
- 运单1：**13.14 s**（predict 6.60 + 表 HTTP 1.49 [0.06/1.41]），整卡峰值 8.18 GB，cells 98。
- 结论：vl_gguf warm ≤15 s / 整卡 ≤12 GB 不回退。
