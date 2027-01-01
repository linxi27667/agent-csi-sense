# agent-csi-sense

基于 [ruvnet/RuView](https://github.com/ruvnet/RuView)（MIT）调研吸收的独立 Python (`uv`) Wi-Fi CSI 空间感知与生命体征监测底座（**v0.3.0**），面向 **ESP32-S3 / ESP32-C6 / ESP32-P4 AIoT** 与 **Esp32_Yinling_Care（银龄守护智慧养老）** 场景，提供离线回放/合成仿真、信号预处理、存在/呼吸/心率/动作/跌倒检测、多场景离线评估基准引擎、零外部 CDN 本地实时看板（含真值区间标注与数据集导出）、ESP-IDF C 推流参考固件、实时串口/UDP 接入契约，以及 CLI + Stdio MCP Server。

- **零 CDN 在线概览与基准看板**：[https://linxi27667.github.io/agent-csi-sense/](https://linxi27667.github.io/agent-csi-sense/)

> **数据源与非医疗免责声明（诚实性红线）**
>
> - 本项目**严格区分数据源类型**：`real_hardware`（看板徽标 `LIVE_ESP32`，仅限显式确认物理硬件流）、`synthetic`（看板徽标 `SIMULATED`，合成仿真）、`replay_synthetic` / `replay_hardware` / `replay_unknown`（看板徽标 `REPLAY`，离线回放或未校验 UDP 流）。
> - 所有检测输出、基准报告、API 响应与看板状态默认携带 `data_source`、`is_simulated_or_unverified` 与 `clinical_grade: false`。
> - 本工具为**非医疗级算法原型与工程底座**；在未完成与医用/参考设备的配对真值标定前，严禁将其输出作为医疗诊断依据或唯一紧急呼救触发源，也不得将合成/回放指标冒充真实硬件实测结果。

## 核心能力（v0.3）

1. **多场景离线评估基准引擎 (`agent_csi_sense.benchmark` + `csi-sense benchmark`，v0.3 新增)**
   - 确定性评估 **7 类标准化合成场景**：`empty_room`、`static_presence`、`slow_breathing`（10 BPM）、`fast_breathing`（24 BPM）、`walking`、`fall_stillness`（跌倒+静止确认）、`false_alarm_disturbance`（门撞击脉冲/摆动/宠物低幅扰动）。
   - 实算核心指标：**存在检测 Accuracy / Precision / Recall / F1**、**呼吸率 MAE / RMSE / Coverage**、**跌倒检测 Precision / Recall / F1 / FAR (/hr) / Detection Latency (s) / 跌倒后静止确认数**。
   - 严格保持诚实性契约（`data_source: "synthetic"`、`is_simulated_or_unverified: true`、`clinical_grade: false`），并一键生成 **零 CDN 单文件 HTML+SVG 评估报告**（`--out-html`）与 JSON 报告（`--out-json`）。

2. **零外部 CDN 本地实时看板 + 真值区间标注与数据集导出 (`dashboard.py` + `web/index.html`，v0.3 增强)**
   - 纯 Python 标准库 `ThreadingHTTPServer` + SSE (`/api/stream`)，前端为单文件自包含 HTML/CSS/Canvas（强制 `Content-Security-Policy` 零外链）。
   - **v0.3 真值标注闭环**：在实时采集或回放过程中支持在线标注 `empty` / `presence` / `walking` / `fall` / `breathing_ref` 区间（含参考 BPM 与备注），通过 `GET/POST/DELETE /api/labels` 实时同步并在动作能量图叠绘区间色带，通过 `GET /api/export-dataset`（支持 `?labeled_only=1`）一键下载带原始 I/Q + 真值标注 + 算法预测的 `csi_labeled_dataset.jsonl` 校准数据集。

3. **多格式协议解析与编码 (`agent_csi_sense.protocol`)**
   - 完整实现 RuView **ADR-018 / ADR-110** 二进制 CSI 帧（`0xC5110001`）、兄弟包魔数识别（`0xC5110002`–`0xC5110007`）、**ADR-081** 60 字节紧凑特征状态包（`0xC5110006` + IEEE CRC32）及 JSONL/CSV 读写。

4. **信号预处理与多子载波融合 (`agent_csi_sense.signal`) & 五维检测管线 (`agent_csi_sense.detectors`)**
   - 相位解缠绕、线性相位斜率去趋势、Hampel 异常值剔除、EMA 静态背景抑制、Top-K 敏感子载波筛选、极点钳位 2 阶 IIR 谐振带通。
   - 自适应施密特存在检测、0.1–0.5 Hz 呼吸率、0.8–2.0 Hz 心率（谐波抑制）、相位加速度跌倒+静止确认、Welford 在线生命体征异常检测。

5. **ESP-IDF C 推流参考固件 (`firmware/esp32_csi_udp_sender/`)**
   - 纯 C 打包层与 Python 侧通过 `tests/test_firmware_protocol_parity.py` 进行主机 GCC **逐字节互通校验**；声明：尚未在 ESP-IDF 实板上完成烧录验收。

6. **CLI 与 Stdio MCP Server（6 工具）**
   - CLI 子命令：`doctor`、`simulate`、`analyze`、`detect-events`、`decode-frame`、`listen-udp`、`serve`、`benchmark`、`mcp`。
   - MCP 工具（零重依赖标准库 JSON-RPC 2.0）：`csi_doctor`、`csi_simulate`、`csi_analyze`、`csi_detect_events`、`csi_decode_frame`、`csi_benchmark`。

## 快速上手

```bash
uv sync --extra dev

# 1. 环境与协议自检
uv run csi-sense doctor

# 2. 运行 7 场景确定性离线评估基准并生成零 CDN HTML+SVG 报告
uv run csi-sense benchmark --out-html benchmark_report.html --out-json benchmark_report.json

# 3. 启动本地离线实时看板（含真值区间标注与 JSONL 数据集导出）
uv run csi-sense serve --source simulate --scenario eldercare_demo --speed 1.0 --port 8765
# 浏览器打开 http://127.0.0.1:8765

# 4. 回放离线文件（徽标诚实显示 REPLAY / replay_synthetic）
uv run csi-sense simulate --scenario eldercare_demo --output demo.jsonl
uv run csi-sense serve --source replay --input demo.jsonl --port 8765

# 5. 接入物理 ESP32-S3/C6 UDP 实时流（仅在确认为真机时加 --origin-verified-hardware -> LIVE_ESP32）
uv run csi-sense serve --source udp --udp-host 0.0.0.0 --udp-port 5005 --origin-verified-hardware

# 6. 命令行分析与养老事件提取
uv run csi-sense analyze --input demo.jsonl
uv run csi-sense detect-events --input demo.jsonl

# 7. 重新生成 GitHub Pages 零 CDN 展示页
uv run python scripts/build_docs_page.py

# 8. 代码检查与离线单测（含 C 固件协议逐字节互通）
uv run ruff check .
uv run pytest -v

# 9. 启动 Stdio MCP Server
uv run csi-sense mcp
```

安装可选串口支持：

```bash
uv sync --extra serial
```

## 文档

- 零 CDN 展示页与基准结果：[docs/index.html](docs/index.html)
- 协议与线格式契约：[docs/ESP32_CSI_PROTOCOL.md](docs/ESP32_CSI_PROTOCOL.md)
- `Esp32_Yinling_Care` 集成指南：[docs/ESP32_YINLING_CARE_GUIDE.md](docs/ESP32_YINLING_CARE_GUIDE.md)
- ESP-IDF 参考固件说明：[firmware/esp32_csi_udp_sender/README.md](firmware/esp32_csi_udp_sender/README.md)
- 智能体技能说明：[skills/agent-csi-sense/SKILL.md](skills/agent-csi-sense/SKILL.md)
- 第三方许可与来源声明：[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)

## 许可

本项目基于 [MIT License](LICENSE) 开源；调研参考来源详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
