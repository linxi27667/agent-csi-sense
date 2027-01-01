# agent-csi-sense

基于 [ruvnet/RuView](https://github.com/ruvnet/RuView)（MIT）调研吸收的独立 Python (`uv`) Wi-Fi CSI 空间感知与生命体征监测底座（**v0.4.0**），面向 **ESP32-S3 / ESP32-C6 / ESP32-P4 AIoT** 与 **Esp32_Yinling_Care（银龄守护智慧养老）** 场景，提供空房间环境标定与 C 固件配置头导出、多节点置信度融合与误报抑制、离线回放/合成仿真、信号预处理、存在/呼吸/心率/动作/跌倒检测、多场景离线评估基准引擎、零外部 CDN 本地实时看板（含真值区间标注与数据集导出）、ESP-IDF C 推流参考固件、实时串口/UDP 接入契约，以及 CLI + Stdio MCP Server。

- **零 CDN 在线概览与基准看板**：[https://linxi27667.github.io/agent-csi-sense/](https://linxi27667.github.io/agent-csi-sense/)

> **数据源与非医疗免责声明（诚实性红线）**
>
> - 本项目**严格区分数据源类型**：`real_hardware`（看板徽标 `LIVE_ESP32`，仅限显式确认物理硬件流）、`synthetic`（看板徽标 `SIMULATED`，合成仿真）、`replay_synthetic` / `replay_hardware` / `replay_unknown`（看板徽标 `REPLAY`，离线回放或未校验 UDP 流）。
> - 所有检测输出、基准报告、API 响应与看板状态默认携带 `data_source`、`is_simulated_or_unverified` 与 `clinical_grade: false`。
> - 本工具为**非医疗级算法原型与工程底座**；在未完成与医用/参考设备的配对真值标定前，严禁将其输出作为医疗诊断依据或唯一紧急呼救触发源，也不得将合成/回放指标冒充真实硬件实测结果。

## 核心能力（v0.4）

1. **空房间环境标定档案与 ESP-IDF C 配置头一键导出 (`agent_csi_sense.calibration` + `csi-sense calibrate` / `export-firmware-config`，v0.4 新增)**
   - 从空房间采集数据计算持久化 `calibration.json`：每子载波静态杂波基线（`static_clutter_amplitude`）、MAD 噪声底（`amplitude_noise_floor` / `phase_noise_floor`）、可用子载波掩码（`active_subcarrier_mask`）、环境 SNR 等级（`A` / `B` / `C` / `D`）、自适应存在/动作/跌倒/静止门限，以及标准 IEEE CRC32 完整性校验码（`profile_crc32`）。
   - 无缝接入 `analyze --calibration`、`detect-events --calibration`、`serve --calibration` 与 `benchmark --calibration`，启动即注入静态杂波基线并屏蔽低信噪比子载波。
   - 一键导出可直接并入 `firmware/esp32_csi_udp_sender/` 编译的零告警 C11 头文件 `csi_calibration_config.h`（通过主机 GCC `-std=c11 -Wall -Wextra -Werror` 与 Python 端逐字段 + CRC32 互通单测）。

2. **多节点时间对齐置信度融合与跌倒误报抑制 (`agent_csi_sense.fusion` + `csi-sense fuse`，v0.4 新增)**
   - 支持 2+ 台同步 ESP32 CSI 节点（多文件或单文件按 `node_id` 拆分）按时间窗口投票与 SNR 加权置信度融合。
   - **跌倒法定票数门控（`--min-fall-quorum`）**：跨节点时间窗内需多节点佐证才触发 `fused_fall_detected` / `fused_post_fall_stillness`，单节点局部扰动自动收敛为 `suppressed_falls` 并输出误报抑制比（`fall_false_alarm_suppression_ratio`），显著降低单节点跌倒误报，同时以 SNR 加权与节点一致性（`node_coherence`）提升存在与呼吸/心率可靠性。

3. **多场景离线评估基准引擎 (`agent_csi_sense.benchmark` + `csi-sense benchmark`)**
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

6. **CLI 与 Stdio MCP Server（8 工具）**
   - CLI 子命令：`doctor`、`simulate`、`calibrate`、`export-firmware-config`、`analyze`、`detect-events`、`fuse`、`decode-frame`、`listen-udp`、`serve`、`benchmark`、`mcp`。
   - MCP 工具（零重依赖标准库 JSON-RPC 2.0）：`csi_doctor`、`csi_simulate`、`csi_calibrate`、`csi_analyze`、`csi_detect_events`、`csi_fuse_nodes`、`csi_decode_frame`、`csi_benchmark`。

## 快速上手

```bash
uv sync --extra dev

# 1. 环境与协议自检
uv run csi-sense doctor

# 2. 空房间标定 + 导出 ESP-IDF C 配置头
uv run csi-sense simulate --scenario empty --duration 12 --output empty_room.jsonl
uv run csi-sense calibrate --input empty_room.jsonl --output calibration.json --export-header csi_calibration_config.h
uv run csi-sense export-firmware-config --calibration calibration.json --output csi_calibration_config.h

# 3. 挂载标定档案运行分析 / 实时看板 / 多节点置信度融合
uv run csi-sense simulate --scenario eldercare_demo --node-id 1 --output node1.jsonl
uv run csi-sense simulate --scenario eldercare_demo --node-id 2 --seed 43 --output node2.jsonl
uv run csi-sense analyze --input node1.jsonl --calibration calibration.json
uv run csi-sense fuse --inputs node1.jsonl node2.jsonl --calibration calibration.json --min-fall-quorum 2

# 4. 运行 7 场景确定性离线评估基准并生成零 CDN HTML+SVG 报告
uv run csi-sense benchmark --out-html benchmark_report.html --out-json benchmark_report.json

# 5. 启动本地离线实时看板（含真值区间标注与 JSONL 数据集导出）
uv run csi-sense serve --source simulate --scenario eldercare_demo --calibration calibration.json --speed 1.0 --port 8765
# 浏览器打开 http://127.0.0.1:8765

# 6. 接入物理 ESP32-S3/C6 UDP 实时流（仅在确认为真机时加 --origin-verified-hardware -> LIVE_ESP32）
uv run csi-sense serve --source udp --udp-host 0.0.0.0 --udp-port 5005 --calibration calibration.json --origin-verified-hardware

# 7. 重新生成 GitHub Pages 零 CDN 展示页
uv run python scripts/build_docs_page.py

# 8. 代码检查与离线单测（含 C 固件协议与标定头文件逐字节互通）
uv run ruff check .
uv run pytest -v

# 9. 启动 Stdio MCP Server（8 工具）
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
