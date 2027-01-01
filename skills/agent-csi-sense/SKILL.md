---
name: agent-csi-sense
description: Wi-Fi CSI 空间感知与生命体征监测工具集（v0.4.0，基于 RuView 调研吸收）：空房间环境标定（calibration.json）与 ESP-IDF C 头文件导出（csi_calibration_config.h）、多节点置信度融合与跌倒误报抑制、ADR-018/ADR-081/JSONL/CSV 帧解析、7 场景确定性离线基准评估（含零 CDN HTML+SVG 报告）、零 CDN 实时看板与真值区间标注导出，输出带数据来源溯源的非医疗级报告。适用于 ESP32-S3/C6/P4 AIoT 与 Esp32_Yinling_Care 智慧养老研发。
---

# agent-csi-sense Skill (v0.4.0)

## 适用场景

- 采集空房间 CSI 基线并生成持久化 `calibration.json`（杂波基线、MAD 噪声底、SNR 等级 A–D、自适应门限与 CRC32），导出零告警 ESP-IDF C 配置头 `csi_calibration_config.h`。
- 融合 2+ 台同步 ESP32 CSI 节点流（`csi-sense fuse` / `csi_fuse_nodes`），以时间窗法定票数抑制单节点跌倒误报并提升存在/呼吸置信度。
- 运行 7 场景确定性离线评估基准，计算存在 Accuracy/F1、呼吸 MAE/RMSE/Coverage、跌倒 Precision/Recall/F1/FAR/Detection Latency 并导出零 CDN HTML+SVG 报告。
- 启动本地零 CDN 实时看板，并在实时/回放过程中标注真值区间与导出带标注 JSONL 校准数据集。
- 通过 CLI 或 8 工具 Stdio MCP Server 对接智能体工具链。

## 强约束

1. 每次汇报分析、标定、多节点融合或基准指标时，必须原样保留 `data_source` 与 `is_simulated_or_unverified` 字段，**绝不可**将 `synthetic` / `replay_*` 结果表述为真实硬件实测或医疗级指标。
2. 未接入真实 ESP32 硬件并完成参考设备配对标定前，所有呼吸率/心率/跌倒告警均属工程原型验证。
3. 不得触碰任何 PCB / 嘉立创 EDA 仓库。

## 常用命令

```bash
uv run csi-sense doctor
uv run csi-sense calibrate --input empty_room.jsonl --output calibration.json --export-header csi_calibration_config.h
uv run csi-sense export-firmware-config --calibration calibration.json --output csi_calibration_config.h
uv run csi-sense analyze --input demo.jsonl --calibration calibration.json
uv run csi-sense fuse --inputs node1.jsonl node2.jsonl --calibration calibration.json --min-fall-quorum 2
uv run csi-sense benchmark --out-html benchmark_report.html --out-json benchmark_report.json
uv run csi-sense serve --source simulate --scenario eldercare_demo --calibration calibration.json --port 8765
```

## MCP 工具（8 个）

通过 `uv run csi-sense mcp` 暴露 Stdio JSON-RPC 工具：

- `csi_doctor`：检查运行环境、可选串口依赖与协议常量。
- `csi_simulate`：生成指定场景的合成 CSI 数据文件并返回摘要（固定标注 `data_source: "synthetic"`）。
- `csi_calibrate`：从空房间采集文件计算标定档案并可选保存 `calibration.json` 与导出 `csi_calibration_config.h`。
- `csi_analyze`：分析指定 `.jsonl`/`.csv`/`.bin` 文件（可选挂载 `calibration_path`）并返回体征估计与质量元数据。
- `csi_detect_events`：输出结构化存在/动作/跌倒/生命体征异常告警事件列表（适配 `Esp32_Yinling_Care`）。
- `csi_fuse_nodes`：融合多节点 ESP32 CSI 捕获，执行时间窗投票、SNR 加权置信度融合与单节点误报抑制。
- `csi_decode_frame`：解码单条十六进制 ADR-018 / ADR-081 帧或识别兄弟包类型。
- `csi_benchmark`：运行多场景离线合成基准评估并可选输出零 CDN HTML+SVG 与 JSON 报告。
