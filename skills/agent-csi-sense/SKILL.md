---
name: agent-csi-sense
description: Wi-Fi CSI 空间感知与生命体征监测工具集（v0.3.0，基于 RuView 调研吸收）：解析 ADR-018/ADR-081/JSONL/CSV 帧、运行合成仿真/回放分析、7 场景确定性离线基准评估（含零 CDN HTML+SVG 报告）、零 CDN 实时看板与真值区间标注导出（/api/labels + /api/export-dataset），输出带数据来源溯源的非医疗级报告。适用于 ESP32-S3/C6/P4 AIoT 与 Esp32_Yinling_Care 智慧养老研发。
---

# agent-csi-sense Skill (v0.3.0)

## 适用场景

- 运行 7 场景确定性离线评估基准（`empty_room`、`static_presence`、`slow_breathing`、`fast_breathing`、`walking`、`fall_stillness`、`false_alarm_disturbance`），计算存在 Accuracy/F1、呼吸 MAE/RMSE/Coverage、跌倒 Precision/Recall/F1/FAR/Detection Latency 并导出零 CDN HTML+SVG 报告。
- 启动本地零 CDN 实时看板，并在实时/回放过程中标注真值区间（`empty`/`presence`/`walking`/`fall`/`breathing_ref`）与导出带标注 JSONL 校准数据集。
- 离线生成确定性合成 Wi-Fi CSI 测试序列并解析校验 ESP32 ADR-018（`0xC5110001`）、ADR-081（`0xC5110006` + IEEE CRC32）及兄弟包魔数（`0xC5110002`–`0xC5110007`）。
- 通过 CLI 或 Stdio MCP Server 对接智能体工具链。

## 强约束

1. 每次汇报分析或基准指标时，必须原样保留 `data_source` 与 `is_simulated_or_unverified` 字段，**绝不可**将 `synthetic` / `replay_*` 结果表述为真实硬件实测或医疗级指标。
2. 未接入真实 ESP32 硬件并完成参考设备配对标定前，所有呼吸率/心率/跌倒告警均属工程原型验证。
3. 不得触碰任何 PCB / 嘉立创 EDA 仓库。

## 常用命令

```bash
uv run csi-sense doctor
uv run csi-sense benchmark --out-html benchmark_report.html --out-json benchmark_report.json
uv run csi-sense serve --source simulate --scenario eldercare_demo --port 8765
uv run csi-sense simulate --scenario eldercare_demo --output demo.jsonl
uv run csi-sense analyze --input demo.jsonl
uv run csi-sense detect-events --input demo.jsonl
uv run csi-sense decode-frame --hex <hex>
```

## MCP 工具（6 个）

通过 `uv run csi-sense mcp` 暴露 Stdio JSON-RPC 工具：

- `csi_doctor`：检查运行环境、可选串口依赖与协议常量。
- `csi_simulate`：生成指定场景的合成 CSI 数据文件并返回摘要（固定标注 `data_source: "synthetic"`）。
- `csi_analyze`：分析指定 `.jsonl`/`.csv`/`.bin` 文件并返回体征估计、置信度与质量元数据。
- `csi_detect_events`：输出结构化存在/动作/跌倒/生命体征异常告警事件列表（适配 `Esp32_Yinling_Care`）。
- `csi_decode_frame`：解码单条十六进制 ADR-018 / ADR-081 帧或识别兄弟包类型。
- `csi_benchmark`：运行多场景离线合成基准评估并可选输出零 CDN HTML+SVG 与 JSON 报告。
