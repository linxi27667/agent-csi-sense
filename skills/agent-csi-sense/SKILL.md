---
name: agent-csi-sense
description: Wi-Fi CSI 空间感知与生命体征监测工具集（基于 RuView 调研吸收）：解析 ADR-018/ADR-081/JSONL/CSV 帧、运行合成仿真或回放分析、提取存在/呼吸/心率/动作/跌倒事件并输出带数据来源溯源的非医疗级报告。适用于 ESP32-S3/P4 AIoT 与 Esp32_Yinling_Care 智慧养老研发。
---

# agent-csi-sense Skill

工作仓库：`C:\LinxiProjects\02-Embedded\agent-csi-sense`

## 适用场景

- 离线生成确定性合成 Wi-Fi CSI 测试序列（静止呼吸、行走、跌倒、呼吸暂停、多阶段养老演示）。
- 解析与校验 ESP32 ADR-018 二进制帧（`0xC5110001`）、ADR-081 60 字节特征状态包（`0xC5110006` + IEEE CRC32）及兄弟包魔数（`0xC5110002`–`0xC5110007`）。
- 对 `.jsonl` / `.csv` / `.bin` 离线文件执行预处理、存在/呼吸/心率/动作/跌倒与异常告警分析。
- 通过 CLI 或 Stdio MCP Server 对接智能体工具链。

## 强约束

1. 每次汇报分析指标时，必须原样保留 `data_source` 与 `is_simulated_or_unverified` 字段，**绝不可**将 `synthetic` / `replay_*` 结果表述为真实硬件实测或医疗级指标。
2. 未接入真实 ESP32 硬件并完成参考设备配对标定前，所有呼吸率/心率/跌倒告警均属工程原型验证。
3. 不得触碰任何 PCB / 嘉立创 EDA 仓库。

## 常用命令

```powershell
uv run --directory C:\LinxiProjects\02-Embedded\agent-csi-sense agent-csi-sense doctor
uv run --directory C:\LinxiProjects\02-Embedded\agent-csi-sense agent-csi-sense simulate --scenario eldercare_demo --output <path>.jsonl
uv run --directory C:\LinxiProjects\02-Embedded\agent-csi-sense agent-csi-sense analyze --input <path>.jsonl
uv run --directory C:\LinxiProjects\02-Embedded\agent-csi-sense agent-csi-sense detect-events --input <path>.jsonl
uv run --directory C:\LinxiProjects\02-Embedded\agent-csi-sense agent-csi-sense decode-frame --hex <hex>
```

## MCP 工具

通过 `uv run agent-csi-sense mcp` 暴露 Stdio JSON-RPC 工具：

- `csi_doctor`：检查运行环境、可选串口依赖与协议常量。
- `csi_simulate`：生成指定场景的合成 CSI 数据文件并返回摘要（固定标注 `data_source: "synthetic"`）。
- `csi_analyze`：分析指定 `.jsonl`/`.csv`/`.bin` 文件并返回体征估计、置信度与质量元数据。
- `csi_detect_events`：输出结构化存在/动作/跌倒/生命体征异常告警事件列表（适配 `Esp32_Yinling_Care`）。
- `csi_decode_frame`：解码单条十六进制 ADR-018 / ADR-081 帧或识别兄弟包类型。
