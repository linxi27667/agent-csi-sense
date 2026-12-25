# agent-csi-sense

基于 [ruvnet/RuView](https://github.com/ruvnet/RuView)（MIT）调研吸收的独立 Python (`uv`) Wi-Fi CSI 空间感知与生命体征监测底座，面向 **ESP32-S3 / ESP32-P4 AIoT** 与 **Esp32_Yinling_Care（银龄守护智慧养老）** 场景，提供离线回放/合成仿真、信号预处理、存在/呼吸/心率/动作/跌倒检测、实时串口/UDP 接入契约，以及 CLI + Stdio MCP Server。

> **数据源与非医疗免责声明（诚实性红线）**
>
> - 本项目**严格区分数据源类型**：`real_hardware`（已显式确认来自物理硬件的实时采集）、`synthetic`（合成仿真）、`replay_synthetic` / `replay_hardware` / `replay_unknown`（离线回放）。
> - 所有检测输出默认携带 `data_source`、`is_simulated_or_unverified` 与 `clinical_grade: false`。
> - 本工具为**非医疗级算法原型与工程底座**；在未完成与医用/参考设备的配对真值标定前，严禁将其输出作为医疗诊断依据，也不得将合成/回放指标冒充真实硬件实测结果。

## 核心能力

1. **多格式协议解析与编码 (`agent_csi_sense.protocol`)**
   - 完整实现 RuView **ADR-018 / ADR-110** 二进制 CSI 帧（magic `0xC5110001`，20 字节小端头 + 有符号 `int8` I/Q 负载 + HE PPDU/flags 扩展），支持多帧流重新同步。
   - 识别多路复用 UDP 兄弟包魔数（`0xC5110002`–`0xC5110007`），不把特征包误报为脏数据。
   - 完整实现 **ADR-081** 60 字节紧凑特征状态包（`0xC5110006` + IEEE CRC32 校验）。
   - 支持 JSONL、CSV 两种离线分析格式读写（保留来源溯源字段）。

2. **信号预处理与多子载波融合 (`agent_csi_sense.signal`)**
   - 幅度/相位提取与 1D/2D 相位解缠绕（`unwrap`）。
   - 线性相位斜率去趋势（抑制 SFO/CFO 引入的线性相位斜坡）。
   - **Hampel 稳健异常值滤波**（基于 MAD，`1.4826 × MAD`，含零 MAD 防呆，可抗最高 ~50% 脉冲污染）。
   - **EMA 静态背景抑制残差提取器**（默认 `alpha=0.05`）。
   - **敏感子载波筛选**（支持运动/静态方差比与在线方差 Top-K）。
   - **极点钳位 2 阶 IIR 谐振带通滤波器**（含 NaN/Inf 自愈复位，避免滤波器永久锁死）。

3. **存在 / 呼吸 / 心率 / 动作 / 跌倒检测 (`agent_csi_sense.detectors`)**
   - **存在检测 (`PresenceDetector`)**：支持自适应环境校准（`mean + 3σ`）+ **施密特触发滞回与清除防抖**（吸收 RuView #996）。
   - **呼吸率提取 (`BreathingExtractor`)**：0.1–0.5 Hz 带通、加权子载波融合、过零率 BPM + 自相关周期正则度 × 周期覆盖度置信度 + 带外失锁立即复位（吸收 RuView #1422）。
   - **心率提取 (`HeartRateExtractor`)**：双级联 0.8–2.0 Hz 谐振带通、相邻子载波相位相干加权、自相关峰值搜索 + **呼吸谐波抑制**（吸收 RuView #987/#2057）+ 单级证据置信度封顶 + 40–180 BPM 生理合理区间门限。
   - **动作能量与跌倒检测 (`MotionEnergyDetector` / `FallDetector`)**：相位速度/加速度突变 + 连续 3 帧防抖 + 5 秒冷却窗口（吸收 RuView #263），并支持可选跌倒后静止确认（`post_fall_stillness`）面向养老告警降误报。
   - **生命体征异常告警 (`VitalAnomalyDetector`)**：Welford 在线均值/标准差 Z-Score + 呼吸暂停/过缓/过速、心动过缓/过速、突变检测。

4. **硬件解耦采集与回放 (`agent_csi_sense.transports`)**
   - 统一 `CsiSource` 接口：`SimulatorSource`、`ReplayFileSource`、`UdpCsiReceiver`（含丢包序号间隙统计与兄弟包分流）、`SerialCsiReceiver`（可选 `pyserial` 惰性导入）。

5. **CLI 与 Stdio MCP Server (`cli.py` / `mcp_server.py`)**
   - CLI 子命令：`doctor`、`simulate`、`analyze`、`detect-events`、`decode-frame`、`listen-udp`、`mcp`。
   - MCP 工具（零重依赖标准库 JSON-RPC 2.0，兼容换行 JSONL 与 `Content-Length` 帧）：`csi_doctor`、`csi_simulate`、`csi_analyze`、`csi_detect_events`、`csi_decode_frame`。

## 快速上手

```powershell
cd C:\LinxiProjects\02-Embedded\agent-csi-sense

# 1. 环境与协议自检
uv run agent-csi-sense doctor

# 2. 生成合成养老演示序列（empty -> breathing -> walking -> fall -> stillness）
uv run agent-csi-sense simulate --scenario eldercare_demo --output demo.jsonl

# 3. 完整分析（显式标注 data_source=replay_synthetic, clinical_grade=false）
# 注：若输入文件开头不含空房间基线（如纯 breathing），可加 --presence-threshold 0.005
uv run agent-csi-sense analyze --input demo.jsonl

# 4. 提取面向 Esp32_Yinling_Care 的结构化告警事件
uv run agent-csi-sense detect-events --input demo.jsonl

# 5. 运行离线单元测试
uv run pytest

# 6. 启动 Stdio MCP Server
uv run agent-csi-sense mcp
```

安装可选串口支持：

```powershell
uv sync --extra serial
```

## 文档

- 协议与线格式契约：[docs/ESP32_CSI_PROTOCOL.md](docs/ESP32_CSI_PROTOCOL.md)
- `Esp32_Yinling_Care` 集成指南：[docs/ESP32_YINLING_CARE_GUIDE.md](docs/ESP32_YINLING_CARE_GUIDE.md)
- 智能体技能说明：[skills/agent-csi-sense/SKILL.md](skills/agent-csi-sense/SKILL.md)
- 第三方许可与来源声明：[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)

## 许可

本项目基于 [MIT License](LICENSE) 开源；调研参考来源详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
