# agent-csi-sense

基于 [ruvnet/RuView](https://github.com/ruvnet/RuView)（MIT）调研吸收的独立 Python (`uv`) Wi-Fi CSI 空间感知与生命体征监测底座，面向 **ESP32-S3 / ESP32-P4 AIoT** 与 **Esp32_Yinling_Care（银龄守护智慧养老）** 场景，提供离线回放/合成仿真、信号预处理、存在/呼吸/心率/动作/跌倒检测、零外部 CDN 本地实时 Web 波形与告警看板、ESP-IDF C 推流参考固件、实时串口/UDP 接入契约，以及 CLI + Stdio MCP Server。

> **数据源与非医疗免责声明（诚实性红线）**
>
> - 本项目**严格区分数据源类型**：`real_hardware`（看板徽标 `LIVE_ESP32`，仅限显式确认物理硬件流）、`synthetic`（看板徽标 `SIMULATED`，合成仿真）、`replay_synthetic` / `replay_hardware` / `replay_unknown`（看板徽标 `REPLAY`，离线回放或未校验 UDP 流）。
> - 所有检测输出、API 响应与看板状态默认携带 `data_source`、`is_simulated_or_unverified` 与 `clinical_grade: false`。
> - 本工具为**非医疗级算法原型与工程底座**；在未完成与医用/参考设备的配对真值标定前，严禁将其输出作为医疗诊断依据或唯一紧急呼救触发源，也不得将合成/回放指标冒充真实硬件实测结果。

## 核心能力（v0.2）

1. **多格式协议解析与编码 (`agent_csi_sense.protocol`)**
   - 完整实现 RuView **ADR-018 / ADR-110** 二进制 CSI 帧（magic `0xC5110001`，20 字节小端头 + 有符号 `int8` I/Q 负载 + HE PPDU/flags 扩展），支持多帧流重新同步。
   - 识别多路复用 UDP 兄弟包魔数（`0xC5110002`–`0xC5110007`），不把特征包误报为脏数据。
   - 完整实现 **ADR-081** 60 字节紧凑特征状态包（`0xC5110006` + IEEE CRC32 校验）。
   - 支持 JSONL、CSV 两种离线分析格式读写（保留来源溯源字段）。

2. **信号预处理与多子载波融合 (`agent_csi_sense.signal`)**
   - 幅度/相位提取与 1D/2D 相位解缠绕（`unwrap`）、线性相位斜率去趋势（抑制 SFO/CFO）。
   - **Hampel 稳健异常值滤波**（MAD 稳健估计，含零 MAD 与 `int8` 量化下限防呆）。
   - **EMA 静态背景抑制**、**敏感子载波筛选**（Top-K）、**极点钳位 2 阶 IIR 谐振带通滤波器**（含 NaN/Inf 自愈复位）。

3. **存在 / 呼吸 / 心率 / 动作 / 跌倒检测 (`agent_csi_sense.detectors`)**
   - **存在检测 (`PresenceDetector`)**：自适应环境校准 + 施密特触发滞回与清除防抖。
   - **呼吸率提取 (`BreathingExtractor`)**：0.1–0.5 Hz 带通 + 周期正则度 × 覆盖度置信度 + 带外失锁立即复位。
   - **心率提取 (`HeartRateExtractor`)**：0.8–2.0 Hz 双级联谐振带通 + 相邻子载波相位相干 + 呼吸谐波抑制 + 40–180 BPM 生理门限。
   - **动作能量与跌倒检测 (`FallDetector`)**：相位加速度突变 + 连续 3 帧防抖 + 5 秒冷却窗口 + 可选跌倒后静止确认（`post_fall_stillness`）。
   - **生命体征异常告警 (`VitalAnomalyDetector`)**：Welford 在线 Z-Score 与呼吸暂停/过缓/过速、心动过缓/过速、突变检测。

4. **零外部 CDN 本地实时 Web 看板 (`agent_csi_sense.dashboard` + `web/index.html`)**
   - 纯 Python 标准库 `ThreadingHTTPServer` + SSE (`/api/stream`)，前端为单文件自包含 HTML/CSS/Canvas（响应头强制 `Content-Security-Policy` 拦截外部来源，**完全离线可渲染**）。
   - 实时展示：**子载波幅度热力图**（含 Top-K 敏感子载波标注）、**呼吸率曲线**（`unavailable` 时诚实断线留白，不伪造读数）、**动作能量曲线**（含存在/走动门限与跌倒标记）、**存在 / 行走 / 跌倒告警状态机**、实时事件过滤表及 **数据源徽标 (`SIMULATED` / `REPLAY` / `LIVE_ESP32`)**。

5. **ESP-IDF C 推流参考固件 (`firmware/esp32_csi_udp_sender/`)**
   - 面向 **ESP32-S3 / ESP32-C6** 独立 CSI 节点（含 **ESP32-P4** 无原生 Wi-Fi 编译保护提醒）与 `Esp32_Yinling_Care` 架构。
   - 纯 C 打包层实现 ADR-018、ADR-081 (+ IEEE CRC32)、乐鑫 `[Im, Re] -> [I, Q]` 字节序转换、首字清零保护及 JSONL 调试行输出；与 Python 侧通过 `tests/test_firmware_protocol_parity.py` 进行主机 GCC **逐字节互通校验**。
   - 运行时采用 FreeRTOS 有界队列解耦回调、默认 20 Hz / 硬上限 50 Hz 限流与 `ENOMEM` 100 ms 退避。
   - **声明**：当前研发环境未安装 ESP-IDF 工具链，本固件尚未完成 `idf.py build` 与实板烧录测试。

6. **硬件解耦采集、CLI 与 Stdio MCP Server**
   - 支持 `agent-csi-sense` 与简写 `csi-sense` 两个入口命令。
   - CLI 子命令：`doctor`、`simulate`、`analyze`、`detect-events`、`decode-frame`、`listen-udp`、`serve`、`mcp`。
   - MCP 工具（零重依赖标准库 JSON-RPC 2.0）：`csi_doctor`、`csi_simulate`、`csi_analyze`、`csi_detect_events`、`csi_decode_frame`。
   - 内置 GitHub Actions CI（`.github/workflows/ci.yml`）：Python 3.11 / 3.12 自动执行 `ruff check` 与 `pytest`。

## 快速上手

```powershell
cd C:\LinxiProjects\02-Embedded\agent-csi-sense

# 1. 环境与协议自检
uv run csi-sense doctor

# 2. 启动本地离线实时看板（合成仿真模式，徽标显示 SIMULATED）
uv run csi-sense serve --source simulate --scenario eldercare_demo --speed 1.0 --port 8765
# 浏览器打开 http://127.0.0.1:8765

# 3. 回放离线文件（徽标诚实显示 REPLAY / replay_synthetic）
uv run csi-sense simulate --scenario eldercare_demo --output demo.jsonl
uv run csi-sense serve --source replay --input demo.jsonl --port 8765

# 4. 接入物理 ESP32-S3/C6 UDP 实时流（仅在确认为真机时加 --origin-verified-hardware -> LIVE_ESP32）
uv run csi-sense serve --source udp --udp-host 0.0.0.0 --udp-port 5005 --origin-verified-hardware

# 5. 命令行分析与养老事件提取
uv run csi-sense analyze --input demo.jsonl
uv run csi-sense detect-events --input demo.jsonl

# 6. 代码检查与离线单测（含 C 固件协议逐字节互通）
uv run ruff check src tests
uv run pytest

# 7. 启动 Stdio MCP Server
uv run csi-sense mcp
```

安装可选串口支持：

```powershell
uv sync --extra serial
```

## 文档

- 协议与线格式契约：[docs/ESP32_CSI_PROTOCOL.md](docs/ESP32_CSI_PROTOCOL.md)
- `Esp32_Yinling_Care` 集成指南：[docs/ESP32_YINLING_CARE_GUIDE.md](docs/ESP32_YINLING_CARE_GUIDE.md)
- ESP-IDF 参考固件说明：[firmware/esp32_csi_udp_sender/README.md](firmware/esp32_csi_udp_sender/README.md)
- 智能体技能说明：[skills/agent-csi-sense/SKILL.md](skills/agent-csi-sense/SKILL.md)
- 第三方许可与来源声明：[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)

## 许可

本项目基于 [MIT License](LICENSE) 开源；调研参考来源详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
