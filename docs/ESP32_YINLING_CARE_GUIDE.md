# Esp32_Yinling_Care 对接指南

面向 **Esp32_Yinling_Care（银龄守护智慧养老：ESP32-S3 / ESP32-P4 + ESP-NOW + 小智 AI）** 的非接触式空间感知接入方案。

> **安全边界提示**：当前 `agent-csi-sense` 完成的是**协议底座、离线信号管线、事件契约与模拟验证**。真实房间部署必须完成：
> 1. 实机 Wi-Fi CSI 采集（推荐 ESP32-S3-DevKitC 或 ESP32-C6，固定信道与发射功率）；
> 2. 与参考设备（如心率血氧仪/呼吸带/人工跌倒标注视频）的配对误差评估；
> 3. **禁止**在未验证前用 Wi-Fi CSI 单独作为唯一紧急呼救触发源（建议与 `Esp32_Yinling_Care` 现有小智语音呼救、毫米波或边缘视觉模块做多模态交叉确认）。

## 1. 推荐拓扑

```text
[房间 ESP32-S3 CSI 节点 (node_id=1..N)]
        │  Wi-Fi UDP (ADR-018 0xC5110001 或 ADR-081 0xC5110006, 20~50 Hz)
        ▼
[ESP32-P4 家庭中枢 / 边缘网关 (PC/树莓派)]
        │  运行 agent-csi-sense (UDP 接收 / DSP / 事件检测)
        ▼
[结构化 JSON 事件总线 (ESP-NOW / MQTT / WebSocket)]
        │
        ├─> 小智 AI 语音播报与二次确认（“检测到跌倒风险，您还好吗？”）
        ├─> Home Assistant / Web 看板（状态卡 + 历史趋势）
        └─> 家属通知网关（仅在二次确认超时或高置信连续异常时推送）
```

## 2. 养老场景核心事件字典

`agent-csi-sense detect-events` 输出的 `SensingEvent` 可直接映射到 `Esp32_Yinling_Care` 告警级别：

| `event_type` | `severity` | 触发条件 | 银龄守护建议联动 |
| :--- | :--- | :--- | :--- |
| `presence_entered` | `info` | 施密特触发上沿越限 | 更新房间“有人”状态，联动起夜柔光灯 |
| `presence_cleared` | `info` | 连续 `clear_frames` 帧低于低门限 | 标记房间无人，进入待机/巡检 |
| `motion_burst` | `info` | 动作能量超过突变门限 | 统计日间活动活跃度 |
| `fall_detected` | `warning` / `critical` | 相位加速度超门限且连续 3 帧防抖（5 秒冷却） | 先触发小智语音问询，切勿单凭一帧直发 120 |
| `post_fall_stillness` | `critical` | 跌倒候选后持续低动作能量（静止确认） | 升级为高优先级告警，通知家属/护理员 |
| `elderly_inactivity_anomaly` | `warning` | 检测到人在但长期无显著动作波动 | 结合时段规则提示查房/语音关怀 |
| `apnea_alert` | `critical` | 呼吸率 `< 4 BPM` 且置信度达标 | 提示复核（需结合参考传感器确认） |
| `bradypnea_alert` | `warning` | 呼吸率 `< 8 BPM` 且置信度达标 | 记录异常趋势 |
| `tachypnea_alert` | `warning` | 呼吸率 `> 30 BPM` 且置信度达标 | 记录异常趋势 |
| `bradycardia_alert` | `warning` | 心率 `< 50 BPM` 且置信度达标 | 记录异常趋势 |
| `tachycardia_alert` | `warning` | 心率 `> 100 BPM` 且置信度达标 | 记录异常趋势 |
| `vital_sudden_change` | `warning` | Welford Z-Score `|z| > 2.5` | 标示突升/突降，建议重新采样核验 |

## 3. 在 ESP32-S3 / C6 固件侧采集 CSI（关键配置）

在现有 ESP-IDF 工程的 `sdkconfig.defaults` 开启：

```ini
CONFIG_ESP_WIFI_CSI_ENABLED=y
CONFIG_FREERTOS_HZ=1000
CONFIG_LWIP_SO_RCVBUF=y
```

回调要点（吸收 RuView 实机踩坑经验）：

1. 早期保存 `node_id`：在 `wifi_init_sta()` 前缓存 NVS `node_id`；
2. 帧速率限流：推荐 `20 Hz`（养老呼吸/跌倒已足够），硬上限 `50 Hz`；
3. `ENOMEM` 退避：`sendto()` 失败且 `errno == ENOMEM` 时抑制发送 100 ms；
4. 若使用带 AMOLED/MIPI 大屏的 ESP32-S3/P4 主板，慎用高负载混杂 DATA 帧过滤，避免 Flash/PSRAM 带宽争用；建议由独立无屏 ESP32-S3/C6 小板作为 CSI 传感器节点，再通过 UDP / ESP-NOW 汇总到主控。

## 4. 下一步实机验证清单

- [ ] 准备 1 台独立 ESP32-S3/C6（固定 2.4 GHz Ch6），刷写 ADR-018 UDP 发送端
- [ ] 用 `uv run agent-csi-sense listen-udp --port 5005 --max-frames 400 --output real_capture.jsonl --origin-verified-hardware` 抓包（**仅在确实连接物理硬件时**使用 `--origin-verified-hardware`）
- [ ] 依次录制空房间（60 秒基线）、静坐呼吸、正常走动、软垫模拟跌倒各 3 组
- [ ] 与手动计时呼吸次数及指夹血氧仪对比 MAE / RMSE，回填阈值配置
- [ ] 在 `Esp32_Yinling_Care` 网关层接入 `SensingEvent` JSON 与小智 AI 二次语音确认状态机
