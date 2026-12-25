# ESP32 CSI UDP 推流参考固件（ESP-IDF）

本目录提供面向 **Esp32_Yinling_Care（银龄守护智慧养老）** 的 ESP-IDF C 语言参考固件，将 Wi-Fi 物理层 CSI 帧按字节级兼容格式通过 UDP 推送至 `agent-csi-sense` 看板或分析服务。

> **重要编译与验证声明（诚实标注）**
>
> - **当前研发主机未安装 ESP-IDF 工具链（`idf.py`），本模块尚未执行实板编译、烧录与真机射频联调验证。**
> - 本模块的**纯 C 协议打包层**（ADR-018 帧头/负载、`[Im, Re] -> [I, Q]` 转换、首字清零保护、ADR-081 60B + IEEE CRC32、JSONL 调试行）可通过 `-DCSI_UDP_SENDER_HOST_TEST` 在主机 GCC 下零依赖编译，并与 Python `agent_csi_sense.protocol` 完成**字节级互通测试**（见 `tests/test_firmware_protocol_parity.py`）。
> - 所有输出均标记为**非医疗级原型（`clinical_grade: false`）**，禁止在完成参考设备配对标定前将本节点作为唯一紧急呼救触发源。

## 1. 芯片选型与 `Esp32_Yinling_Care` 拓扑建议

| 芯片型号 | 角色定位 | 关键硬件提醒 |
| :--- | :--- | :--- |
| **ESP32-S3** | 推荐 **独立 CSI 传感器节点** | 支持 2.4 GHz Wi-Fi CSI；避开 `GPIO12`/strapping 引脚误上拉；开启 Wi-Fi 时禁止使用 `ADC2`；若主板挂载大屏，建议改用无屏小板独立采样 |
| **ESP32-C6** | 可选 CSI 传感器节点（Wi-Fi 6） | 同样含原生 2.4 GHz Wi-Fi；`wifi_pkt_rx_ctrl_t` 字段在 IDF v5.3+ 下与 S3 略有差异，详见 `csi_udp_sender.c` 条件编译注释 |
| **ESP32-P4** | **主控中枢 / 语音与屏幕终端** | **无内置 Wi-Fi 射频**！代码中已加 `#error` 编译保护防止误烧录；应由独立 ESP32-S3/C6 节点经 UDP / ESP-NOW / SDIO 推送到 P4 或运行 `agent-csi-sense` 的网关 |

推荐部署链路：

```text
[房间 ESP32-S3/C6 独立节点 (node_id=1..N)]
        │  Wi-Fi 2.4 GHz 固定信道 (UDP :5005, ADR-018 20 Hz, hard cap 50 Hz)
        ▼
[PC / 树莓派网关运行 agent-csi-sense serve --source udp --udp-port 5005]
        │  HTTP/SSE 本地看板 (:8765) + SensingEvent JSON 事件流
        ▼
[ESP32-P4 / 小智 AI 语音二次确认 -> 家属/护理员告警]
```

## 2. 目录结构

```text
firmware/esp32_csi_udp_sender/
├── CMakeLists.txt          # 顶层 ESP-IDF 工程配置
├── sdkconfig.defaults      # 开启 CONFIG_ESP_WIFI_CSI_ENABLED / 1kHz tick / task WDT
├── README.md               # 本说明文件
└── main/
    ├── CMakeLists.txt      # 组件依赖登记
    ├── Kconfig.projbuild   # menuconfig 参数（SSID/密码/目标IP/端口/node_id/限流Hz）
    └── csi_udp_sender.c    # 纯 C 协议编解码层 + ESP-IDF 采样/限流/队列/UDP 任务
```

## 3. 协议帧对齐说明

完整字段表见仓库 [docs/ESP32_CSI_PROTOCOL.md](../../docs/ESP32_CSI_PROTOCOL.md)：

1. **ADR-018 / ADR-110 二进制帧（`0xC5110001`）**：20 字节小端头 `<IBBHIIbbBB` + `n_antennas * n_subcarriers * 2` 字节 `int8` I/Q 负载。
   - **乐鑫字节序转换**：ESP-IDF 官方规定 `wifi_csi_info_t::buf` 顺序为 `[Im, Re]`（虚部在前、实部在后），`csi_convert_espressif_iq_to_adr018()` 显式交换为 ADR-018 约定的 `[I(Real), Q(Imag)]`。
   - **首字无效保护**：当 `info->first_word_invalid == true` 时清零前 2 对子载波，并置位 ADR-110 `flags` 的 `bit5 (0x20)`。
2. **ADR-081 紧凑特征状态包（`0xC5110006`，固定 60 字节）**：`<IBBHQfffffffffHHI`，尾部 `crc32` 为前 56 字节的标准 IEEE 802.3 CRC-32。
3. **可选 UART JSONL 调试输出**：在 `menuconfig` 开启 `CSI_OUTPUT_JSON_DEBUG` 后，向串口打印与 Python `frame_from_json_record()` 兼容的单行 JSON。

## 4. 关键运行时防呆设计

- **回调与发送解耦**：`wifi_csi_info_t` 回调内绝不阻塞调用 `sendto()`，打包后写入长度为 `8` 的 FreeRTOS 有界队列，由 `csi_udp_tx` 任务发送。
- **速率限流**：默认 `20 Hz`（推荐养老场景），硬上限 `50 Hz`（最小间隔 `20 ms`），防止 lwIP pbuf 耗尽。
- **`ENOMEM` 退避**：`sendto()` 返回 `errno == ENOMEM` 时主动 `vTaskDelay(100 ms)` 退避。
- **提前缓存 `node_id`**：在 `esp_wifi_init()` 之前从 NVS namespace `"csi_cfg"` / key `"node_id"` 读取并缓存节点编号。
- **零硬编码凭据**：Wi-Fi SSID / 密码仅通过本地 `idf.py menuconfig` 配置，严禁提交 `sdkconfig` 明文凭据。

## 5. ESP-IDF 编译烧录步骤（需在已安装 ESP-IDF v5.x 的环境中执行）

```bash
cd firmware/esp32_csi_udp_sender

# 1. 选择目标芯片（esp32s3 或 esp32c6，禁止 esp32p4）
idf.py set-target esp32s3

# 2. 配置 Wi-Fi SSID/密码、接收机 IP、UDP 端口 5005 与 node_id
idf.py menuconfig

# 3. 编译、烧录并查看串口日志
idf.py build flash monitor
```

## 6. 接收端看板启动命令

**仅当确实连接物理 ESP32 硬件流时**，才允许传入 `--origin-verified-hardware`（页面徽标将显示 `LIVE_ESP32`）：

```powershell
uv run csi-sense serve --source udp --udp-host 0.0.0.0 --udp-port 5005 --origin-verified-hardware
```

若仅为本机 UDP 回环测试，请改用 `--synthetic-source`（页面显式显示 `SIMULATED`），或不加标记（页面诚实显示 `REPLAY / replay_unknown`）。

## 7. 主机纯 C 协议互通测试

```bash
gcc -std=c11 -Wall -Wextra -Werror -DCSI_UDP_SENDER_HOST_TEST \
    firmware/esp32_csi_udp_sender/main/csi_udp_sender.c -o csi_host_test
./csi_host_test
```

本仓 `tests/test_firmware_protocol_parity.py` 在检测到系统 `gcc` 时会自动编译并核验 C 输出与 Python `protocol.py` 逐字节一致。
