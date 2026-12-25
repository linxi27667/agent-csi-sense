# ESP32 CSI Protocol & Transport Contract

本文档定义 `agent-csi-sense` 与 ESP32 / ESP32-S3 / ESP32-C6 / ESP32-P4 节点（含 `Esp32_Yinling_Care` 网关）之间的线格式与传输契约。二进制格式与 [ruvnet/RuView](https://github.com/ruvnet/RuView)（MIT）的 **ADR-018 / ADR-110 / ADR-081** 保持字节级兼容。

## 1. 数据源溯源字段（硬约束）

所有 JSONL / CSV / 事件输出必须包含数据源标记：

| `data_source` | 含义 | `is_simulated_or_unverified` |
| :--- | :--- | :---: |
| `real_hardware` | 显式确认来自物理 ESP32 硬件的实时 UDP/串口流 | `false`（仍须标 `clinical_grade: false`） |
| `synthetic` | `SimulatorSource` / `simulate` 实时合成的仿真数据 | `true` |
| `replay_synthetic` | 回放自标注为合成来源的离线文件 | `true` |
| `replay_hardware` | 回放自标注为硬件采集的离线文件 | `true`（离线回放默认标未实时校验） |
| `replay_unknown` | 回放自无来源元数据的外部文件或未声明来源的 UDP 测试流 | `true` |

## 2. ADR-018 / ADR-110 二进制 CSI 帧（`0xC5110001`）

全部多字节整数采用 **Little-Endian（小端序）**，头部固定 **20 字节**：

| 偏移 | 字节 | 类型 | 字段 | 说明 |
| ---: | ---: | :--- | :--- | :--- |
| 0 | 4 | `u32` | `magic` | 固定 `0xC5110001`（LE 字节序 `01 00 11 C5`） |
| 4 | 1 | `u8` | `node_id` | 节点编号 `0..255` |
| 5 | 1 | `u8` | `n_antennas` | 天线数 `1..4` |
| 6 | 2 | `u16` | `n_subcarriers` | 每根天线子载波数（`n_antennas * n_subcarriers <= 1024`） |
| 8 | 4 | `u32` | `channel_freq_mhz` | 信道中心频率（MHz，例如 Ch6 = `2437`） |
| 12 | 4 | `u32` | `seq` | 单调递增帧序号（接收端用于丢包统计） |
| 16 | 1 | `i8` | `rssi_dbm` | 接收信号强度（dBm） |
| 17 | 1 | `i8` | `noise_floor_dbm` | 噪底（dBm） |
| 18 | 1 | `u8` | `ppdu_type` | ADR-110 扩展：`0`=HT/legacy, `1`=HE-SU, `2`=HE-MU, `3`=HE-TB, `0xFF`=Unknown |
| 19 | 1 | `u8` | `flags` | ADR-110 位域：`bit0`=bw40, `bit2`=STBC, `bit3`=LDPC, `bit4`=802.15.4 sync, `bit5`=first_word_sanitized |
| 20 | `N*2` | `i8[2]` | `iq_payload` | 按 `[ant0_sc0_I, ant0_sc0_Q, ...]` 排列（`N = n_antennas * n_subcarriers`） |

- 振幅：`A = sqrt(I^2 + Q^2)`
- 相位：`phi = atan2(Q, I)`（弧度 `[-pi, pi]`）
- **固件建议保护**（参考 RuView ADR-018 / #127）：
  - 在 `wifi_csi_info_t` 回调内执行 **50 Hz 速率限制**（最小间隔 20 ms），防止 lwIP pbuf 耗尽；
  - `sendto()` 返回 `ENOMEM` 时退避 **100 ms**，避免连续发送失败触发崩溃。

## 3. 多路复用兄弟包魔数（UDP 同端口分流）

| Magic (LE u32) | 语义 | 处理策略 |
| :--- | :--- | :--- |
| `0xC5110001` | ADR-018 raw CSI frame | 进入完整 DSP 与检测管线 |
| `0xC5110002` | ADR-039 edge vitals packet | 识别并计数/旁路，不作为坏包丢弃 |
| `0xC5110003` | ADR-069 feature vector | 识别并计数/旁路 |
| `0xC5110004` | ADR-063 fused vitals | 识别并计数/旁路 |
| `0xC5110005` | ADR-039 compressed CSI | 识别并计数/旁路 |
| `0xC5110006` | ADR-081 compact feature state (60 B) | 可用 `decode_feature_state()` 解析并校验 IEEE CRC32 |
| `0xC5110007` | ADR-095 temporal classification | 识别并计数/旁路 |

## 4. ADR-081 紧凑特征状态包（`0xC5110006`，固定 60 字节）

C 结构体布局（`<IBBHQfffffffffHHI`）：

| 偏移 | 字节 | 类型 | 字段 |
| ---: | ---: | :--- | :--- |
| 0 | 4 | `u32` | `magic` (`0xC5110006`) |
| 4 | 1 | `u8` | `node_id` |
| 5 | 1 | `u8` | `mode` (`rv_capture_profile_t`) |
| 6 | 2 | `u16` | `seq` |
| 8 | 8 | `u64` | `ts_us`（节点微秒时间戳） |
| 16 | 36 | `f32[9]` | `motion_score`, `presence_score`, `respiration_bpm`, `respiration_conf`, `heartbeat_bpm`, `heartbeat_conf`, `anomaly_score`, `env_shift_score`, `node_coherence` |
| 52 | 2 | `u16` | `quality_flags`（bit0=presence, bit1=resp, bit2=hr, bit3=anomaly, bit4=env_shift, bit5=degraded, bit6=calibrating, bit7=recal） |
| 54 | 2 | `u16` | `reserved` |
| 56 | 4 | `u32` | `crc32`（IEEE CRC32，覆盖字节 `[0..56)`） |

## 5. JSONL 与 CSV 离线格式

### 5.1 JSONL（推荐）
每行一条完整 JSON 对象：

```json
{"timestamp_s":0.05,"node_id":1,"seq":1,"n_antennas":1,"n_subcarriers":56,"channel_freq_mhz":2437,"rssi_dbm":-48,"noise_floor_dbm":-92,"ppdu_type":0,"flags":0,"i_values":[...],"q_values":[...],"data_source":"synthetic","scenario_label":"breathing"}
```

### 5.2 CSV
支持两种输入：
1. 本仓标准表头：`timestamp_s,node_id,seq,n_antennas,n_subcarriers,channel_freq_mhz,rssi_dbm,noise_floor_dbm,ppdu_type,flags,data_source,scenario_label,iq_pairs`（`iq_pairs` 形如 `12:-3;10:-5;...`）
2. 乐鑫官方 `esp-csi` 兼容行：`CSI_DATA,seq,mac,rssi,...,[i0,q0,i1,q1,...]`（自动标记 `data_source=replay_unknown`，不擅自假定真实性）

## 6. 传输层契约（UDP / Serial）

- **UDP 实时接收**：默认监听 `0.0.0.0:5005`（本机回环联调用 `127.0.0.1:<port>`）；每包支持单帧或多帧粘连（`parse_adr018_stream`），维护每节点 `last_seq` 与 `drop_count`。
- **Serial UART / USB-CDC**：安装 `uv sync --extra serial` 后使用 `SerialCsiReceiver`（默认 `115200` 或 `921600` bps），支持按行读取 JSONL、`CSI_DATA` CSV 或二进制 ADR-018 流；未安装 `pyserial` 时明确报缺失提示，不破坏核心包离线使用。
