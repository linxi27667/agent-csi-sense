/*
 * 文件说明：ESP32-S3 / ESP32-C6 Wi-Fi CSI UDP 推流参考固件模块
 * 适用场景：Esp32_Yinling_Care（银龄守护智慧养老）独立无线 CSI 感知节点
 * 协议契约：与 agent-csi-sense docs/ESP32_CSI_PROTOCOL.md 字节级对齐
 *   - ADR-018 / ADR-110 原始 CSI 帧：magic 0xC5110001，20 字节小端头 + int8 I/Q 负载
 *   - ADR-081 紧凑特征状态包：magic 0xC5110006，固定 60 字节 + IEEE CRC32
 *   - 可选 JSONL 调试行格式：与 Python frame_from_json_record() 对齐
 *
 * 重要硬件说明：
 *   - ESP32-P4 无内置 Wi-Fi 射频，本模块仅用于 ESP32-S3 / ESP32-C6 等含 Wi-Fi 芯片。
 *   - 乐鑫 wifi_csi_info_t::buf 原始顺序为 [Imag(Q), Real(I)]，本模块在打包 ADR-018 前
 *     显式交换为 [I(Real), Q(Imag)]，并在 first_word_invalid=true 时清零前 4 字节且置位
 *     flags bit5 (0x20U)。
 *   - 当前主机编译校验模式：定义 CSI_UDP_SENDER_HOST_TEST 可用纯 GCC 校验线格式编码。
 *   - 严禁将本模块输出作为医疗级诊断或唯一紧急呼救触发源（clinical_grade=false）。
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#if defined(CSI_USE_CALIBRATION_CONFIG)
#include "csi_calibration_config.h"
#endif

/* ==================== 配置与协议常量 ==================== */

#define CSI_ADR018_MAGIC                0xC5110001U
#define CSI_ADR081_MAGIC                0xC5110006U

#define CSI_ADR018_HEADER_BYTES         20U
#define CSI_ADR081_PACKET_BYTES         60U
#define CSI_MAX_ANTENNAS                4U
#define CSI_MAX_IQ_PAIRS                1024U
#define CSI_MAX_UDP_PAYLOAD_BYTES       (CSI_ADR018_HEADER_BYTES + (CSI_MAX_IQ_PAIRS * 2U))

#define CSI_FLAG_BW40                   (1U << 0)
#define CSI_FLAG_STBC                   (1U << 2)
#define CSI_FLAG_LDPC                   (1U << 3)
#define CSI_FLAG_IEEE802154_SYNC_VALID  (1U << 4)
#define CSI_FLAG_FIRST_WORD_SANITIZED   (1U << 5)

#define CSI_PPDU_HT_LEGACY              0U
#define CSI_PPDU_HE_SU                  1U
#define CSI_PPDU_HE_MU                  2U
#define CSI_PPDU_HE_TB                  3U
#define CSI_PPDU_UNKNOWN                0xFFU

#define CSI_HARD_MAX_RATE_HZ            50U
#define CSI_DEFAULT_RATE_HZ             20U
#define CSI_ENOMEM_BACKOFF_MS           100U
#define CSI_QUEUE_LENGTH                8U
#define CSI_TX_TASK_STACK_BYTES         6144U
#define CSI_TX_TASK_PRIORITY            5U

_Static_assert(CSI_ADR018_HEADER_BYTES == 20U, "ADR-018 header must be 20 bytes");
_Static_assert(CSI_ADR081_PACKET_BYTES == 60U, "ADR-081 packet must be 60 bytes");
_Static_assert(CSI_MAX_IQ_PAIRS == 1024U, "ADR-018 max IQ pairs must be 1024");

/* ==================== 协议数据结构（与 Python models/protocol 对齐） ==================== */

typedef struct {
    uint8_t node_id;
    uint8_t n_antennas;
    uint16_t n_subcarriers;
    uint32_t channel_freq_mhz;
    uint32_t seq;
    int8_t rssi_dbm;
    int8_t noise_floor_dbm;
    uint8_t ppdu_type;
    uint8_t flags;
    const int8_t *i_values;
    const int8_t *q_values;
} csi_adr018_frame_t;

typedef struct {
    uint8_t node_id;
    uint8_t mode;
    uint16_t seq;
    uint64_t ts_us;
    float motion_score;
    float presence_score;
    float respiration_bpm;
    float respiration_conf;
    float heartbeat_bpm;
    float heartbeat_conf;
    float anomaly_score;
    float env_shift_score;
    float node_coherence;
    uint16_t quality_flags;
    uint16_t reserved;
} csi_adr081_state_t;

/* ==================== 内部小端序与 CRC32 工具（无未对齐强制转型） ==================== */

static void csi_put_le16(uint8_t *dst, size_t offset, uint16_t value)
{
    dst[offset] = (uint8_t)(value & 0xFFU);
    dst[offset + 1U] = (uint8_t)((value >> 8U) & 0xFFU);
}

static void csi_put_le32(uint8_t *dst, size_t offset, uint32_t value)
{
    dst[offset] = (uint8_t)(value & 0xFFU);
    dst[offset + 1U] = (uint8_t)((value >> 8U) & 0xFFU);
    dst[offset + 2U] = (uint8_t)((value >> 16U) & 0xFFU);
    dst[offset + 3U] = (uint8_t)((value >> 24U) & 0xFFU);
}

static void csi_put_le64(uint8_t *dst, size_t offset, uint64_t value)
{
    uint32_t low_word = (uint32_t)(value & 0xFFFFFFFFULL);
    uint32_t high_word = (uint32_t)((value >> 32U) & 0xFFFFFFFFULL);
    csi_put_le32(dst, offset, low_word);
    csi_put_le32(dst, offset + 4U, high_word);
}

static void csi_put_f32_le(uint8_t *dst, size_t offset, float value)
{
    uint32_t raw_bits = 0U;
    memcpy(&raw_bits, &value, sizeof(raw_bits));
    csi_put_le32(dst, offset, raw_bits);
}

/* 标准 IEEE 802.3 CRC-32（与 Python zlib.crc32 一致） */
static uint32_t csi_ieee_crc32(const uint8_t *data, size_t length)
{
    uint32_t crc = 0xFFFFFFFFU;
    size_t idx = 0U;

    if (data == NULL) {
        return 0U;
    }

    for (idx = 0U; idx < length; idx++) {
        uint8_t byte_val = data[idx];
        uint32_t bit = 0U;
        crc = crc ^ (uint32_t)byte_val;
        for (bit = 0U; bit < 8U; bit++) {
            uint32_t lsb = crc & 1U;
            crc = crc >> 1U;
            if (lsb != 0U) {
                crc = crc ^ 0xEDB88320U;
            }
        }
    }

    return (crc ^ 0xFFFFFFFFU);
}

/* 将信道号（1..13）映射为 2.4 GHz 中心频率（MHz） */
static uint32_t csi_channel_to_freq_mhz(uint8_t channel)
{
    if ((channel >= 1U) && (channel <= 13U)) {
        return 2412U + ((uint32_t)(channel - 1U) * 5U);
    }
    if (channel == 14U) {
        return 2484U;
    }
    return 0U;
}

#if defined(CSI_USE_CALIBRATION_CONFIG)
/* 校验由 agent-csi-sense export-firmware-config 导出的房间标定头文件 CRC32 */
static uint32_t csi_compute_calibration_crc32(const csi_calibration_profile_t *prof)
{
    uint8_t buf[34U];
    if (prof == NULL) {
        return 0U;
    }
    buf[0U] = prof->schema_version;
    buf[1U] = prof->node_id;
    csi_put_le16(buf, 2U, prof->n_subcarriers);
    csi_put_le16(buf, 4U, prof->active_subcarrier_count);
    csi_put_f32_le(buf, 6U, prof->sample_rate_hz);
    csi_put_f32_le(buf, 10U, prof->mean_snr_db);
    csi_put_f32_le(buf, 14U, prof->presence_threshold);
    csi_put_f32_le(buf, 18U, prof->presence_hyst_ratio);
    csi_put_f32_le(buf, 22U, prof->motion_burst_threshold);
    csi_put_f32_le(buf, 26U, prof->fall_accel_threshold);
    csi_put_f32_le(buf, 30U, prof->stillness_motion_threshold);
    return csi_ieee_crc32(buf, sizeof(buf));
}

static bool csi_verify_calibration_profile(const csi_calibration_profile_t *prof)
{
    if ((prof == NULL) || (prof->static_clutter_amp == NULL) || (prof->amp_noise_floor == NULL) ||
        (prof->active_subcarrier_mask == NULL)) {
        return false;
    }
    if ((prof->n_subcarriers == 0U) || (prof->n_subcarriers > CSI_MAX_IQ_PAIRS)) {
        return false;
    }
    return csi_compute_calibration_crc32(prof) == prof->profile_crc32;
}
#endif

/* ==================== 纯 C 协议编解码接口（主机与 ESP-IDF 共用） ==================== */

/*
 * 将乐鑫 wifi_csi_info_t::buf（原始 [Imag, Real] 顺序）转换为 ADR-018 [I(Real), Q(Imag)] 数组。
 * 参数：
 *   raw_buf            - 乐鑫回调原始缓冲，长度至少为 pair_count * 2 字节
 *   pair_count         - 子载波复数对数量（1..CSI_MAX_IQ_PAIRS）
 *   first_word_invalid - 乐鑫硬件标记前 4 字节无效时置 true，将清零前 2 对子载波
 *   out_i / out_q      - 输出 int8 数组，各至少 pair_count 字节
 *   out_sanitized_flag - 输出是否已执行首字清零
 * 返回：0 成功，-1 参数非法。
 */
static int csi_convert_espressif_iq_to_adr018(
    const int8_t *raw_buf,
    size_t pair_count,
    bool first_word_invalid,
    int8_t *out_i,
    int8_t *out_q,
    bool *out_sanitized_flag
)
{
    size_t idx = 0U;

    if ((raw_buf == NULL) || (out_i == NULL) || (out_q == NULL)) {
        return -1;
    }
    if ((pair_count == 0U) || (pair_count > CSI_MAX_IQ_PAIRS)) {
        return -1;
    }

    for (idx = 0U; idx < pair_count; idx++) {
        size_t base = idx * 2U;
        if ((first_word_invalid == true) && (idx < 2U)) {
            out_i[idx] = 0;
            out_q[idx] = 0;
        } else {
            /* 乐鑫官方文档定义：raw_buf[2*k] = Imag(Q), raw_buf[2*k+1] = Real(I) */
            int8_t imag_q = raw_buf[base];
            int8_t real_i = raw_buf[base + 1U];
            out_i[idx] = real_i;
            out_q[idx] = imag_q;
        }
    }

    if (out_sanitized_flag != NULL) {
        *out_sanitized_flag = first_word_invalid;
    }
    return 0;
}

/*
 * 序列化 ADR-018 / ADR-110 二进制 CSI 帧（小端序，20 字节头 + N*2 字节 I/Q）。
 * 返回：写入字节数（>0），或 -1 表示参数非法/缓冲不足。
 */
static int csi_pack_adr018_frame(
    const csi_adr018_frame_t *frame,
    uint8_t *out_buf,
    size_t out_capacity
)
{
    size_t iq_pairs = 0U;
    size_t total_bytes = 0U;
    size_t idx = 0U;

    if ((frame == NULL) || (out_buf == NULL)) {
        return -1;
    }
    if ((frame->i_values == NULL) || (frame->q_values == NULL)) {
        return -1;
    }
    if ((frame->n_antennas == 0U) || (frame->n_antennas > CSI_MAX_ANTENNAS)) {
        return -1;
    }

    iq_pairs = (size_t)frame->n_antennas * (size_t)frame->n_subcarriers;
    if ((frame->n_subcarriers == 0U) || (iq_pairs > CSI_MAX_IQ_PAIRS)) {
        return -1;
    }

    total_bytes = CSI_ADR018_HEADER_BYTES + (iq_pairs * 2U);
    if (out_capacity < total_bytes) {
        return -1;
    }

    /* 按 <IBBHIIbbBB 写入 20 字节固定头 */
    csi_put_le32(out_buf, 0U, CSI_ADR018_MAGIC);
    out_buf[4U] = frame->node_id;
    out_buf[5U] = frame->n_antennas;
    csi_put_le16(out_buf, 6U, frame->n_subcarriers);
    csi_put_le32(out_buf, 8U, frame->channel_freq_mhz);
    csi_put_le32(out_buf, 12U, frame->seq);
    out_buf[16U] = (uint8_t)frame->rssi_dbm;
    out_buf[17U] = (uint8_t)frame->noise_floor_dbm;
    out_buf[18U] = frame->ppdu_type;
    out_buf[19U] = frame->flags;

    /* 按 [I0, Q0, I1, Q1, ...] 写入负载 */
    for (idx = 0U; idx < iq_pairs; idx++) {
        size_t payload_offset = CSI_ADR018_HEADER_BYTES + (idx * 2U);
        out_buf[payload_offset] = (uint8_t)frame->i_values[idx];
        out_buf[payload_offset + 1U] = (uint8_t)frame->q_values[idx];
    }

    return (int)total_bytes;
}

/*
 * 序列化 ADR-081 紧凑特征状态包（固定 60 字节，含字节 [0..56) 的 IEEE CRC32）。
 * 返回：60（成功），或 -1 表示参数非法/缓冲不足。
 */
static int csi_pack_adr081_feature_state(
    const csi_adr081_state_t *state,
    uint8_t *out_buf,
    size_t out_capacity
)
{
    uint32_t crc_val = 0U;

    if ((state == NULL) || (out_buf == NULL)) {
        return -1;
    }
    if (out_capacity < CSI_ADR081_PACKET_BYTES) {
        return -1;
    }

    memset(out_buf, 0, CSI_ADR081_PACKET_BYTES);

    /* 按 <IBBHQfffffffffHHI 写入 56 字节主体 */
    csi_put_le32(out_buf, 0U, CSI_ADR081_MAGIC);
    out_buf[4U] = state->node_id;
    out_buf[5U] = state->mode;
    csi_put_le16(out_buf, 6U, state->seq);
    csi_put_le64(out_buf, 8U, state->ts_us);
    csi_put_f32_le(out_buf, 16U, state->motion_score);
    csi_put_f32_le(out_buf, 20U, state->presence_score);
    csi_put_f32_le(out_buf, 24U, state->respiration_bpm);
    csi_put_f32_le(out_buf, 28U, state->respiration_conf);
    csi_put_f32_le(out_buf, 32U, state->heartbeat_bpm);
    csi_put_f32_le(out_buf, 36U, state->heartbeat_conf);
    csi_put_f32_le(out_buf, 40U, state->anomaly_score);
    csi_put_f32_le(out_buf, 44U, state->env_shift_score);
    csi_put_f32_le(out_buf, 48U, state->node_coherence);
    csi_put_le16(out_buf, 52U, state->quality_flags);
    csi_put_le16(out_buf, 54U, state->reserved);

    crc_val = csi_ieee_crc32(out_buf, 56U);
    csi_put_le32(out_buf, 56U, crc_val);

    return (int)CSI_ADR081_PACKET_BYTES;
}

/*
 * 格式化与 Python protocol.py frame_from_json_record() 对齐的单行 JSONL 字符串。
 * 调用者必须显式传入 data_source_tag（如物理实机 "real_hardware" 或测试 "synthetic"）。
 * 返回：写入字符数（不含末尾 '\0'），或 -1 表示缓冲不足/参数非法。
 */
static int csi_format_json_frame(
    const csi_adr018_frame_t *frame,
    double timestamp_s,
    const char *data_source_tag,
    char *out_buf,
    size_t out_capacity
)
{
    size_t iq_pairs = 0U;
    size_t used = 0U;
    int written = 0;
    size_t idx = 0U;

    if ((frame == NULL) || (data_source_tag == NULL) || (out_buf == NULL)) {
        return -1;
    }
    if ((frame->i_values == NULL) || (frame->q_values == NULL) || (out_capacity == 0U)) {
        return -1;
    }

    iq_pairs = (size_t)frame->n_antennas * (size_t)frame->n_subcarriers;
    written = snprintf(
        out_buf,
        out_capacity,
        "{\"timestamp_s\":%.6f,\"node_id\":%u,\"seq\":%lu,\"n_antennas\":%u,"
        "\"n_subcarriers\":%u,\"channel_freq_mhz\":%lu,\"rssi_dbm\":%d,"
        "\"noise_floor_dbm\":%d,\"ppdu_type\":%u,\"flags\":%u,\"i_values\":[",
        timestamp_s,
        (unsigned int)frame->node_id,
        (unsigned long)frame->seq,
        (unsigned int)frame->n_antennas,
        (unsigned int)frame->n_subcarriers,
        (unsigned long)frame->channel_freq_mhz,
        (int)frame->rssi_dbm,
        (int)frame->noise_floor_dbm,
        (unsigned int)frame->ppdu_type,
        (unsigned int)frame->flags
    );
    if ((written < 0) || ((size_t)written >= out_capacity)) {
        return -1;
    }
    used = (size_t)written;

    for (idx = 0U; idx < iq_pairs; idx++) {
        const char *sep = (idx == 0U) ? "" : ",";
        written = snprintf(
            out_buf + used,
            out_capacity - used,
            "%s%d",
            sep,
            (int)frame->i_values[idx]
        );
        if ((written < 0) || ((size_t)written >= (out_capacity - used))) {
            return -1;
        }
        used = used + (size_t)written;
    }

    written = snprintf(out_buf + used, out_capacity - used, "],\"q_values\":[");
    if ((written < 0) || ((size_t)written >= (out_capacity - used))) {
        return -1;
    }
    used = used + (size_t)written;

    for (idx = 0U; idx < iq_pairs; idx++) {
        const char *sep = (idx == 0U) ? "" : ",";
        written = snprintf(
            out_buf + used,
            out_capacity - used,
            "%s%d",
            sep,
            (int)frame->q_values[idx]
        );
        if ((written < 0) || ((size_t)written >= (out_capacity - used))) {
            return -1;
        }
        used = used + (size_t)written;
    }

    written = snprintf(
        out_buf + used,
        out_capacity - used,
        "],\"data_source\":\"%s\",\"scenario_label\":null}",
        data_source_tag
    );
    if ((written < 0) || ((size_t)written >= (out_capacity - used))) {
        return -1;
    }
    used = used + (size_t)written;

    return (int)used;
}

/* ==================== ESP-IDF 运行时固件（仅在 ESP_PLATFORM 下编译） ==================== */

#if defined(ESP_PLATFORM)

#include "sdkconfig.h"

#if defined(CONFIG_IDF_TARGET_ESP32P4) || !defined(CONFIG_ESP_WIFI_ENABLED)
#error "ESP32-P4 has no integrated Wi-Fi radio. Flash this CSI sensor node firmware onto a companion ESP32-S3 or ESP32-C6 and forward events to ESP32-P4."
#endif

#include <errno.h>

#include "esp_event.h"
#include "esp_log.h"
#include "esp_netif.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "freertos/FreeRTOS.h"
#include "freertos/event_groups.h"
#include "freertos/queue.h"
#include "freertos/task.h"
#include "lwip/inet.h"
#include "lwip/sockets.h"
#include "nvs.h"
#include "nvs_flash.h"

static const char *TAG = "csi_udp_sender";

#define WIFI_CONNECTED_BIT BIT0

typedef struct {
    size_t frame_bytes;
    uint32_t seq;
    int64_t ts_us;
    uint8_t packet[CSI_MAX_UDP_PAYLOAD_BYTES];
#if defined(CONFIG_CSI_OUTPUT_JSON_DEBUG)
    csi_adr018_frame_t meta;
    int8_t i_copy[CSI_MAX_IQ_PAIRS];
    int8_t q_copy[CSI_MAX_IQ_PAIRS];
#endif
} csi_queue_item_t;

/* ==================== 私有状态：单写多读或队列传递 ==================== */

static EventGroupHandle_t s_wifi_event_group = NULL;
static QueueHandle_t s_csi_queue = NULL;
static uint8_t s_node_id = (uint8_t)CONFIG_CSI_DEFAULT_NODE_ID;
static uint32_t s_seq_counter = 0U;
static int64_t s_last_accept_us = 0;
static int64_t s_min_interval_us = 1000000LL / CSI_DEFAULT_RATE_HZ;
static uint32_t s_dropped_queue_full = 0U;
static uint32_t s_dropped_rate_limit = 0U;
static volatile bool s_wifi_connected = false;

static uint8_t load_node_id_from_nvs(uint8_t fallback_id)
{
    nvs_handle_t handle = 0;
    esp_err_t err = ESP_OK;
    uint8_t stored_id = fallback_id;

    /* 必须在 esp_wifi_init() 之前读取并缓存 node_id，避免热点路径访存 NVS */
    err = nvs_open("csi_cfg", NVS_READONLY, &handle);
    if (err != ESP_OK) {
        return fallback_id;
    }

    err = nvs_get_u8(handle, "node_id", &stored_id);
    nvs_close(handle);
    if (err != ESP_OK) {
        return fallback_id;
    }

    return stored_id;
}

static int64_t compute_min_interval_us(uint32_t configured_hz)
{
    uint32_t clamped_hz = configured_hz;
    if (clamped_hz == 0U) {
        clamped_hz = CSI_DEFAULT_RATE_HZ;
    }
    if (clamped_hz > CSI_HARD_MAX_RATE_HZ) {
        clamped_hz = CSI_HARD_MAX_RATE_HZ;
    }
    return (int64_t)(1000000U / clamped_hz);
}

static void wifi_event_handler(
    void *arg,
    esp_event_base_t event_base,
    int32_t event_id,
    void *event_data
)
{
    (void)arg;
    (void)event_data;

    if ((event_base == WIFI_EVENT) && (event_id == WIFI_EVENT_STA_START)) {
        (void)esp_wifi_connect();
        return;
    }
    if ((event_base == WIFI_EVENT) && (event_id == WIFI_EVENT_STA_DISCONNECTED)) {
        s_wifi_connected = false;
        if (s_wifi_event_group != NULL) {
            xEventGroupClearBits(s_wifi_event_group, WIFI_CONNECTED_BIT);
        }
        ESP_LOGW(TAG, "Wi-Fi disconnected, retrying connection...");
        (void)esp_wifi_connect();
        return;
    }
    if ((event_base == IP_EVENT) && (event_id == IP_EVENT_STA_GOT_IP)) {
        s_wifi_connected = true;
        if (s_wifi_event_group != NULL) {
            xEventGroupSetBits(s_wifi_event_group, WIFI_CONNECTED_BIT);
        }
        ESP_LOGI(TAG, "Wi-Fi STA connected and IP acquired");
    }
}

/*
 * Wi-Fi CSI 接收回调：执行严格限流（默认 20 Hz / 硬上限 50 Hz）、[Im,Re]->[I,Q] 转换与
 * ADR-018 打包，随后通过有界队列交给发送任务，绝不在回调中阻塞调用 sendto()。
 */
static void csi_rx_callback(void *ctx, wifi_csi_info_t *info)
{
    int64_t now_us = 0;
    size_t pair_count = 0U;
    bool sanitized = false;
    uint8_t flags = 0U;
    int packed_len = 0;
    int8_t i_buf[CSI_MAX_IQ_PAIRS];
    int8_t q_buf[CSI_MAX_IQ_PAIRS];
    csi_adr018_frame_t frame;
    csi_queue_item_t item;
    BaseType_t enqueue_ok = pdFALSE;

    (void)ctx;
    if ((info == NULL) || (info->buf == NULL) || (s_csi_queue == NULL)) {
        return;
    }
    if (s_wifi_connected == false) {
        return;
    }

    now_us = esp_timer_get_time();
    if ((now_us - s_last_accept_us) < s_min_interval_us) {
        s_dropped_rate_limit = s_dropped_rate_limit + 1U;
        return;
    }
    s_last_accept_us = now_us;

    if ((info->len < 2U) || ((info->len % 2U) != 0U)) {
        return;
    }
    pair_count = (size_t)(info->len / 2U);
    if (pair_count > CSI_MAX_IQ_PAIRS) {
        pair_count = CSI_MAX_IQ_PAIRS;
    }

    if (csi_convert_espressif_iq_to_adr018(
            info->buf,
            pair_count,
            info->first_word_invalid,
            i_buf,
            q_buf,
            &sanitized
        ) != 0) {
        return;
    }

    if (sanitized == true) {
        flags = (uint8_t)(flags | CSI_FLAG_FIRST_WORD_SANITIZED);
    }
#if defined(CONFIG_IDF_TARGET_ESP32S3) || defined(CONFIG_IDF_TARGET_ESP32)
    if (info->rx_ctrl.cwb != 0U) {
        flags = (uint8_t)(flags | CSI_FLAG_BW40);
    }
    if (info->rx_ctrl.stbc != 0U) {
        flags = (uint8_t)(flags | CSI_FLAG_STBC);
    }
    if (info->rx_ctrl.fec_coding != 0U) {
        flags = (uint8_t)(flags | CSI_FLAG_LDPC);
    }
#endif

    memset(&frame, 0, sizeof(frame));
    frame.node_id = s_node_id;
    frame.n_antennas = 1U;
    frame.n_subcarriers = (uint16_t)pair_count;
    frame.channel_freq_mhz = csi_channel_to_freq_mhz((uint8_t)info->rx_ctrl.channel);
    frame.seq = s_seq_counter;
    frame.rssi_dbm = (int8_t)info->rx_ctrl.rssi;
    frame.noise_floor_dbm = (int8_t)info->rx_ctrl.noise_floor;
    frame.ppdu_type = CSI_PPDU_HT_LEGACY;
    frame.flags = flags;
    frame.i_values = i_buf;
    frame.q_values = q_buf;

    memset(&item, 0, sizeof(item));
    packed_len = csi_pack_adr018_frame(&frame, item.packet, sizeof(item.packet));
    if (packed_len <= 0) {
        return;
    }
    item.frame_bytes = (size_t)packed_len;
    item.seq = s_seq_counter;
    item.ts_us = now_us;
#if defined(CONFIG_CSI_OUTPUT_JSON_DEBUG)
    memcpy(item.i_copy, i_buf, pair_count * sizeof(int8_t));
    memcpy(item.q_copy, q_buf, pair_count * sizeof(int8_t));
    item.meta = frame;
    item.meta.i_values = item.i_copy;
    item.meta.q_values = item.q_copy;
#endif

    enqueue_ok = xQueueSend(s_csi_queue, &item, 0);
    if (enqueue_ok != pdTRUE) {
        s_dropped_queue_full = s_dropped_queue_full + 1U;
        return;
    }
    s_seq_counter = s_seq_counter + 1U;
}

static void csi_udp_sender_task(void *param)
{
    int sock = -1;
    struct sockaddr_in dest_addr;
    csi_queue_item_t item;
#if defined(CONFIG_CSI_OUTPUT_JSON_DEBUG)
    static char s_json_line[4096];
#endif

    (void)param;
    memset(&dest_addr, 0, sizeof(dest_addr));
    dest_addr.sin_family = AF_INET;
    dest_addr.sin_port = htons((uint16_t)CONFIG_CSI_TARGET_PORT);
    dest_addr.sin_addr.s_addr = inet_addr(CONFIG_CSI_TARGET_HOST);

    sock = socket(AF_INET, SOCK_DGRAM, IPPROTO_IP);
    if (sock < 0) {
        ESP_LOGE(TAG, "Failed to create UDP socket: errno=%d", errno);
        vTaskDelete(NULL);
        return;
    }

    ESP_LOGI(
        TAG,
        "CSI UDP sender ready -> %s:%d (node_id=%u, rate_limit<=%u Hz)",
        CONFIG_CSI_TARGET_HOST,
        CONFIG_CSI_TARGET_PORT,
        (unsigned int)s_node_id,
        (unsigned int)CONFIG_CSI_SEND_RATE_HZ
    );

    while (true) {
        BaseType_t got = xQueueReceive(s_csi_queue, &item, pdMS_TO_TICKS(500));
        if (got != pdTRUE) {
            continue;
        }
        if (s_wifi_connected == false) {
            continue;
        }

        ssize_t sent = sendto(
            sock,
            item.packet,
            item.frame_bytes,
            0,
            (struct sockaddr *)&dest_addr,
            sizeof(dest_addr)
        );
        if (sent < 0) {
            int send_err = errno;
            if (send_err == ENOMEM) {
                /* lwIP pbuf 耗尽保护：退避 100 ms，避免连续发送失败触发复位 */
                ESP_LOGW(TAG, "sendto ENOMEM, backing off %u ms", (unsigned int)CSI_ENOMEM_BACKOFF_MS);
                vTaskDelay(pdMS_TO_TICKS(CSI_ENOMEM_BACKOFF_MS));
            } else {
                ESP_LOGW(TAG, "sendto failed: errno=%d seq=%lu", send_err, (unsigned long)item.seq);
            }
            continue;
        }

#if defined(CONFIG_CSI_OUTPUT_JSON_DEBUG)
        {
            double ts_s = (double)item.ts_us / 1000000.0;
            int jlen = csi_format_json_frame(
                &item.meta,
                ts_s,
                "real_hardware",
                s_json_line,
                sizeof(s_json_line)
            );
            if (jlen > 0) {
                printf("%s\n", s_json_line);
            }
        }
#endif
    }
}

static void init_wifi_sta_and_csi(void)
{
    wifi_init_config_t init_cfg = WIFI_INIT_CONFIG_DEFAULT();
    wifi_config_t sta_cfg;
    wifi_csi_config_t csi_cfg;

    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    (void)esp_netif_create_default_wifi_sta();

    ESP_ERROR_CHECK(esp_wifi_init(&init_cfg));
    ESP_ERROR_CHECK(
        esp_event_handler_register(WIFI_EVENT, ESP_EVENT_ANY_ID, &wifi_event_handler, NULL)
    );
    ESP_ERROR_CHECK(
        esp_event_handler_register(IP_EVENT, IP_EVENT_STA_GOT_IP, &wifi_event_handler, NULL)
    );

    memset(&sta_cfg, 0, sizeof(sta_cfg));
    strncpy((char *)sta_cfg.sta.ssid, CONFIG_CSI_WIFI_SSID, sizeof(sta_cfg.sta.ssid) - 1U);
    strncpy(
        (char *)sta_cfg.sta.password,
        CONFIG_CSI_WIFI_PASSWORD,
        sizeof(sta_cfg.sta.password) - 1U
    );

    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &sta_cfg));
    ESP_ERROR_CHECK(esp_wifi_start());

    memset(&csi_cfg, 0, sizeof(csi_cfg));
    csi_cfg.lltf_en = true;
    csi_cfg.htltf_en = true;
    csi_cfg.stbc_htltf2_en = true;
    csi_cfg.ltf_merge_en = true;
    csi_cfg.channel_filter_en = true;
    csi_cfg.manu_scale = false;
    csi_cfg.shift = 0;

    ESP_ERROR_CHECK(esp_wifi_set_csi_config(&csi_cfg));
    ESP_ERROR_CHECK(esp_wifi_set_csi_rx_cb(&csi_rx_callback, NULL));
    ESP_ERROR_CHECK(esp_wifi_set_csi(true));
}

void app_main(void)
{
    esp_err_t nvs_err = nvs_flash_init();
    if ((nvs_err == ESP_ERR_NVS_NO_FREE_PAGES) || (nvs_err == ESP_ERR_NVS_NEW_VERSION_FOUND)) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        nvs_err = nvs_flash_init();
    }
    ESP_ERROR_CHECK(nvs_err);

    s_node_id = load_node_id_from_nvs((uint8_t)CONFIG_CSI_DEFAULT_NODE_ID);
    s_min_interval_us = compute_min_interval_us((uint32_t)CONFIG_CSI_SEND_RATE_HZ);
    s_wifi_event_group = xEventGroupCreate();
    s_csi_queue = xQueueCreate(CSI_QUEUE_LENGTH, sizeof(csi_queue_item_t));

    if ((s_wifi_event_group == NULL) || (s_csi_queue == NULL)) {
        ESP_LOGE(TAG, "Failed to allocate FreeRTOS synchronization objects");
        return;
    }

    init_wifi_sta_and_csi();
    xTaskCreate(
        &csi_udp_sender_task,
        "csi_udp_tx",
        CSI_TX_TASK_STACK_BYTES,
        NULL,
        CSI_TX_TASK_PRIORITY,
        NULL
    );
}

#endif /* ESP_PLATFORM */

/* ==================== 主机协议互通自测入口（仅 CSI_UDP_SENDER_HOST_TEST） ==================== */

#if defined(CSI_UDP_SENDER_HOST_TEST)

static void print_hex(const uint8_t *buf, size_t len)
{
    size_t idx = 0U;
    for (idx = 0U; idx < len; idx++) {
        printf("%02x", (unsigned int)buf[idx]);
    }
    printf("\n");
}

int main(void)
{
    /* 1. 测试乐鑫 [Im, Re] -> ADR-018 [I, Q] 转换与首字清零 */
    const int8_t raw_espressif_iq[8] = { -12, 34, 56, -78, 10, 20, -30, 40 };
    int8_t i_vals[4] = { 0, 0, 0, 0 };
    int8_t q_vals[4] = { 0, 0, 0, 0 };
    bool sanitized = false;
    csi_adr018_frame_t frame;
    csi_adr081_state_t state;
    uint8_t adr018_buf[CSI_ADR018_HEADER_BYTES + 16U];
    uint8_t adr081_buf[CSI_ADR081_PACKET_BYTES];
    char json_buf[512];
    int n018 = 0;
    int n081 = 0;
    int njson = 0;

    if (csi_convert_espressif_iq_to_adr018(
            raw_espressif_iq, 4U, true, i_vals, q_vals, &sanitized
        ) != 0) {
        return 1;
    }

    memset(&frame, 0, sizeof(frame));
    frame.node_id = 3U;
    frame.n_antennas = 1U;
    frame.n_subcarriers = 4U;
    frame.channel_freq_mhz = csi_channel_to_freq_mhz(6U);
    frame.seq = 42U;
    frame.rssi_dbm = -48;
    frame.noise_floor_dbm = -92;
    frame.ppdu_type = CSI_PPDU_HE_SU;
    frame.flags = (uint8_t)(CSI_FLAG_STBC | (sanitized == true ? CSI_FLAG_FIRST_WORD_SANITIZED : 0U));
    frame.i_values = i_vals;
    frame.q_values = q_vals;

    n018 = csi_pack_adr018_frame(&frame, adr018_buf, sizeof(adr018_buf));
    if (n018 <= 0) {
        return 2;
    }

    memset(&state, 0, sizeof(state));
    state.node_id = 2U;
    state.mode = 1U;
    state.seq = 99U;
    state.ts_us = 123456789ULL;
    state.motion_score = 0.25f;
    state.presence_score = 0.80f;
    state.respiration_bpm = 15.0f;
    state.respiration_conf = 0.88f;
    state.heartbeat_bpm = 72.0f;
    state.heartbeat_conf = 0.61f;
    state.anomaly_score = 0.10f;
    state.env_shift_score = 0.05f;
    state.node_coherence = 0.92f;
    state.quality_flags = 0x0007U;
    state.reserved = 0U;

    n081 = csi_pack_adr081_feature_state(&state, adr081_buf, sizeof(adr081_buf));
    if (n081 != (int)CSI_ADR081_PACKET_BYTES) {
        return 3;
    }

    njson = csi_format_json_frame(&frame, 1.25, "synthetic", json_buf, sizeof(json_buf));
    if (njson <= 0) {
        return 4;
    }

    printf("ADR018=");
    print_hex(adr018_buf, (size_t)n018);
    printf("ADR081=");
    print_hex(adr081_buf, (size_t)n081);
    printf("JSON=%s\n", json_buf);
#if defined(CSI_USE_CALIBRATION_CONFIG)
    {
        csi_calibration_profile_t calib;
        uint32_t calc_crc = 0U;
        uint16_t mask_ones = 0U;
        uint16_t sc_idx = 0U;
        csi_calibration_load_default(&calib);
        calc_crc = csi_compute_calibration_crc32(&calib);
        for (sc_idx = 0U; sc_idx < calib.n_subcarriers; sc_idx++) {
            if (calib.active_subcarrier_mask[sc_idx] != 0U) {
                mask_ones = (uint16_t)(mask_ones + 1U);
            }
        }
        printf(
            "CALIB=ok:%d,node:%u,nsc:%u,active:%u,mask_ones:%u,grade:%c,pres:%.6f,fall:%.6f,clutter0:%.6f,noise0:%.6f,crc:%08x,calc_crc:%08x\n",
            csi_verify_calibration_profile(&calib) ? 1 : 0,
            (unsigned int)calib.node_id,
            (unsigned int)calib.n_subcarriers,
            (unsigned int)calib.active_subcarrier_count,
            (unsigned int)mask_ones,
            CSI_CALIB_SNR_GRADE_CHAR,
            (double)calib.presence_threshold,
            (double)calib.fall_accel_threshold,
            (double)calib.static_clutter_amp[0U],
            (double)calib.amp_noise_floor[0U],
            (unsigned int)calib.profile_crc32,
            (unsigned int)calc_crc
        );
    }
#endif
    return 0;
}

#endif /* CSI_UDP_SENDER_HOST_TEST */
