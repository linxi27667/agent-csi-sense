idf_component_register(
    SRCS "csi_udp_sender.c"
    INCLUDE_DIRS "."
    PRIV_REQUIRES esp_wifi esp_event esp_netif nvs_flash lwip esp_timer log freertos
)
