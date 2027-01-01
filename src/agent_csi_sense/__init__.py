"""agent-csi-sense: Wi-Fi CSI spatial sensing and vital-sign toolkit."""

from agent_csi_sense.calibration import (
    RoomCalibrationProfile,
    calibrate_from_frames,
    export_firmware_config_header,
    load_calibration_profile,
    save_calibration_profile,
)
from agent_csi_sense.fusion import (
    MultiNodeFusionReport,
    fuse_files,
    fuse_node_frames,
)
from agent_csi_sense.models import (
    DEFAULT_DISCLAIMER,
    Adr018Flags,
    AnalysisReport,
    CsiFrame,
    DataSourceType,
    FeatureStatePacket,
    FrameSnapshot,
    PpduType,
    SensingEvent,
    VitalEstimate,
    VitalStatus,
)
from agent_csi_sense.protocol import (
    ESP32_CSI_MAGIC,
    RUVIEW_FEATURE_STATE_MAGIC,
    decode_any_packet,
    decode_feature_state,
    encode_adr018_frame,
    encode_feature_state,
    parse_adr018_frame,
    parse_adr018_stream,
)

__version__ = "0.4.0"

__all__ = [
    "__version__",
    "DEFAULT_DISCLAIMER",
    "Adr018Flags",
    "AnalysisReport",
    "CsiFrame",
    "DataSourceType",
    "ESP32_CSI_MAGIC",
    "FeatureStatePacket",
    "FrameSnapshot",
    "MultiNodeFusionReport",
    "PpduType",
    "RUVIEW_FEATURE_STATE_MAGIC",
    "RoomCalibrationProfile",
    "SensingEvent",
    "VitalEstimate",
    "VitalStatus",
    "calibrate_from_frames",
    "decode_any_packet",
    "decode_feature_state",
    "encode_adr018_frame",
    "encode_feature_state",
    "export_firmware_config_header",
    "fuse_files",
    "fuse_node_frames",
    "load_calibration_profile",
    "parse_adr018_frame",
    "parse_adr018_stream",
    "save_calibration_profile",
]
