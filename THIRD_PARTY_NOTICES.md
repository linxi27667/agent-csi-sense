# Third-Party Notices

`agent-csi-sense` is an independent Python library, CLI, and Stdio MCP server
licensed under the MIT License (see `LICENSE`).

This project draws architectural, protocol, and signal-processing design
knowledge from the following open-source project. No Rust binaries, pretrained
neural weights, vendored patches, or firmware blobs are redistributed here.

## ruvnet/RuView

- **Upstream repository:** https://github.com/ruvnet/RuView
- **Reference fork used during research:** https://github.com/linxi27667/RuView (`main` @ `b7742c9`)
- **Copyright:** Copyright (c) 2024 rUv
- **License:** MIT License (with dual MIT OR Apache-2.0 noted in upstream `NOTICE`;
  upstream `LICENSE` carries MIT License text)
- **Reference checkout policy:** Referenced upstream only (not vendored into this repo; optional local path configurable via `AGENT_CSI_SENSE_RUVIEW_DIR`)
- **Design elements absorbed and re-implemented cleanly in Python/NumPy:**
  - ADR-018 / ADR-110 ESP32 binary CSI frame wire format (`magic = 0xC5110001`,
    20-byte little-endian header, signed `int8` I/Q pairs, PPDU type and flag bits)
  - Sibling packet magic registry (`0xC5110002`–`0xC5110007`) for UDP demuxing
  - ADR-081 compact feature-state wire layout (`rv_feature_state_t`, 60 bytes,
    IEEE CRC32 integrity check)
  - Hampel outlier filter (MAD scale `1.4826`, zero-MAD guard `1e-15`)
  - EMA static-component residual preprocessor (`alpha = 0.05` default)
  - Variance-ratio & online-variance subcarrier sensitivity selection
  - 2nd-order pole-clamped IIR resonator bandpass filtering with NaN/Inf self-healing
  - Breathing extractor (0.1–0.5 Hz, weighted fusion, zero-crossing BPM,
    autocorrelation regularity × cycle-coverage confidence, active stale-lock reset)
  - Heart-rate extractor (0.8–2.0 Hz cascaded resonators, inter-subcarrier phase
    coherence weighting, autocorrelation peak with breathing-harmonic rejection,
    single-stage corroboration cap, 40–180 BPM plausibility gate)
  - Presence Schmitt-trigger hysteresis and clear debounce (RuView issue #996)
  - Phase-acceleration fall detection with consecutive-frame debounce and cooldown
    (RuView issue #263)
  - Welford online z-score + adult clinical-range anomaly alerts
    (`wifi-densepose-vitals/src/anomaly.rs`)
  - Deterministic physics-based synthetic CSI scenario modeling (`mock_csi.c`)
  - Strict honesty principle: distinguishing simulated/replay outputs from
    unvalidated live hardware captures, and never claiming clinical accuracy
    without paired ground-truth evaluation.

## Excluded Upstream Third-Party Material

Upstream `RuView` contains `firmware/openwrt-wn586x3/patches/1001-mtk-mt76-mt7915-csi-implement-csi-support-REBASED.patch`
(MediaTek `BSD-3-Clause-Clear`), Hugging Face model weights, and Cognitum/Rust
workspace crates. None of those materials are copied or bundled in
`agent-csi-sense`.
