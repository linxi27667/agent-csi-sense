# AGENTS.md — agent-csi-sense

This repository provides a clean, standalone Python (`uv`) Wi-Fi CSI spatial
sensing and vital-sign monitoring toolkit inspired by `ruvnet/RuView` (MIT).

## Core Engineering & Safety Rules

1. **Data provenance honesty (non-negotiable):**
   - Every frame, vital estimate, event, and report MUST carry `data_source`
     (`real_hardware`, `synthetic`, `replay_synthetic`, `replay_hardware`, or
     `replay_unknown`) and `is_simulated_or_unverified`.
   - Never label synthetic, simulated, or unprovenanced replay files as
     `real_hardware`.
   - Never claim clinical or medical-device accuracy. All outputs default to
     `clinical_grade = False` and `validation_status = "unvalidated_prototype"`.
2. **Protocol fidelity:**
   - Binary ADR-018 frame format (`0xC5110001`), ADR-110 byte 18-19 extensions,
     sibling magics (`0xC5110002`–`0xC5110007`), and ADR-081 60-byte feature
     state (`0xC5110006` + IEEE CRC32) must stay byte-exact with
     `docs/ESP32_CSI_PROTOCOL.md`.
3. **Hardware decoupling:**
   - Offline DSP and detectors (`signal.py`, `detectors.py`) must remain pure
     and runnable with zero physical hardware.
   - Optional serial support (`pyserial`) must be imported lazily so the core
     package runs with only `numpy` and `pydantic`.
4. **Scope isolation:**
   - Do not modify or reference any PCB / EasyEDA repository from this project.
   - Do not vendor `RuView` firmware blobs, Rust crates, or pretrained weights
     into this repository.
5. **Verification before commit:**
   - Run `uv run pytest` and `uv run ruff check src tests`.
   - Never commit large captured `.bin`/`.jsonl`/`.csv` files outside tiny
     explicit test fixtures.

## Quick Commands

```bash
uv run agent-csi-sense doctor
uv run agent-csi-sense simulate --scenario eldercare_demo --output out.jsonl
uv run agent-csi-sense analyze --input out.jsonl
uv run agent-csi-sense detect-events --input out.jsonl
uv run agent-csi-sense mcp
uv run pytest
```
