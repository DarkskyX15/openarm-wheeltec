# lerobot_robot_openarm_wheeltec

[中文说明](README.zh-CN.md)

LeRobot 0.7 robot plugin combining a bimanual OpenArm follower (`can0` left, `can1` right, Classic CAN 1 Mbps) with a WHEELTEC C50C 3-wheel omnidirectional chassis (UART3, 115200 8N1).

## Features

- **LeRobot 0.7 auto-discovery**: package name `lerobot_robot_openarm_wheeltec`, registered robot type `openarm_wheeltec` (`--robot.type=openarm_wheeltec`).
- **Offline-first & zero-hardware import**: `protocol`, `simulator`, `base`, and `arms` import and test without `pyserial`, `python-can`, or hardware access.
- **Minimal base observation by default**: exposes `x.vel`, `y.vel`, `theta.vel` (`m/s`, `m/s`, `rad/s`, ROS REP-103 right-handed frame). Detailed telemetry (`imu.*`, `battery.volt`, `base.enabled`, host-integrated `x.pos`/`y.pos`/`theta.pos`) is opt-in via `base_config`.
- **Host-side deadman watchdog**: stock WHEELTEC C50C firmware ships with `SecurityLevel = 1` (command-loss auto-stop disabled). `WheeltecOmniBase` runs a local watchdog (default 250 ms) that transmits zero velocity on command timeout, stale uplink telemetry, `hold()`, or `disconnect()`, and verifies stop completion from 20 Hz uplink feedback.
- **Symmetric `invert_left_gripper` option**: handles OpenArm 2.0 stations where the left gripper opens in positive degrees (`0° -> +46°`) while the right gripper opens in negative degrees (`0° -> -46°`) by mirroring observations, actions, and underlying left-gripper joint limits together.

## Safety Notes (Before Any Real-Hardware Run)

1. Connect the chassis via **C50C UART3** (never UART1, which is shared with STM32 bootloader flashing).
2. Keep the hardware **E-stop pressed / enable switch OFF** during power-on to skip the firmware's 10–12 s boot self-check (`0.2 m/s` forward motion).
3. Strongly consider flashing C50C firmware with `SecurityLevel = 0` as a hardware-level backup watchdog before untethered floor driving.

## Keyboard Teleoperation (External Test Script)

The interactive keyboard test script lives outside the installable library at `scripts/keyboard_teleop.py` and **requires an explicit `--config <station.yaml>`** so hardware ports, limits, gains, and gripper sign conventions always come from a single station config file:

```bash
# 1. Offline simulator smoke test (zero hardware)
python scripts/keyboard_teleop.py --config configs/station_dy3070.example.yaml --simulate

# 2. Passive read-only base check on hardware (keep E-stop pressed, zero TX bytes)
python scripts/keyboard_teleop.py --config configs/station_dy3070.example.yaml --base-only --read-only --detailed-obs

# 3. Low-speed base-only bench test (elevate wheels first; release E-stop after 13 s boot window)
python scripts/keyboard_teleop.py --config configs/station_dy3070.example.yaml --base-only

# 4. Bimanual OpenArm-only keyboard test (syncs arm targets to current pose on startup)
python scripts/keyboard_teleop.py --config configs/station_dy3070.example.yaml --arms-only

# 5. Combined base + bimanual OpenArm keyboard test
python scripts/keyboard_teleop.py --config configs/station_dy3070.example.yaml
```

## Offline Validation

```bash
pip install -e '.[dev]'
pytest
```
