"""Offline tests for WheeltecOmniBase and FakeWheeltecC50C firmware simulator."""

from __future__ import annotations

import math
import time

import pytest

from lerobot_robot_openarm_wheeltec.base import WheeltecBaseConfig, WheeltecOmniBase
from lerobot_robot_openarm_wheeltec.simulator import FakeC50CConfig, FakeWheeltecC50C


def test_minimal_vs_detailed_observation_features() -> None:
    minimal = WheeltecBaseConfig(simulate=True)
    assert minimal.observation_feature_keys() == ("x.vel", "y.vel", "theta.vel")

    with_imu = WheeltecBaseConfig(simulate=True, include_imu=True)
    assert "imu.az" in with_imu.observation_feature_keys()
    assert "battery.volt" not in with_imu.observation_feature_keys()
    assert "x.pos" not in with_imu.observation_feature_keys()

    detailed = WheeltecBaseConfig(simulate=True, include_detailed_obs=True)
    assert set(detailed.observation_feature_keys()) == {
        "x.vel",
        "y.vel",
        "theta.vel",
        "imu.ax",
        "imu.ay",
        "imu.az",
        "imu.gx",
        "imu.gy",
        "imu.gz",
        "battery.volt",
        "base.enabled",
        "x.pos",
        "y.pos",
        "theta.pos",
    }


def test_base_watchdog_stops_chassis_even_when_firmware_security_level_is_1() -> None:
    # Stock C50C firmware runs SecurityLevel=1 (NO firmware command-loss timeout!).
    sim = FakeWheeltecC50C(FakeC50CConfig(security_level=1, battery_v=25.0))
    cfg = WheeltecBaseConfig(
        watchdog_timeout_s=0.12,
        tx_rate_hz=40.0,
        stale_telemetry_timeout_s=0.4,
        include_detailed_obs=True,
    )
    base = WheeltecOmniBase(cfg, transport=sim)
    base.connect()
    try:
        # Refresh velocity briefly so the simulated ramp accelerates.
        for _ in range(6):
            base.send_velocity(0.20, -0.10, 0.30)
            time.sleep(0.03)

        obs_moving = base.get_observation()
        assert obs_moving["x.vel"] > 0.08
        assert obs_moving["base.enabled"] == 1.0
        assert math.isclose(obs_moving["battery.volt"], 25.0, abs_tol=0.02)

        # Stop sending commands without calling stop(): host watchdog must intervene.
        time.sleep(0.45)
        assert base.watchdog_tripped is True
        assert base.applied_velocity == (0.0, 0.0, 0.0)

        obs_stopped = base.get_observation()
        assert abs(obs_stopped["x.vel"]) < 0.02
        assert abs(obs_stopped["y.vel"]) < 0.02
        assert abs(obs_stopped["theta.vel"]) < 0.05
        # Host-integrated odometry should reflect positive forward travel.
        assert obs_stopped["x.pos"] > 0.01
    finally:
        receipt = base.disconnect()
        assert receipt is not None
        assert receipt.stop_confirmed is True


def test_base_rejects_out_of_bounds_velocity_fail_closed() -> None:
    sim = FakeWheeltecC50C(FakeC50CConfig())
    cfg = WheeltecBaseConfig(max_vx_ms=0.25, max_vy_ms=0.25, max_vz_rads=0.40)
    base = WheeltecOmniBase(cfg, transport=sim)
    base.connect()
    try:
        with pytest.raises(ValueError, match="exceeds configured limit"):
            base.send_velocity(0.50, 0.0, 0.0)
        assert base.applied_velocity == (0.0, 0.0, 0.0)
    finally:
        base.disconnect()


def test_base_read_only_mode_blocks_writes_and_reads_estop_telemetry() -> None:
    sim = FakeWheeltecC50C(FakeC50CConfig(estop_active=True, battery_v=25.3))
    cfg = WheeltecBaseConfig(read_only=True, include_status=True)
    base = WheeltecOmniBase(cfg, transport=sim)
    base.connect()
    try:
        assert base.action_features() == {}
        obs = base.get_observation()
        assert obs["base.enabled"] == 0.0
        assert math.isclose(obs["battery.volt"], 25.3, abs_tol=0.02)
        with pytest.raises(PermissionError):
            base.send_velocity(0.1, 0.0, 0.0)
        assert sim.received_commands == []
    finally:
        base.disconnect()


def test_base_stop_confirms_on_estop_and_low_voltage() -> None:
    sim = FakeWheeltecC50C(FakeC50CConfig(battery_v=24.0))
    base = WheeltecOmniBase(WheeltecBaseConfig(include_status=True), transport=sim)
    base.connect()
    try:
        sim.set_battery_voltage(19.2)
        time.sleep(0.15)
        obs = base.get_observation()
        assert obs["base.enabled"] == 0.0
        receipt = base.stop(timeout_s=0.5)
        assert receipt.stop_confirmed is True
        assert receipt.flag_stop == 1
    finally:
        base.disconnect()


def test_base_detects_stale_telemetry() -> None:
    sim = FakeWheeltecC50C(FakeC50CConfig())
    cfg = WheeltecBaseConfig(stale_telemetry_timeout_s=0.15)
    base = WheeltecOmniBase(cfg, transport=sim)
    base.connect()
    try:
        assert base.get_observation()["x.vel"] == 0.0
        sim.set_emit_uplink(False)
        time.sleep(0.22)
        with pytest.raises(TimeoutError, match="stale"):
            base.get_observation()
        with pytest.raises(TimeoutError, match="stale"):
            base.send_velocity(0.1, 0.0, 0.0)
    finally:
        base.disconnect()
