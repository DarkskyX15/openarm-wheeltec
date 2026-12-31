"""Offline tests for the keyboard teleoperation mapper and simulator CLI."""

from __future__ import annotations

import math

import pytest

from lerobot_robot_openarm_wheeltec.keyboard_teleop import KeyVelocityMapper, main


def test_key_mapper_terminal_pulse_and_auto_expiry() -> None:
    mapper = KeyVelocityMapper(linear_speed_ms=0.20, angular_speed_rads=0.40, key_hold_s=0.20)
    assert mapper.current_velocity(0.0) == (0.0, 0.0, 0.0)

    assert mapper.on_key_pulse("w", 1.0) == "move"
    assert mapper.current_velocity(1.05) == (0.20, 0.0, 0.0)

    # Opposite direction immediately reverses without needing expiry.
    assert mapper.on_key_pulse("s", 1.08) == "move"
    assert mapper.current_velocity(1.10) == (-0.20, 0.0, 0.0)

    # Auto-expires cleanly back to zero after key_hold_s (prevents stuck keys over SSH).
    assert mapper.current_velocity(1.35) == (0.0, 0.0, 0.0)


def test_key_mapper_diagonal_rotation_scale_and_space_stop() -> None:
    mapper = KeyVelocityMapper(linear_speed_ms=0.20, angular_speed_rads=0.50)
    mapper.on_key_down("w")
    mapper.on_key_down("a")
    mapper.on_key_down("q")
    assert mapper.current_velocity(0.0) == (0.20, 0.20, 0.50)

    mapper.on_key_down("[")
    vx, vy, vz = mapper.current_velocity(0.0)
    assert math.isclose(vx, 0.18, abs_tol=1e-6)
    assert math.isclose(vy, 0.18, abs_tol=1e-6)
    assert math.isclose(vz, 0.45, abs_tol=1e-6)

    assert mapper.on_key_down(" ") == "stop"
    assert mapper.current_velocity(0.0) == (0.0, 0.0, 0.0)

    # Release keys cleanly.
    mapper.on_key_up("w")
    assert mapper.current_velocity(0.0) == (0.0, 0.0, 0.0)


def test_teleop_cli_rejects_speed_above_ceiling() -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--simulate", "--linear-speed", "0.50", "--max-linear", "0.30"])
    assert exc.value.code != 0


def test_teleop_cli_offline_simulator_smoke() -> None:
    rc = main(["--simulate", "--input", "terminal", "--duration", "0.2", "--hz", "20"])
    assert rc == 0


def test_teleop_cli_offline_readonly_smoke() -> None:
    rc = main(["--simulate", "--read-only", "--detailed-obs", "--input", "terminal", "--duration", "0.2"])
    assert rc == 0
