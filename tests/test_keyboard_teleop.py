"""Offline tests for the keyboard teleoperation mapper, arm controller, and simulator CLI."""

from __future__ import annotations

import math

import pytest

from lerobot_robot_openarm_wheeltec.keyboard_teleop import (
    ArmKeyboardController,
    KeyVelocityMapper,
    main,
)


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

    mapper.on_key_up("w")
    assert mapper.current_velocity(0.0) == (0.0, 0.0, 0.0)


def test_arm_keyboard_controller_selection_limits_and_sync() -> None:
    ctrl = ArmKeyboardController(joint_step_deg=3.0, gripper_step_deg=10.0)
    ctrl.sync_from_observation({"left_joint_1.pos": 10.0, "right_joint_4.pos": 20.0})
    assert ctrl.targets["left_joint_1.pos"] == 10.0
    assert ctrl.targets["right_joint_4.pos"] == 20.0

    # Active starts at left joint_1; i/k increments/decrements by joint_step_deg.
    assert ctrl.handle_key("i") == "arm_move"
    assert ctrl.targets["left_joint_1.pos"] == 13.0
    assert ctrl.handle_key("k") == "arm_move"
    assert ctrl.targets["left_joint_1.pos"] == 10.0

    # Quick gripper open/close follows canonical negative-open [-65, 0] limits.
    assert ctrl.handle_key("o") == "arm_move"
    assert ctrl.targets["left_gripper.pos"] == -10.0
    assert ctrl.handle_key("u") == "arm_move"
    assert ctrl.targets["left_gripper.pos"] == 0.0
    assert ctrl.handle_key("u") == "arm_move"
    assert ctrl.targets["left_gripper.pos"] == 0.0  # clamped at 0.0

    # Switch to right arm joint_4 and test lower limit clamping at 0.0.
    assert ctrl.handle_key("r") == "arm_select"
    assert ctrl.handle_key("4") == "arm_select"
    assert ctrl.active_key == "right_joint_4.pos"
    assert ctrl.handle_key("i") == "arm_move"
    assert ctrl.targets["right_joint_4.pos"] == 23.0

    # Tab toggles back to left arm.
    assert ctrl.handle_key("\t") == "arm_select"
    assert ctrl.active_side == "left"


def test_teleop_cli_rejects_speed_above_ceiling() -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--simulate", "--linear-speed", "0.50", "--max-linear", "0.30"])
    assert exc.value.code != 0


def test_teleop_cli_offline_simulator_modes_smoke() -> None:
    assert main(["--simulate", "--input", "terminal", "--duration", "0.15", "--hz", "20"]) == 0
    assert (
        main(
            [
                "--simulate",
                "--with-arms",
                "--invert-left-gripper",
                "--soft-gains",
                "--input",
                "terminal",
                "--duration",
                "0.15",
                "--hz",
                "20",
            ]
        )
        == 0
    )
    assert main(["--simulate", "--arms-only", "--input", "terminal", "--duration", "0.15"]) == 0
    assert (
        main(
            [
                "--simulate",
                "--read-only",
                "--detailed-obs",
                "--input",
                "terminal",
                "--duration",
                "0.15",
            ]
        )
        == 0
    )
