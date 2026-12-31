"""Offline tests for the external config-driven scripts/keyboard_teleop.py tool."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "keyboard_teleop.py"
EXAMPLE_CONFIG = REPO_ROOT / "configs" / "station_dy3070.example.yaml"


def _load_teleop_module():
    spec = importlib.util.spec_from_file_location("openarm_wheeltec_script_teleop", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


teleop = _load_teleop_module()


def test_station_example_config_loads_and_matches_dy3070() -> None:
    cfg = teleop.load_station_config(EXAMPLE_CONFIG)
    assert cfg.robot_id == "my_bimanual_follower"
    assert cfg.enable_arms is True
    assert cfg.enable_base is True
    assert cfg.invert_left_gripper is True
    assert cfg.left_arm_config.port == "can0"
    assert cfg.right_arm_config.port == "can1"
    assert cfg.left_arm_config.use_can_fd is False
    assert cfg.left_arm_config.position_kp[0] == 30.0
    assert cfg.base_config.port.endswith("usb-WCH.CN_USB_Single_Serial_0002-if00")
    assert cfg.base_config.max_vx_ms == 0.30
    assert cfg.teleop.linear_speed_ms == 0.10
    assert cfg.teleop.angular_speed_rads == 0.25


def test_config_loader_fails_closed_on_unknown_key_wrong_type_and_speed_limit(
    tmp_path: Path,
) -> None:
    bad_type = tmp_path / "bad_type.yaml"
    bad_type.write_text("robot:\n  type: wrong_robot\n", encoding="utf-8")
    with pytest.raises(ValueError, match="openarm_wheeltec"):
        teleop.load_station_config(bad_type)

    unknown_key = tmp_path / "unknown.yaml"
    unknown_key.write_text(
        EXAMPLE_CONFIG.read_text(encoding="utf-8") + "\nextra_section:\n  foo: 1\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unknown key"):
        teleop.load_station_config(unknown_key)

    overspeed = tmp_path / "overspeed.yaml"
    overspeed.write_text(
        EXAMPLE_CONFIG.read_text(encoding="utf-8").replace(
            "linear_speed_ms: 0.10", "linear_speed_ms: 0.50"
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="exceeds"):
        teleop.load_station_config(overspeed)


def test_teleop_cli_requires_config_flag() -> None:
    with pytest.raises(SystemExit) as exc:
        teleop.main(["--simulate"])
    assert exc.value.code != 0


def test_key_mapper_terminal_pulse_and_auto_expiry() -> None:
    mapper = teleop.KeyVelocityMapper(linear_speed_ms=0.20, angular_speed_rads=0.40, key_hold_s=0.20)
    assert mapper.current_velocity(0.0) == (0.0, 0.0, 0.0)

    assert mapper.on_key_pulse("w", 1.0) == "move"
    assert mapper.current_velocity(1.05) == (0.20, 0.0, 0.0)

    assert mapper.on_key_pulse("s", 1.08) == "move"
    assert mapper.current_velocity(1.10) == (-0.20, 0.0, 0.0)

    assert mapper.current_velocity(1.35) == (0.0, 0.0, 0.0)


def test_key_mapper_diagonal_rotation_scale_and_space_stop() -> None:
    mapper = teleop.KeyVelocityMapper(linear_speed_ms=0.20, angular_speed_rads=0.50)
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


def test_arm_keyboard_controller_selection_limits_and_sync() -> None:
    ctrl = teleop.ArmKeyboardController(joint_step_deg=3.0, gripper_step_deg=10.0)
    ctrl.sync_from_observation({"left_joint_1.pos": 10.0, "right_joint_4.pos": 20.0})

    assert ctrl.handle_key("i") == "arm_move"
    assert ctrl.targets["left_joint_1.pos"] == 13.0
    assert ctrl.handle_key("k") == "arm_move"
    assert ctrl.targets["left_joint_1.pos"] == 10.0

    assert ctrl.handle_key("o") == "arm_move"
    assert ctrl.targets["left_gripper.pos"] == -10.0
    assert ctrl.handle_key("u") == "arm_move"
    assert ctrl.targets["left_gripper.pos"] == 0.0
    assert ctrl.handle_key("u") == "arm_move"
    assert ctrl.targets["left_gripper.pos"] == 0.0

    assert ctrl.handle_key("r") == "arm_select"
    assert ctrl.handle_key("4") == "arm_select"
    assert ctrl.active_key == "right_joint_4.pos"
    assert ctrl.handle_key("i") == "arm_move"
    assert ctrl.targets["right_joint_4.pos"] == 23.0


def test_teleop_cli_offline_simulator_modes_with_station_config() -> None:
    base_args = ["--config", str(EXAMPLE_CONFIG), "--simulate", "--input", "terminal", "--duration", "0.15"]
    assert teleop.main(base_args) == 0
    assert teleop.main([*base_args, "--base-only"]) == 0
    assert teleop.main([*base_args, "--arms-only"]) == 0
    assert teleop.main([*base_args, "--read-only", "--detailed-obs"]) == 0
