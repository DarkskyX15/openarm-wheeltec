"""Offline tests for BiOpenArmAdapter and the combined OpenArmWheeltec LeRobot plugin."""

from __future__ import annotations

import importlib
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from lerobot_robot_openarm_wheeltec.arms import BiOpenArmAdapter, OpenArmArmConfig
from lerobot_robot_openarm_wheeltec.base import WheeltecBaseConfig


def _install_lerobot_shim(monkeypatch: pytest.MonkeyPatch) -> dict[str, type]:
    """Install a minimal LeRobot 0.7 API shim when upstream ``lerobot`` is absent."""
    registry: dict[str, type] = {}

    lerobot_mod = types.ModuleType("lerobot")
    types_mod = types.ModuleType("lerobot.lerobot_types")
    types_mod.RobotAction = dict[str, Any]
    types_mod.RobotObservation = dict[str, Any]

    cameras_mod = types.ModuleType("lerobot.cameras")
    cameras_mod.CameraConfig = object

    robots_mod = types.ModuleType("lerobot.robots")
    config_mod = types.ModuleType("lerobot.robots.config")

    @dataclass(kw_only=True)
    class RobotConfig:
        id: str | None = None
        calibration_dir: Path | None = None

        def __post_init__(self) -> None:
            return None

        @classmethod
        def register_subclass(cls, name: str):
            def decorator(subcls: type) -> type:
                registry[name] = subcls
                subcls.type = name
                return subcls

            return decorator

    config_mod.RobotConfig = RobotConfig

    robot_mod = types.ModuleType("lerobot.robots.robot")

    class Robot:
        supports_command_hold: bool = False
        supports_position_hold: bool = False

        def __init__(self, config: RobotConfig) -> None:
            self.id = config.id
            self.calibration_dir = config.calibration_dir

        def hold(self) -> None:
            raise NotImplementedError

    robot_mod.Robot = Robot

    utils_mod = types.ModuleType("lerobot.utils")
    decorators_mod = types.ModuleType("lerobot.utils.decorators")

    def check_if_already_connected(fn):
        def wrapper(self, *args, **kwargs):
            if self.is_connected:
                raise RuntimeError("Already connected")
            return fn(self, *args, **kwargs)

        return wrapper

    def check_if_not_connected(fn):
        def wrapper(self, *args, **kwargs):
            if not self.is_connected:
                raise RuntimeError("Not connected")
            return fn(self, *args, **kwargs)

        return wrapper

    decorators_mod.check_if_already_connected = check_if_already_connected
    decorators_mod.check_if_not_connected = check_if_not_connected

    for name, mod in [
        ("lerobot", lerobot_mod),
        ("lerobot.lerobot_types", types_mod),
        ("lerobot.cameras", cameras_mod),
        ("lerobot.robots", robots_mod),
        ("lerobot.robots.config", config_mod),
        ("lerobot.robots.robot", robot_mod),
        ("lerobot.utils", utils_mod),
        ("lerobot.utils.decorators", decorators_mod),
    ]:
        monkeypatch.setitem(sys.modules, name, mod)

    # Force clean import of plugin modules against the shim.
    for mod_name in [
        "lerobot_robot_openarm_wheeltec.config_openarm_wheeltec",
        "lerobot_robot_openarm_wheeltec.openarm_wheeltec",
    ]:
        monkeypatch.delitem(sys.modules, mod_name, raising=False)

    return registry


def test_bimanual_adapter_symmetric_left_gripper_inversion() -> None:
    adapter = BiOpenArmAdapter(
        OpenArmArmConfig(port="can0", side="left", use_can_fd=False),
        OpenArmArmConfig(port="can1", side="right", use_can_fd=False),
        invert_left_gripper=True,
        simulate=True,
    )
    # Underlying left gripper limits must be mirrored from (-65, 0) to (0, 65).
    assert adapter.left_arm.joint_limits["gripper"] == (0.0, 65.0)
    assert adapter.right_arm.joint_limits["gripper"] == (-65.0, 0.0)

    adapter.connect()
    try:
        # Command both grippers to canonical -35 deg (open).
        sent = adapter.send_action(
            {
                "left_joint_1.pos": 10.0,
                "left_gripper.pos": -35.0,
                "right_joint_1.pos": -10.0,
                "right_gripper.pos": -35.0,
            }
        )
        # Physical left arm received +35 deg (not clipped to 0!); canonical return stays -35 deg.
        assert adapter.left_arm.get_observation()["gripper.pos"] == 35.0
        assert adapter.right_arm.get_observation()["gripper.pos"] == -35.0
        assert sent["left_gripper.pos"] == -35.0
        assert sent["right_gripper.pos"] == -35.0

        obs = adapter.get_observation()
        assert obs["left_gripper.pos"] == -35.0
        assert obs["right_gripper.pos"] == -35.0
        assert obs["left_joint_1.pos"] == 10.0
        assert obs["right_joint_1.pos"] == -10.0
    finally:
        adapter.disconnect()


def test_bimanual_adapter_camera_collision_fails_closed() -> None:
    with pytest.raises(ValueError, match="collide"):
        BiOpenArmAdapter(
            OpenArmArmConfig(port="can0", side="left", cameras={"wrist": object()}),
            OpenArmArmConfig(port="can1", side="right"),
            top_level_cameras={"wrist": object()},
            simulate=True,
        )


def test_openarm_wheeltec_plugin_offline_lifecycle_and_minimal_obs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry = _install_lerobot_shim(monkeypatch)
    cfg_mod = importlib.import_module("lerobot_robot_openarm_wheeltec.config_openarm_wheeltec")
    rob_mod = importlib.import_module("lerobot_robot_openarm_wheeltec.openarm_wheeltec")

    OpenArmWheeltecConfig = cfg_mod.OpenArmWheeltecConfig
    OpenArmWheeltec = rob_mod.OpenArmWheeltec

    assert registry["openarm_wheeltec"] is OpenArmWheeltecConfig
    assert OpenArmWheeltec.name == "openarm_wheeltec"
    assert OpenArmWheeltec.supports_position_hold is False
    assert OpenArmWheeltec.supports_command_hold is True

    cfg = OpenArmWheeltecConfig(
        id="sim_mobile_openarm",
        simulate=True,
        invert_left_gripper=True,
        base_config=WheeltecBaseConfig(max_vx_ms=0.3, max_vy_ms=0.3, max_vz_rads=0.5),
    )
    robot = OpenArmWheeltec(cfg)

    # Offline feature inspection works before connect(), with minimal base obs by default.
    obs_ft = robot.observation_features
    act_ft = robot.action_features
    assert {"x.vel", "y.vel", "theta.vel"}.issubset(obs_ft)
    assert "imu.az" not in obs_ft
    assert "battery.volt" not in obs_ft
    assert "x.pos" not in obs_ft
    assert {"left_joint_1.pos", "left_gripper.pos", "right_joint_7.pos", "right_gripper.pos"}.issubset(
        obs_ft
    )
    assert set(act_ft) == set(obs_ft)

    robot.connect()
    try:
        sent = robot.send_action(
            {
                "left_joint_1.pos": 12.5,
                "left_gripper.pos": -20.0,
                "right_gripper.pos": -20.0,
                "x.vel": 0.15,
                "y.vel": 0.0,
                "theta.vel": 0.20,
            }
        )
        assert sent["left_gripper.pos"] == -20.0
        assert sent["x.vel"] == 0.15

        # Fail-closed validation: out-of-bounds base velocity must not move arms either.
        with pytest.raises(ValueError, match="exceeds configured limit"):
            robot.send_action(
                {
                    "left_joint_1.pos": 50.0,
                    "x.vel": 1.50,
                    "y.vel": 0.0,
                    "theta.vel": 0.0,
                }
            )
        obs = robot.get_observation()
        assert obs["left_joint_1.pos"] == 12.5
        assert set(obs) == set(obs_ft)

        # hold() stops the base and preserves arm positions.
        robot.hold()
        assert robot.base is not None
        assert robot.base.applied_velocity == (0.0, 0.0, 0.0)
    finally:
        robot.disconnect()
    assert not robot.is_connected


def test_openarm_wheeltec_base_only_with_detailed_obs(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_lerobot_shim(monkeypatch)
    cfg_mod = importlib.import_module("lerobot_robot_openarm_wheeltec.config_openarm_wheeltec")
    rob_mod = importlib.import_module("lerobot_robot_openarm_wheeltec.openarm_wheeltec")

    cfg = cfg_mod.OpenArmWheeltecConfig(
        enable_arms=False,
        enable_base=True,
        simulate=True,
        base_config=WheeltecBaseConfig(include_detailed_obs=True),
    )
    robot = rob_mod.OpenArmWheeltec(cfg)
    assert "left_joint_1.pos" not in robot.observation_features
    assert "imu.az" in robot.observation_features
    assert "battery.volt" in robot.observation_features
    assert "x.pos" in robot.observation_features
    assert set(robot.action_features) == {"x.vel", "y.vel", "theta.vel"}

    robot.connect()
    try:
        obs = robot.get_observation()
        assert obs["base.enabled"] == 1.0
        assert obs["imu.az"] > 9.0
    finally:
        robot.disconnect()
