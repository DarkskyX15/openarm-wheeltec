"""Reusable bimanual OpenArm follower wrapper for LeRobot 0.7.

Wraps upstream ``lerobot.robots.openarm_follower.OpenArmFollower`` for real CAN
hardware while providing:
- Verified station defaults (Classic CAN 1 Mbps, ``can0`` = left, ``can1`` = right).
- Symmetric, opt-in ``invert_left_gripper`` handling (reverses observation,
  command, returned sent action, and underlying gripper soft limits together).
- Offline ``SimulatedOpenArmFollower`` so the full bimanual + chassis plugin
  can be validated without ``python-can``, ``lerobot``, or physical motors.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

OPENARM_MOTOR_NAMES: tuple[str, ...] = (
    "joint_1",
    "joint_2",
    "joint_3",
    "joint_4",
    "joint_5",
    "joint_6",
    "joint_7",
    "gripper",
)

# Upstream LeRobot 0.7.1 defaults (config_openarm_follower.py).
LEFT_DEFAULT_JOINT_LIMITS: dict[str, tuple[float, float]] = {
    "joint_1": (-75.0, 75.0),
    "joint_2": (-90.0, 9.0),
    "joint_3": (-85.0, 85.0),
    "joint_4": (0.0, 135.0),
    "joint_5": (-85.0, 85.0),
    "joint_6": (-40.0, 40.0),
    "joint_7": (-80.0, 80.0),
    "gripper": (-65.0, 0.0),
}

RIGHT_DEFAULT_JOINT_LIMITS: dict[str, tuple[float, float]] = {
    "joint_1": (-75.0, 75.0),
    "joint_2": (-9.0, 90.0),
    "joint_3": (-85.0, 85.0),
    "joint_4": (0.0, 135.0),
    "joint_5": (-85.0, 85.0),
    "joint_6": (-40.0, 40.0),
    "joint_7": (-80.0, 80.0),
    "gripper": (-65.0, 0.0),
}

DEFAULT_MOTOR_CONFIG: dict[str, tuple[int, int, str]] = {
    "joint_1": (0x01, 0x11, "dm8009"),
    "joint_2": (0x02, 0x12, "dm8009"),
    "joint_3": (0x03, 0x13, "dm4340"),
    "joint_4": (0x04, 0x14, "dm4340"),
    "joint_5": (0x05, 0x15, "dm4310"),
    "joint_6": (0x06, 0x16, "dm4310"),
    "joint_7": (0x07, 0x17, "dm4310"),
    "gripper": (0x08, 0x18, "dm4310"),
}

# Verified against ~/qijing-openarm/arm_config.json on dy3070 (softer shoulder kp/kd than upstream 240/5).
STATION_DY3070_POSITION_KP: list[float] = [30.0, 30.0, 240.0, 240.0, 24.0, 31.0, 25.0, 25.0]
STATION_DY3070_POSITION_KD: list[float] = [1.5, 1.5, 3.0, 3.0, 0.3, 0.3, 0.3, 0.3]

UPSTREAM_POSITION_KP: list[float] = [240.0, 240.0, 240.0, 240.0, 24.0, 31.0, 25.0, 25.0]
UPSTREAM_POSITION_KD: list[float] = [5.0, 5.0, 3.0, 5.0, 0.3, 0.3, 0.3, 0.3]


def default_joint_limits_for_side(side: str | None) -> dict[str, tuple[float, float]]:
    if side == "left":
        return dict(LEFT_DEFAULT_JOINT_LIMITS)
    if side == "right":
        return dict(RIGHT_DEFAULT_JOINT_LIMITS)
    return {
        "joint_1": (-5.0, 5.0),
        "joint_2": (-5.0, 5.0),
        "joint_3": (-5.0, 5.0),
        "joint_4": (0.0, 5.0),
        "joint_5": (-5.0, 5.0),
        "joint_6": (-5.0, 5.0),
        "joint_7": (-5.0, 5.0),
        "gripper": (-5.0, 0.0),
    }


def invert_limits_range(bounds: tuple[float, float]) -> tuple[float, float]:
    """Negate a ``(low, high)`` limit interval to ``(-high, -low)``."""
    low, high = bounds
    return (-float(high), -float(low))


@dataclass
class OpenArmArmConfig:
    """Standalone per-arm configuration mirrored to LeRobot 0.7 ``OpenArmFollowerConfigBase``."""

    port: str
    side: str | None = None
    can_interface: str = "socketcan"
    # Station dy3070 runs Classic CAN 1 Mbps (can0=left, can1=right); override True for CAN FD.
    use_can_fd: bool = False
    can_bitrate: int = 1_000_000
    can_data_bitrate: int = 5_000_000
    disable_torque_on_disconnect: bool = True
    use_velocity_and_torque: bool = False
    max_relative_target: float | dict[str, float] | None = None
    cameras: dict[str, Any] = field(default_factory=dict)
    motor_config: dict[str, tuple[int, int, str]] = field(
        default_factory=lambda: dict(DEFAULT_MOTOR_CONFIG)
    )
    position_kp: list[float] = field(default_factory=lambda: list(UPSTREAM_POSITION_KP))
    position_kd: list[float] = field(default_factory=lambda: list(UPSTREAM_POSITION_KD))
    joint_limits: dict[str, tuple[float, float]] | None = None

    def resolved_joint_limits(self) -> dict[str, tuple[float, float]]:
        if self.joint_limits is not None:
            return dict(self.joint_limits)
        return default_joint_limits_for_side(self.side)


class ArmFollowerLike(Protocol):
    """Minimal duck-typed protocol satisfied by ``OpenArmFollower`` and ``SimulatedOpenArmFollower``."""

    cameras: dict[str, Any]
    supports_position_hold: bool

    @property
    def is_connected(self) -> bool: ...

    @property
    def is_calibrated(self) -> bool: ...

    @property
    def _motors_ft(self) -> dict[str, type]: ...

    @property
    def _cameras_ft(self) -> dict[str, tuple[int, int, int]]: ...

    def connect(self, calibrate: bool = True) -> None: ...

    def calibrate(self) -> None: ...

    def configure(self) -> None: ...

    def get_observation(self) -> dict[str, Any]: ...

    def send_action(
        self,
        action: dict[str, Any],
        custom_kp: dict[str, float] | None = None,
        custom_kd: dict[str, float] | None = None,
    ) -> dict[str, Any]: ...

    def disconnect(self) -> None: ...


class SimulatedOpenArmFollower:
    """Offline kinematic stand-in for a single OpenArm follower arm (degrees, no CAN)."""

    supports_position_hold = True

    def __init__(self, config: OpenArmArmConfig) -> None:
        self.config = config
        self.joint_limits = config.resolved_joint_limits()
        self.cameras: dict[str, Any] = {}
        self._connected = False
        self._positions: dict[str, float] = {name: 0.0 for name in OPENARM_MOTOR_NAMES}

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def is_calibrated(self) -> bool:
        return True

    @property
    def _motors_ft(self) -> dict[str, type]:
        ft = {f"{motor}.pos": float for motor in OPENARM_MOTOR_NAMES}
        if self.config.use_velocity_and_torque:
            for motor in OPENARM_MOTOR_NAMES:
                ft[f"{motor}.vel"] = float
                ft[f"{motor}.torque"] = float
        return ft

    @property
    def _cameras_ft(self) -> dict[str, tuple[int, int, int]]:
        return {}

    def connect(self, calibrate: bool = True) -> None:
        if self._connected:
            raise RuntimeError(f"SimulatedOpenArmFollower ({self.config.side}) already connected")
        self._connected = True

    def calibrate(self) -> None:
        return None

    def configure(self) -> None:
        return None

    def get_observation(self) -> dict[str, Any]:
        if not self._connected:
            raise RuntimeError("SimulatedOpenArmFollower is not connected")
        obs: dict[str, Any] = {f"{motor}.pos": self._positions[motor] for motor in OPENARM_MOTOR_NAMES}
        if self.config.use_velocity_and_torque:
            for motor in OPENARM_MOTOR_NAMES:
                obs[f"{motor}.vel"] = 0.0
                obs[f"{motor}.torque"] = 0.0
        return obs

    def send_action(
        self,
        action: dict[str, Any],
        custom_kp: dict[str, float] | None = None,
        custom_kd: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        if not self._connected:
            raise RuntimeError("SimulatedOpenArmFollower is not connected")
        sent: dict[str, Any] = {}
        for key, value in action.items():
            if not key.endswith(".pos"):
                continue
            motor = key.removesuffix(".pos")
            if motor not in self._positions:
                continue
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
                raise ValueError(f"Invalid non-finite target for {key}: {value!r}")
            target = float(value)
            if motor in self.joint_limits:
                low, high = self.joint_limits[motor]
                target = max(low, min(high, target))
            self._positions[motor] = target
            sent[key] = target
        return sent

    def disconnect(self) -> None:
        self._connected = False


def _build_lerobot_openarm_follower(
    arm_cfg: OpenArmArmConfig,
    *,
    arm_id: str | None,
    calibration_dir: Path | None,
    cameras: dict[str, Any],
    joint_limits: dict[str, tuple[float, float]],
) -> Any:
    """Lazily instantiate upstream LeRobot 0.7 ``OpenArmFollower``."""
    from lerobot.robots.openarm_follower import OpenArmFollower, OpenArmFollowerConfig

    cfg = OpenArmFollowerConfig(
        id=arm_id,
        calibration_dir=calibration_dir,
        port=arm_cfg.port,
        disable_torque_on_disconnect=arm_cfg.disable_torque_on_disconnect,
        use_velocity_and_torque=arm_cfg.use_velocity_and_torque,
        max_relative_target=arm_cfg.max_relative_target,
        cameras=cameras,
        side=arm_cfg.side,
        can_interface=arm_cfg.can_interface,
        use_can_fd=arm_cfg.use_can_fd,
        can_bitrate=arm_cfg.can_bitrate,
        can_data_bitrate=arm_cfg.can_data_bitrate,
        motor_config=dict(arm_cfg.motor_config),
        position_kd=list(arm_cfg.position_kd),
        position_kp=list(arm_cfg.position_kp),
        joint_limits=joint_limits,
    )
    return OpenArmFollower(cfg)


class BiOpenArmAdapter:
    """Reusable bimanual OpenArm follower coordinator with symmetric left-gripper inversion.

    When ``invert_left_gripper=True`` (for OpenArm 2.0 stations where the left
    gripper motor opens positively ``0° -> +46°`` while the right opens
    negatively ``0° -> -46°``):
    - Underlying ``left_arm`` receives mirrored gripper soft limits ``(-high, -low)``.
    - ``get_observation()`` negates ``left_gripper.pos`` (and ``.vel``/``.torque``)
      into canonical negative-open coordinates.
    - ``send_action()`` negates incoming ``left_gripper.pos`` before forwarding to
      ``left_arm`` and negates the returned value back to canonical coordinates.
    """

    def __init__(
        self,
        left_arm_config: OpenArmArmConfig,
        right_arm_config: OpenArmArmConfig,
        *,
        robot_id: str | None = None,
        calibration_dir: Path | None = None,
        top_level_cameras: dict[str, Any] | None = None,
        invert_left_gripper: bool = False,
        read_only: bool = False,
        simulate: bool = False,
        left_arm: ArmFollowerLike | None = None,
        right_arm: ArmFollowerLike | None = None,
    ) -> None:
        self.left_arm_config = left_arm_config
        self.right_arm_config = right_arm_config
        self.invert_left_gripper = invert_left_gripper
        self.read_only = read_only

        top_cams = dict(top_level_cameras or {})
        self._top_level_cam_keys = set(top_cams)
        collisions = (
            self._top_level_cam_keys & set(left_arm_config.cameras)
        ) | (
            self._top_level_cam_keys & set(right_arm_config.cameras)
        )
        if collisions:
            raise ValueError(
                f"Top-level camera names collide with per-arm camera names: {sorted(collisions)}"
            )

        left_limits = left_arm_config.resolved_joint_limits()
        if invert_left_gripper and "gripper" in left_limits:
            left_limits["gripper"] = invert_limits_range(left_limits["gripper"])
        right_limits = right_arm_config.resolved_joint_limits()

        if left_arm is not None:
            self.left_arm: ArmFollowerLike = left_arm
        elif simulate:
            sim_left_cfg = OpenArmArmConfig(
                **{**left_arm_config.__dict__, "joint_limits": left_limits}
            )
            self.left_arm = SimulatedOpenArmFollower(sim_left_cfg)
        else:
            left_arm_cameras = {**left_arm_config.cameras, **top_cams}
            self.left_arm = _build_lerobot_openarm_follower(
                left_arm_config,
                arm_id=f"{robot_id}_left" if robot_id else None,
                calibration_dir=calibration_dir,
                cameras=left_arm_cameras,
                joint_limits=left_limits,
            )

        if right_arm is not None:
            self.right_arm: ArmFollowerLike = right_arm
        elif simulate:
            sim_right_cfg = OpenArmArmConfig(
                **{**right_arm_config.__dict__, "joint_limits": right_limits}
            )
            self.right_arm = SimulatedOpenArmFollower(sim_right_cfg)
        else:
            self.right_arm = _build_lerobot_openarm_follower(
                right_arm_config,
                arm_id=f"{robot_id}_right" if robot_id else None,
                calibration_dir=calibration_dir,
                cameras=dict(right_arm_config.cameras),
                joint_limits=right_limits,
            )

        self.cameras: dict[str, Any] = {**self.left_arm.cameras, **self.right_arm.cameras}
        self.supports_position_hold = (
            self.left_arm.supports_position_hold and self.right_arm.supports_position_hold
        )

    @property
    def is_connected(self) -> bool:
        return self.left_arm.is_connected and self.right_arm.is_connected

    @property
    def is_calibrated(self) -> bool:
        return self.left_arm.is_calibrated and self.right_arm.is_calibrated

    def motor_features(self) -> dict[str, type]:
        return {
            **{f"left_{k}": v for k, v in self.left_arm._motors_ft.items()},
            **{f"right_{k}": v for k, v in self.right_arm._motors_ft.items()},
        }

    def action_features(self) -> dict[str, type]:
        if self.read_only:
            return {}
        return {
            k: v for k, v in self.motor_features().items() if k.endswith(".pos")
        }

    def camera_features(self) -> dict[str, tuple[int, int, int]]:
        out: dict[str, tuple[int, int, int]] = {}
        for key, shape in self.left_arm._cameras_ft.items():
            out[key if key in self._top_level_cam_keys else f"left_{key}"] = shape
        for key, shape in self.right_arm._cameras_ft.items():
            out[f"right_{key}"] = shape
        return out

    def connect(self, calibrate: bool = True) -> None:
        self.left_arm.connect(calibrate)
        try:
            self.right_arm.connect(calibrate)
        except Exception:
            if self.left_arm.is_connected:
                self.left_arm.disconnect()
            raise

    def calibrate(self) -> None:
        self.left_arm.calibrate()
        self.right_arm.calibrate()

    def configure(self) -> None:
        self.left_arm.configure()
        self.right_arm.configure()

    def disconnect(self) -> None:
        errors: list[Exception] = []
        for arm in (self.left_arm, self.right_arm):
            if arm.is_connected:
                try:
                    arm.disconnect()
                except Exception as exc:
                    errors.append(exc)
        if errors:
            raise errors[0]

    def get_observation(self) -> dict[str, Any]:
        obs: dict[str, Any] = {}
        for key, value in self.left_arm.get_observation().items():
            out_key = key if key in self._top_level_cam_keys else f"left_{key}"
            if self.invert_left_gripper and out_key in (
                "left_gripper.pos",
                "left_gripper.vel",
                "left_gripper.torque",
            ):
                value = -float(value)
            obs[out_key] = value
        for key, value in self.right_arm.get_observation().items():
            obs[f"right_{key}"] = value
        return obs

    def send_action(
        self,
        action: dict[str, Any],
        custom_kp: dict[str, float] | None = None,
        custom_kd: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        if self.read_only:
            raise PermissionError("OpenArm arms are configured read-only")

        left_action: dict[str, Any] = {}
        right_action: dict[str, Any] = {}
        for key, value in action.items():
            if key.startswith("left_"):
                raw_key = key.removeprefix("left_")
                if self.invert_left_gripper and raw_key == "gripper.pos":
                    value = -float(value)
                left_action[raw_key] = value
            elif key.startswith("right_"):
                right_action[key.removeprefix("right_")] = value

        sent_left = self.left_arm.send_action(left_action, custom_kp, custom_kd) if left_action else {}
        sent_right = self.right_arm.send_action(right_action, custom_kp, custom_kd) if right_action else {}

        result: dict[str, Any] = {}
        for key, value in sent_left.items():
            if self.invert_left_gripper and key == "gripper.pos":
                value = -float(value)
            result[f"left_{key}"] = value
        for key, value in sent_right.items():
            result[f"right_{key}"] = value
        return result
