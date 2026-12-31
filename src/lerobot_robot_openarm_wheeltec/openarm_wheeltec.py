"""LeRobot 0.7 ``Robot`` plugin for bimanual OpenArm + WHEELTEC C50C omni chassis."""

from __future__ import annotations

import logging
from dataclasses import replace
from functools import cached_property
from typing import Any

from lerobot.lerobot_types import RobotAction, RobotObservation
from lerobot.robots.robot import Robot
from lerobot.utils.decorators import check_if_already_connected, check_if_not_connected

from .arms import ArmFollowerLike, BiOpenArmAdapter
from .base import ByteTransport, StopReceipt, WheeltecOmniBase
from .config_openarm_wheeltec import OpenArmWheeltecConfig

logger = logging.getLogger(__name__)

_BASE_ACTION_KEYS = ("x.vel", "y.vel", "theta.vel")


class OpenArmWheeltec(Robot):
    """Combined LeRobot 0.7 plugin for bimanual OpenArm arms + WHEELTEC 3-wheel omni base.

    Mixed position (arms) + velocity (base) embodiment:
    - ``supports_position_hold = False``
    - ``supports_command_hold = True`` with ``hold()`` immediately stopping the base
      and retaining current arm positions.
    - Base observations default to minimal ``(x.vel, y.vel, theta.vel)``; detailed
      fields (IMU, battery/enabled status, host-integrated odometry) are opt-in via
      ``base_config``.
    """

    config_class = OpenArmWheeltecConfig
    name = "openarm_wheeltec"
    supports_position_hold = False
    supports_command_hold = True

    def __init__(
        self,
        config: OpenArmWheeltecConfig,
        *,
        left_arm: ArmFollowerLike | None = None,
        right_arm: ArmFollowerLike | None = None,
        base_transport: ByteTransport | None = None,
    ) -> None:
        super().__init__(config)
        self.config = config

        self.arms: BiOpenArmAdapter | None = None
        if config.enable_arms:
            self.arms = BiOpenArmAdapter(
                config.left_arm_config,
                config.right_arm_config,
                robot_id=config.id,
                calibration_dir=config.calibration_dir,
                top_level_cameras=config.cameras,
                invert_left_gripper=config.invert_left_gripper,
                read_only=config.arms_read_only,
                simulate=config.simulate,
                left_arm=left_arm,
                right_arm=right_arm,
            )

        self.base: WheeltecOmniBase | None = None
        if config.enable_base:
            base_cfg = (
                replace(config.base_config, simulate=True)
                if config.simulate and not config.base_config.simulate
                else config.base_config
            )
            self.base = WheeltecOmniBase(base_cfg, transport=base_transport)

        self.cameras: dict[str, Any] = dict(self.arms.cameras) if self.arms is not None else {}

    @cached_property
    def observation_features(self) -> dict[str, type | tuple[int, int, int]]:
        features: dict[str, type | tuple[int, int, int]] = {}
        if self.arms is not None:
            features.update(self.arms.motor_features())
        if self.base is not None:
            features.update(self.base.observation_features())
        if self.arms is not None:
            features.update(self.arms.camera_features())
        return features

    @cached_property
    def action_features(self) -> dict[str, type]:
        features: dict[str, type] = {}
        if self.arms is not None:
            features.update(self.arms.action_features())
        if self.base is not None:
            features.update(self.base.action_features())
        return features

    @property
    def is_connected(self) -> bool:
        arms_ok = True if self.arms is None else self.arms.is_connected
        base_ok = True if self.base is None else self.base.is_connected
        return arms_ok and base_ok

    @property
    def is_calibrated(self) -> bool:
        # The WHEELTEC chassis requires no LeRobot calibration file.
        return True if self.arms is None else self.arms.is_calibrated

    @check_if_already_connected
    def connect(self, calibrate: bool = True) -> None:
        if self.base is not None:
            self.base.connect()
        try:
            if self.arms is not None:
                self.arms.connect(calibrate=calibrate)
        except Exception:
            if self.base is not None and self.base.is_connected:
                self.base.disconnect()
            raise

    def calibrate(self) -> None:
        if self.arms is not None:
            self.arms.calibrate()

    def configure(self) -> None:
        if self.arms is not None:
            self.arms.configure()

    def setup_motors(self) -> None:
        raise NotImplementedError(
            "Motor ID configuration is done via manufacturer tools for OpenArm CAN and WHEELTEC C50C."
        )

    @check_if_not_connected
    def get_observation(self) -> RobotObservation:
        obs: RobotObservation = {}
        if self.arms is not None:
            obs.update(self.arms.get_observation())
        if self.base is not None:
            obs.update(self.base.get_observation())
        return obs

    @check_if_not_connected
    def send_action(
        self,
        action: RobotAction,
        custom_kp: dict[str, float] | None = None,
        custom_kd: dict[str, float] | None = None,
    ) -> RobotAction:
        has_base_keys = any(k in action for k in _BASE_ACTION_KEYS)
        base_vel: tuple[float, float, float] | None = None
        if has_base_keys:
            if self.base is None:
                raise ValueError("Base velocity keys supplied, but enable_base is False")
            if self.base.config.read_only:
                raise PermissionError("WHEELTEC base is configured read-only")
            missing = [k for k in _BASE_ACTION_KEYS if k not in action]
            if missing:
                raise ValueError(f"Incomplete base velocity action; missing keys: {missing}")
            # Fail-closed validation before writing to either base or arms.
            base_vel = self.base.validate_velocity(
                action["x.vel"], action["y.vel"], action["theta.vel"]
            )

        sent: RobotAction = {}
        if self.arms is not None:
            arm_action = {k: v for k, v in action.items() if k.startswith(("left_", "right_"))}
            if arm_action:
                sent.update(self.arms.send_action(arm_action, custom_kp=custom_kp, custom_kd=custom_kd))

        if base_vel is not None and self.base is not None:
            sent.update(self.base.send_velocity(*base_vel))

        return sent

    @check_if_not_connected
    def hold(self) -> None:
        """Stop the mobile base immediately and hold arms in place."""
        if self.base is not None:
            receipt = self.base.stop(timeout_s=0.5)
            if not receipt.stop_confirmed:
                logger.warning("Base stop during hold() not confirmed: %s", receipt)
        if self.arms is not None and not self.arms.read_only:
            obs = self.arms.get_observation()
            hold_targets = {
                k: v for k, v in obs.items() if k.startswith(("left_", "right_")) and k.endswith(".pos")
            }
            if hold_targets:
                self.arms.send_action(hold_targets)

    def stop_base(self, timeout_s: float = 1.0) -> StopReceipt | None:
        """Explicitly stop the WHEELTEC base and return stop-confirmation evidence."""
        if self.base is None:
            return None
        return self.base.stop(timeout_s=timeout_s)

    @check_if_not_connected
    def disconnect(self) -> None:
        errors: list[Exception] = []
        # Always stop and disconnect the mobile base first before touching arm torque.
        if self.base is not None and self.base.is_connected:
            try:
                self.base.disconnect()
            except Exception as exc:
                errors.append(exc)
        if self.arms is not None and self.arms.is_connected:
            try:
                self.arms.disconnect()
            except Exception as exc:
                errors.append(exc)
        if errors:
            raise errors[0]
