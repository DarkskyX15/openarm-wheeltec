"""LeRobot 0.7 configuration for the combined bimanual OpenArm + WHEELTEC omni robot."""

from __future__ import annotations

from dataclasses import dataclass, field

from lerobot.cameras import CameraConfig
from lerobot.robots.config import RobotConfig

from .arms import OpenArmArmConfig
from .base import WheeltecBaseConfig


@RobotConfig.register_subclass("openarm_wheeltec")
@dataclass(kw_only=True)
class OpenArmWheeltecConfig(RobotConfig):
    """Configuration for ``--robot.type=openarm_wheeltec``.

    Combines bimanual OpenArm follower arms (Classic CAN 1 Mbps by default:
    ``can0`` = left, ``can1`` = right) with a WHEELTEC C50C 3-wheel omni base
    (UART3 115200 8N1).
    """

    id: str | None = "my_bimanual_follower"

    # Subsystem toggles: allows full mobile manipulator, arms-only, or base-only runs.
    enable_arms: bool = True
    enable_base: bool = True

    # Offline simulation flag (propagates to both arms and base; zero hardware I/O).
    simulate: bool = False

    # Per-subsystem read-only safety gates.
    arms_read_only: bool = False

    # Set True for OpenArm 2.0 stations where the left gripper opens positively (+deg)
    # while the right gripper opens negatively (-deg). Reverses obs, action, and soft limits.
    invert_left_gripper: bool = False

    left_arm_config: OpenArmArmConfig = field(
        default_factory=lambda: OpenArmArmConfig(port="can0", side="left", use_can_fd=False)
    )
    right_arm_config: OpenArmArmConfig = field(
        default_factory=lambda: OpenArmArmConfig(port="can1", side="right", use_can_fd=False)
    )
    base_config: WheeltecBaseConfig = field(default_factory=WheeltecBaseConfig)

    # Top-level cameras (unprefixed keys in observations, matching BiOpenArmFollower).
    cameras: dict[str, CameraConfig] = field(default_factory=dict)

    def __post_init__(self) -> None:
        super().__post_init__()
        if not self.enable_arms and not self.enable_base:
            raise ValueError("At least one of enable_arms or enable_base must be True")
