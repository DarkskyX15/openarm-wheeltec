"""LeRobot 0.7 plugin combining bimanual OpenArm follower arms and WHEELTEC C50C omni base."""

from __future__ import annotations

from .arms import (
    LEFT_DEFAULT_JOINT_LIMITS,
    OPENARM_MOTOR_NAMES,
    RIGHT_DEFAULT_JOINT_LIMITS,
    STATION_DY3070_POSITION_KD,
    STATION_DY3070_POSITION_KP,
    BiOpenArmAdapter,
    OpenArmArmConfig,
    SimulatedOpenArmFollower,
)
from .base import ByteTransport, SerialByteTransport, StopReceipt, WheeltecBaseConfig, WheeltecOmniBase
from .protocol import (
    ChassisTelemetry,
    UplinkFrameParser,
    VelocityCommand,
    compute_bcc,
    decode_status_frame,
    decode_velocity_command,
    encode_status_frame,
    encode_velocity_command,
    omni_forward_kinematics,
    omni_inverse_kinematics,
)
from .simulator import FakeC50CConfig, FakeWheeltecC50C

__all__ = [
    "BiOpenArmAdapter",
    "ByteTransport",
    "ChassisTelemetry",
    "FakeC50CConfig",
    "FakeWheeltecC50C",
    "LEFT_DEFAULT_JOINT_LIMITS",
    "OPENARM_MOTOR_NAMES",
    "OpenArmArmConfig",
    "RIGHT_DEFAULT_JOINT_LIMITS",
    "STATION_DY3070_POSITION_KD",
    "STATION_DY3070_POSITION_KP",
    "SerialByteTransport",
    "SimulatedOpenArmFollower",
    "StopReceipt",
    "UplinkFrameParser",
    "VelocityCommand",
    "WheeltecBaseConfig",
    "WheeltecOmniBase",
    "compute_bcc",
    "decode_status_frame",
    "decode_velocity_command",
    "encode_status_frame",
    "encode_velocity_command",
    "omni_forward_kinematics",
    "omni_inverse_kinematics",
]

try:
    from .config_openarm_wheeltec import OpenArmWheeltecConfig
    from .openarm_wheeltec import OpenArmWheeltec
except ImportError:
    pass
else:
    __all__.extend(["OpenArmWheeltec", "OpenArmWheeltecConfig"])
