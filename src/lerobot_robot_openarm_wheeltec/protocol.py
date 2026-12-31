"""Pure-Python wire protocol and kinematics for WHEELTEC C50C 3-wheel omni chassis.

Protocol ground truth verified against C50C firmware ``WHEELTEC_C50X_2026.12.21``
(``BALANCE/data_task.c``, ``BALANCE/uartx_callback.c``, ``BALANCE/balance_task.c``,
``CarType/omni_robot_init.c``) and live passive UART3 capture on hardware.

Coordinate frame (ROS REP-103 right-handed body frame):
- ``+X``: forward (m/s, wire int16 in mm/s)
- ``+Y``: left (m/s, wire int16 in mm/s)
- ``+Z``: up, counter-clockwise positive yaw rate (rad/s, wire int16 in mrad/s)
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass

# Serial parameters (USART3 on C50C; never use USART1 for control).
DEFAULT_BAUDRATE = 115200
UPLINK_RATE_HZ = 20.0
CONTROL_LOOP_HZ = 100.0

# Status frame (chassis -> host, 24 bytes @ 20 Hz).
STATUS_HEADER = 0x7B
STATUS_TAIL = 0x7D
STATUS_FRAME_LEN = 24

# Control frame (host -> chassis, 11 bytes).
CMD_HEADER = 0x7B
CMD_TAIL = 0x7D
CMD_FRAME_LEN = 11
CMD_MODE_VELOCITY = 0x00  # Must be 0x00; 1/2/3 trigger auto-recharge, 0xFF sets IP.

# Optional auxiliary uplink frames that firmware may emit right after the 24B status frame.
AUTOCHARGE_HEADER = 0x7C
AUTOCHARGE_TAIL = 0x7F
AUTOCHARGE_FRAME_LEN = 8

RANGER_HEADER = 0xFA
RANGER_TAIL = 0xFC
RANGER_FRAME_LEN = 19

# IMU raw-to-SI scale factors verified against ICM20948 (±2g, ±500 dps) and MPU6050 firmware.
ACCEL_LSB_PER_MS2 = 1671.84  # 16384 LSB/g / 9.8 m/s^2 (balance_task.c:1846)
GYRO_LSB_PER_RADS = 3754.9   # 32768 / (500 * pi / 180) (MPU6050.c:324)

# Firmware omni kinematics constants (CarType/omni_robot_init.c).
OMNI_X_PARAMETER = math.sqrt(3.0) / 2.0
OMNI_Y_PARAMETER = 0.5
FIRMWARE_SMOOTH_STEP = 0.02   # per 10ms tick -> 2.0 m/s^2 and 2.0 rad/s^2
FIRMWARE_MAX_SPEED = 3.5      # firmware clamp in m/s and rad/s
LOW_VOLTAGE_CUTOFF_V = 20.0   # balance_task.c:1145

# Active C50C OMNI_CAR potentiometer presets (CarType/omni_robot_init.c:31-36).
OMNI_PRESETS: dict[int, dict[str, float | str]] = {
    0: {
        "name": "senior_standard",
        "turn_radius_m": 0.180,
        "gear_ratio": 27.0,
        "wheel_diameter_m": 0.127,
    },
    1: {
        "name": "senior_heavy",
        "turn_radius_m": 0.180,
        "gear_ratio": 51.0,
        "wheel_diameter_m": 0.127,
    },
    2: {
        "name": "top_standard",
        "turn_radius_m": 0.290,
        "gear_ratio": 18.0,
        "wheel_diameter_m": 0.127,
    },
}

_INT16_MIN = -32768
_INT16_MAX = 32767
_STATUS_PAYLOAD_STRUCT = struct.Struct(">hhhhhhhhhh")
_CMD_STRUCT = struct.Struct(">BBBhhhBB")


def compute_bcc(data: bytes | bytearray | memoryview) -> int:
    """Compute XOR block check character (BCC) over ``data``."""
    acc = 0
    for byte in data:
        acc ^= byte
    return acc


def _to_scaled_int16(value: float, label: str) -> int:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number, got {value!r}")
    scaled = int(round(float(value) * 1000.0))
    if scaled < _INT16_MIN or scaled > _INT16_MAX:
        raise ValueError(f"{label} scaled int16 out of range: {scaled}")
    return scaled


def encode_velocity_command(vx_ms: float, vy_ms: float, vz_rads: float) -> bytes:
    """Encode an 11-byte WHEELTEC UART velocity control frame.

    Byte 1 is pinned to ``0x00`` (normal velocity control) so non-zero values
    never accidentally trigger auto-recharge or IP-frame handling in firmware.
    """
    vx_raw = _to_scaled_int16(vx_ms, "vx_ms")
    vy_raw = _to_scaled_int16(vy_ms, "vy_ms")
    vz_raw = _to_scaled_int16(vz_rads, "vz_rads")

    body = struct.pack(">BBBhhh", CMD_HEADER, CMD_MODE_VELOCITY, 0x00, vx_raw, vy_raw, vz_raw)
    checksum = compute_bcc(body)
    return body + bytes((checksum, CMD_TAIL))


@dataclass(frozen=True)
class VelocityCommand:
    """Decoded 11-byte downlink velocity control frame."""

    mode: int
    reserved: int
    vx_ms: float
    vy_ms: float
    vz_rads: float


def decode_velocity_command(frame: bytes | bytearray | memoryview) -> VelocityCommand:
    """Decode and validate an 11-byte WHEELTEC downlink control frame."""
    if len(frame) != CMD_FRAME_LEN:
        raise ValueError(f"Expected {CMD_FRAME_LEN} bytes, got {len(frame)}")
    header, mode, reserved, vx_raw, vy_raw, vz_raw, bcc, tail = _CMD_STRUCT.unpack(frame)
    if header != CMD_HEADER or tail != CMD_TAIL:
        raise ValueError(f"Invalid command frame delimiters: header=0x{header:02x} tail=0x{tail:02x}")
    expected_bcc = compute_bcc(frame[:9])
    if bcc != expected_bcc:
        raise ValueError(f"Invalid command BCC: expected 0x{expected_bcc:02x}, got 0x{bcc:02x}")
    return VelocityCommand(
        mode=mode,
        reserved=reserved,
        vx_ms=vx_raw / 1000.0,
        vy_ms=vy_raw / 1000.0,
        vz_rads=vz_raw / 1000.0,
    )


@dataclass(frozen=True)
class ChassisTelemetry:
    """Decoded 24-byte WHEELTEC uplink status frame."""

    flag_stop: int
    vx_ms: float
    vy_ms: float
    vz_rads: float
    ax_ms2: float
    ay_ms2: float
    az_ms2: float
    gx_rads: float
    gy_rads: float
    gz_rads: float
    battery_v: float
    timestamp_s: float = 0.0

    @property
    def enabled(self) -> bool:
        """True when firmware reports motors enabled (``flag_stop == 0``)."""
        return self.flag_stop == 0


def encode_status_frame(
    *,
    flag_stop: int,
    vx_ms: float,
    vy_ms: float,
    vz_rads: float,
    ax_ms2: float = 0.0,
    ay_ms2: float = 0.0,
    az_ms2: float = 9.8,
    gx_rads: float = 0.0,
    gy_rads: float = 0.0,
    gz_rads: float = 0.0,
    battery_v: float = 24.0,
) -> bytes:
    """Encode a 24-byte WHEELTEC uplink status frame (used by simulator and tests)."""
    if not (0 <= flag_stop <= 0xFF):
        raise ValueError(f"flag_stop out of uint8 range: {flag_stop}")
    vx_raw = _to_scaled_int16(vx_ms, "vx_ms")
    vy_raw = _to_scaled_int16(vy_ms, "vy_ms")
    vz_raw = _to_scaled_int16(vz_rads, "vz_rads")
    ax_raw = max(_INT16_MIN, min(_INT16_MAX, int(round(ax_ms2 * ACCEL_LSB_PER_MS2))))
    ay_raw = max(_INT16_MIN, min(_INT16_MAX, int(round(ay_ms2 * ACCEL_LSB_PER_MS2))))
    az_raw = max(_INT16_MIN, min(_INT16_MAX, int(round(az_ms2 * ACCEL_LSB_PER_MS2))))
    gx_raw = max(_INT16_MIN, min(_INT16_MAX, int(round(gx_rads * GYRO_LSB_PER_RADS))))
    gy_raw = max(_INT16_MIN, min(_INT16_MAX, int(round(gy_rads * GYRO_LSB_PER_RADS))))
    # Match firmware data_task.c:106-113: gz is forced to 0 whenever FlagStop != 0.
    gz_raw = 0 if flag_stop != 0 else max(
        _INT16_MIN, min(_INT16_MAX, int(round(gz_rads * GYRO_LSB_PER_RADS)))
    )
    mv_raw = _to_scaled_int16(battery_v, "battery_v")

    prefix = bytes((STATUS_HEADER, flag_stop)) + _STATUS_PAYLOAD_STRUCT.pack(
        vx_raw, vy_raw, vz_raw, ax_raw, ay_raw, az_raw, gx_raw, gy_raw, gz_raw, mv_raw
    )
    checksum = compute_bcc(prefix)
    return prefix + bytes((checksum, STATUS_TAIL))


def decode_status_frame(
    frame: bytes | bytearray | memoryview,
    *,
    timestamp_s: float = 0.0,
) -> ChassisTelemetry:
    """Decode and validate a single 24-byte WHEELTEC uplink status frame."""
    if len(frame) != STATUS_FRAME_LEN:
        raise ValueError(f"Expected {STATUS_FRAME_LEN} bytes, got {len(frame)}")
    if frame[0] != STATUS_HEADER or frame[23] != STATUS_TAIL:
        raise ValueError(
            f"Invalid status delimiters: header=0x{frame[0]:02x} tail=0x{frame[23]:02x}"
        )
    expected_bcc = compute_bcc(frame[:22])
    if frame[22] != expected_bcc:
        raise ValueError(f"Invalid status BCC: expected 0x{expected_bcc:02x}, got 0x{frame[22]:02x}")

    flag_stop = frame[1]
    vx, vy, vz, ax, ay, az, gx, gy, gz, mv = _STATUS_PAYLOAD_STRUCT.unpack(frame[2:22])
    return ChassisTelemetry(
        flag_stop=flag_stop,
        vx_ms=vx / 1000.0,
        vy_ms=vy / 1000.0,
        vz_rads=vz / 1000.0,
        ax_ms2=ax / ACCEL_LSB_PER_MS2,
        ay_ms2=ay / ACCEL_LSB_PER_MS2,
        az_ms2=az / ACCEL_LSB_PER_MS2,
        gx_rads=gx / GYRO_LSB_PER_RADS,
        gy_rads=gy / GYRO_LSB_PER_RADS,
        gz_rads=gz / GYRO_LSB_PER_RADS,
        battery_v=mv / 1000.0,
        timestamp_s=timestamp_s,
    )


class UplinkFrameParser:
    """Resynchronizing stream parser for WHEELTEC UART3 uplink traffic.

    Handles partial/coalesced reads, stray bytes, payload bytes equal to
    ``0x7B``/``0x7D``, and optional auxiliary frames (8-byte auto-recharge
    ``0x7C..0x7F`` and 19-byte S21C ranger ``0xFA..0xFC``).
    """

    def __init__(self, max_buffer_bytes: int = 4096) -> None:
        if max_buffer_bytes < STATUS_FRAME_LEN:
            raise ValueError("max_buffer_bytes must be at least 24")
        self._buf = bytearray()
        self._max_buffer_bytes = max_buffer_bytes
        self.frames_decoded = 0
        self.aux_frames_skipped = 0
        self.bytes_discarded = 0

    def feed(self, data: bytes | bytearray, *, timestamp_s: float = 0.0) -> list[ChassisTelemetry]:
        """Append incoming bytes and return all valid 24-byte status frames."""
        if data:
            self._buf.extend(data)
            if len(self._buf) > self._max_buffer_bytes:
                overflow = len(self._buf) - self._max_buffer_bytes
                del self._buf[:overflow]
                self.bytes_discarded += overflow

        out: list[ChassisTelemetry] = []
        idx = 0
        buf = self._buf
        n = len(buf)

        while idx < n:
            head = buf[idx]
            if head == STATUS_HEADER:
                if idx + STATUS_FRAME_LEN > n:
                    break
                if (
                    buf[idx + STATUS_FRAME_LEN - 1] == STATUS_TAIL
                    and compute_bcc(memoryview(buf)[idx : idx + STATUS_FRAME_LEN - 2])
                    == buf[idx + STATUS_FRAME_LEN - 2]
                ):
                    frame = bytes(buf[idx : idx + STATUS_FRAME_LEN])
                    out.append(decode_status_frame(frame, timestamp_s=timestamp_s))
                    self.frames_decoded += 1
                    idx += STATUS_FRAME_LEN
                    continue
                idx += 1
                self.bytes_discarded += 1
            elif head == AUTOCHARGE_HEADER:
                if idx + AUTOCHARGE_FRAME_LEN > n:
                    break
                if (
                    buf[idx + AUTOCHARGE_FRAME_LEN - 1] == AUTOCHARGE_TAIL
                    and compute_bcc(memoryview(buf)[idx : idx + AUTOCHARGE_FRAME_LEN - 2])
                    == buf[idx + AUTOCHARGE_FRAME_LEN - 2]
                ):
                    self.aux_frames_skipped += 1
                    idx += AUTOCHARGE_FRAME_LEN
                    continue
                idx += 1
                self.bytes_discarded += 1
            elif head == RANGER_HEADER:
                if idx + RANGER_FRAME_LEN > n:
                    break
                if (
                    buf[idx + RANGER_FRAME_LEN - 1] == RANGER_TAIL
                    and compute_bcc(memoryview(buf)[idx : idx + RANGER_FRAME_LEN - 2])
                    == buf[idx + RANGER_FRAME_LEN - 2]
                ):
                    self.aux_frames_skipped += 1
                    idx += RANGER_FRAME_LEN
                    continue
                idx += 1
                self.bytes_discarded += 1
            else:
                idx += 1
                self.bytes_discarded += 1

        if idx:
            del self._buf[:idx]
        return out


def omni_inverse_kinematics(
    vx_ms: float,
    vy_ms: float,
    vz_rads: float,
    turn_radius_m: float = 0.180,
) -> tuple[float, float, float]:
    """3-wheel omni inverse kinematics matching ``InverseKinematics_omni`` (balance_task.c:839)."""
    if turn_radius_m <= 0.0:
        raise ValueError("turn_radius_m must be positive")
    va = vy_ms + turn_radius_m * vz_rads
    vb = -OMNI_X_PARAMETER * vx_ms - OMNI_Y_PARAMETER * vy_ms + turn_radius_m * vz_rads
    vc = +OMNI_X_PARAMETER * vx_ms - OMNI_Y_PARAMETER * vy_ms + turn_radius_m * vz_rads
    return (va, vb, vc)


def omni_forward_kinematics(
    va_ms: float,
    vb_ms: float,
    vc_ms: float,
    turn_radius_m: float = 0.180,
) -> tuple[float, float, float]:
    """3-wheel omni forward kinematics matching ``Kinematics_omni`` (data_task.c:367)."""
    if turn_radius_m <= 0.0:
        raise ValueError("turn_radius_m must be positive")
    vx = (vc_ms - vb_ms) / (2.0 * OMNI_X_PARAMETER)
    vy = (2.0 * va_ms - vb_ms - vc_ms) / 3.0
    vz = (va_ms + vb_ms + vc_ms) / (3.0 * turn_radius_m)
    return (vx, vy, vz)
