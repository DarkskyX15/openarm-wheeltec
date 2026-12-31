"""WHEELTEC C50C 3-wheel omni base driver with deadman watchdog and stop evidence.

Hardware driver dependencies (``pyserial``) are imported lazily only when opening
a physical serial port so offline imports, config validation, and simulator tests
require no hardware or third-party serial package.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from typing import Protocol

from .protocol import (
    DEFAULT_BAUDRATE,
    ChassisTelemetry,
    UplinkFrameParser,
    encode_velocity_command,
)
from .simulator import FakeC50CConfig, FakeWheeltecC50C


class ByteTransport(Protocol):
    """Minimal byte-stream transport boundary (serial port or offline simulator)."""

    @property
    def is_open(self) -> bool: ...

    def open(self) -> None: ...

    def close(self) -> None: ...

    def read(self, max_bytes: int = 256, timeout_s: float = 0.05) -> bytes: ...

    def write(self, data: bytes) -> int: ...


class SerialByteTransport:
    """Lazy ``pyserial`` wrapper for C50C UART3 (115200 8N1)."""

    def __init__(self, port: str, baudrate: int = DEFAULT_BAUDRATE, read_only: bool = False) -> None:
        self.port = port
        self.baudrate = baudrate
        self.read_only = read_only
        self._serial = None

    @property
    def is_open(self) -> bool:
        return self._serial is not None and bool(self._serial.is_open)

    def open(self) -> None:
        if self.is_open:
            return
        try:
            import serial  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "pyserial is required for physical WHEELTEC serial communication. "
                "Install with `pip install 'lerobot_robot_openarm_wheeltec[serial]'`."
            ) from exc
        self._serial = serial.Serial(
            port=self.port,
            baudrate=self.baudrate,
            bytesize=serial.EIGHTBITS,
            parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE,
            timeout=0.05,
            write_timeout=0.1,
            rtscts=False,
            dsrdtr=False,
            exclusive=True,
        )
        self._serial.reset_input_buffer()

    def close(self) -> None:
        if self._serial is not None:
            try:
                self._serial.close()
            finally:
                self._serial = None

    def read(self, max_bytes: int = 256, timeout_s: float = 0.05) -> bytes:
        if self._serial is None:
            raise RuntimeError("Serial port is not open")
        self._serial.timeout = timeout_s
        return bytes(self._serial.read(max_bytes))

    def write(self, data: bytes) -> int:
        if self.read_only:
            raise PermissionError("WHEELTEC base transport is configured read-only")
        if self._serial is None:
            raise RuntimeError("Serial port is not open")
        written = self._serial.write(data)
        self._serial.flush()
        return int(written)


@dataclass
class WheeltecBaseConfig:
    """Configuration for the WHEELTEC C50C 3-wheel omni chassis."""

    port: str = "/dev/serial/by-id/usb-WCH.CN_USB_Single_Serial_0002-if00"
    baudrate: int = DEFAULT_BAUDRATE

    # Safety & execution mode.
    simulate: bool = False
    read_only: bool = False
    reject_out_of_bounds: bool = True

    # Conservative default velocity limits (firmware clamp is 3.5 m/s, unsafe indoors).
    max_vx_ms: float = 0.30
    max_vy_ms: float = 0.30
    max_vz_rads: float = 0.50

    # Local deadman watchdog & telemetry freshness thresholds.
    # Compensates for stock firmware SecurityLevel=1 (no firmware command-loss timeout).
    watchdog_timeout_s: float = 0.25
    tx_rate_hz: float = 20.0
    stale_telemetry_timeout_s: float = 0.35
    connect_timeout_s: float = 2.0

    # Stop confirmation thresholds.
    stop_linear_eps_ms: float = 0.02
    stop_angular_eps_rads: float = 0.05
    stop_confirm_frames: int = 2

    # Observation schema: minimal by default (x.vel, y.vel, theta.vel only).
    include_detailed_obs: bool = False
    include_imu: bool = False
    include_status: bool = False
    include_odom: bool = False

    def __post_init__(self) -> None:
        if self.max_vx_ms <= 0.0 or self.max_vy_ms <= 0.0 or self.max_vz_rads <= 0.0:
            raise ValueError("Base velocity limits must be strictly positive")
        if self.watchdog_timeout_s <= 0.0 or self.tx_rate_hz <= 0.0:
            raise ValueError("watchdog_timeout_s and tx_rate_hz must be strictly positive")
        if self.stale_telemetry_timeout_s <= 0.0:
            raise ValueError("stale_telemetry_timeout_s must be strictly positive")
        if self.stop_confirm_frames < 1:
            raise ValueError("stop_confirm_frames must be >= 1")

    @property
    def want_imu(self) -> bool:
        return self.include_detailed_obs or self.include_imu

    @property
    def want_status(self) -> bool:
        return self.include_detailed_obs or self.include_status

    @property
    def want_odom(self) -> bool:
        return self.include_detailed_obs or self.include_odom

    def observation_feature_keys(self) -> tuple[str, ...]:
        keys: list[str] = ["x.vel", "y.vel", "theta.vel"]
        if self.want_imu:
            keys.extend(["imu.ax", "imu.ay", "imu.az", "imu.gx", "imu.gy", "imu.gz"])
        if self.want_status:
            keys.extend(["battery.volt", "base.enabled"])
        if self.want_odom:
            keys.extend(["x.pos", "y.pos", "theta.pos"])
        return tuple(keys)

    def action_feature_keys(self) -> tuple[str, ...]:
        if self.read_only:
            return ()
        return ("x.vel", "y.vel", "theta.vel")


@dataclass(frozen=True)
class StopReceipt:
    """Evidence returned by ``WheeltecOmniBase.stop()``."""

    stop_confirmed: bool
    flag_stop: int | None
    measured_vx_ms: float | None
    measured_vy_ms: float | None
    measured_vz_rads: float | None
    reason: str


class WheeltecOmniBase:
    """Thread-safe controller for a WHEELTEC C50C 3-wheel omni base.

    Separates:
    - requested target velocity (from ``send_velocity``)
    - applied target velocity (actually transmitted on the wire, overridden to 0 by watchdog/stop)
    - measured state (decoded from 20 Hz uplink status frames)
    - stop confirmation (verified from uplink velocity convergence or ``flag_stop != 0``)
    """

    def __init__(
        self,
        config: WheeltecBaseConfig | None = None,
        *,
        transport: ByteTransport | None = None,
    ) -> None:
        self.config = config or WheeltecBaseConfig()
        if transport is not None:
            self._transport: ByteTransport = transport
        elif self.config.simulate:
            self._transport = FakeWheeltecC50C(FakeC50CConfig())
        else:
            self._transport = SerialByteTransport(
                port=self.config.port,
                baudrate=self.config.baudrate,
                read_only=self.config.read_only,
            )

        self._lock = threading.Lock()
        self._frame_cond = threading.Condition(self._lock)
        self._parser = UplinkFrameParser()

        self._connected = False
        self._stop_event = threading.Event()
        self._rx_thread: threading.Thread | None = None
        self._tx_thread: threading.Thread | None = None

        self._latest_telemetry: ChassisTelemetry | None = None
        self._latest_rx_monotonic: float | None = None
        self._frame_seq = 0
        self._consecutive_stopped_frames = 0

        # Command state (protected by _lock).
        self._requested_vel: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._applied_vel: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._last_cmd_monotonic: float = 0.0
        self._watchdog_tripped = False
        self._stop_latched = False

        # Host-integrated odometry (estimated, relative to connect/reset).
        self._odom_x = 0.0
        self._odom_y = 0.0
        self._odom_theta = 0.0
        self._last_odom_ts: float | None = None

    @property
    def is_connected(self) -> bool:
        with self._lock:
            return self._connected

    @property
    def applied_velocity(self) -> tuple[float, float, float]:
        with self._lock:
            return self._applied_vel

    @property
    def watchdog_tripped(self) -> bool:
        with self._lock:
            return self._watchdog_tripped

    def observation_features(self) -> dict[str, type]:
        return dict.fromkeys(self.config.observation_feature_keys(), float)

    def action_features(self) -> dict[str, type]:
        return dict.fromkeys(self.config.action_feature_keys(), float)

    def connect(self) -> None:
        with self._lock:
            if self._connected:
                raise RuntimeError("WheeltecOmniBase is already connected")
            self._parser = UplinkFrameParser()
            self._latest_telemetry = None
            self._latest_rx_monotonic = None
            self._frame_seq = 0
            self._consecutive_stopped_frames = 0
            self._requested_vel = (0.0, 0.0, 0.0)
            self._applied_vel = (0.0, 0.0, 0.0)
            self._last_cmd_monotonic = 0.0
            self._watchdog_tripped = False
            self._stop_latched = False
            self._odom_x = 0.0
            self._odom_y = 0.0
            self._odom_theta = 0.0
            self._last_odom_ts = None
            self._stop_event.clear()

        self._transport.open()
        try:
            rx_thread = threading.Thread(target=self._rx_loop, name="wheeltec-rx", daemon=True)
            rx_thread.start()
            tx_thread: threading.Thread | None = None
            if not self.config.read_only:
                tx_thread = threading.Thread(
                    target=self._tx_watchdog_loop, name="wheeltec-watchdog", daemon=True
                )
                tx_thread.start()

            with self._lock:
                self._rx_thread = rx_thread
                self._tx_thread = tx_thread
                self._connected = True

            # Verify live telemetry arrives before declaring connected (no TX sent in read_only).
            if not self._wait_for_first_frame(self.config.connect_timeout_s):
                raise TimeoutError(
                    f"No valid 24-byte WHEELTEC telemetry received within {self.config.connect_timeout_s:.2f}s"
                )
        except Exception:
            self._shutdown_threads_and_transport()
            raise

    def disconnect(self) -> StopReceipt | None:
        receipt: StopReceipt | None = None
        if self.is_connected and not self.config.read_only:
            try:
                receipt = self.stop(timeout_s=0.8)
            except Exception:
                receipt = StopReceipt(False, None, None, None, None, "stop_failed_during_disconnect")
        self._shutdown_threads_and_transport()
        return receipt

    def _shutdown_threads_and_transport(self) -> None:
        self._stop_event.set()
        with self._lock:
            self._connected = False
            rx_thread = self._rx_thread
            tx_thread = self._tx_thread
            self._rx_thread = None
            self._tx_thread = None
            self._frame_cond.notify_all()
        if tx_thread is not None and tx_thread.is_alive():
            tx_thread.join(timeout=1.0)
        if rx_thread is not None and rx_thread.is_alive():
            rx_thread.join(timeout=1.0)
        self._transport.close()

    def _wait_for_first_frame(self, timeout_s: float) -> bool:
        deadline = time.monotonic() + timeout_s
        with self._frame_cond:
            while self._latest_telemetry is None and not self._stop_event.is_set():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._frame_cond.wait(timeout=remaining)
            return self._latest_telemetry is not None

    def _rx_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                chunk = self._transport.read(256, timeout_s=0.05)
            except Exception:
                if self._stop_event.is_set():
                    break
                time.sleep(0.02)
                continue
            if not chunk:
                continue
            now = time.monotonic()
            frames = self._parser.feed(chunk, timestamp_s=now)
            if not frames:
                continue
            with self._frame_cond:
                for telemetry in frames:
                    self._update_odometry_locked(telemetry)
                    self._latest_telemetry = telemetry
                    self._latest_rx_monotonic = now
                    self._frame_seq += 1
                    if self._is_telemetry_stopped(telemetry):
                        self._consecutive_stopped_frames += 1
                    else:
                        self._consecutive_stopped_frames = 0
                self._frame_cond.notify_all()

    def _update_odometry_locked(self, telemetry: ChassisTelemetry) -> None:
        if self._last_odom_ts is not None:
            dt = telemetry.timestamp_s - self._last_odom_ts
            if 0.0 < dt < 0.5:
                vx = telemetry.vx_ms
                vy = telemetry.vy_ms
                vz = telemetry.vz_rads
                c = math.cos(self._odom_theta)
                s = math.sin(self._odom_theta)
                self._odom_x += (vx * c - vy * s) * dt
                self._odom_y += (vx * s + vy * c) * dt
                self._odom_theta += vz * dt
        self._last_odom_ts = telemetry.timestamp_s

    def reset_odometry(self) -> None:
        with self._lock:
            self._odom_x = 0.0
            self._odom_y = 0.0
            self._odom_theta = 0.0
            self._last_odom_ts = self._latest_rx_monotonic

    def _is_telemetry_stopped(self, t: ChassisTelemetry) -> bool:
        if t.flag_stop != 0:
            return True
        return (
            abs(t.vx_ms) <= self.config.stop_linear_eps_ms
            and abs(t.vy_ms) <= self.config.stop_linear_eps_ms
            and abs(t.vz_rads) <= self.config.stop_angular_eps_rads
        )

    def _tx_watchdog_loop(self) -> None:
        period_s = 1.0 / self.config.tx_rate_hz
        next_tick = time.monotonic()
        while not self._stop_event.is_set():
            now = time.monotonic()
            with self._lock:
                telemetry_stale = (
                    self._latest_rx_monotonic is not None
                    and (now - self._latest_rx_monotonic) > self.config.stale_telemetry_timeout_s
                )
                cmd_expired = (
                    self._last_cmd_monotonic == 0.0
                    or (now - self._last_cmd_monotonic) > self.config.watchdog_timeout_s
                )
                if self._stop_latched or telemetry_stale or cmd_expired:
                    if cmd_expired and self._requested_vel != (0.0, 0.0, 0.0):
                        self._watchdog_tripped = True
                    tx_vel = (0.0, 0.0, 0.0)
                else:
                    tx_vel = self._requested_vel
                self._applied_vel = tx_vel

            try:
                frame = encode_velocity_command(*tx_vel)
                self._transport.write(frame)
            except Exception:
                if self._stop_event.is_set():
                    break

            next_tick += period_s
            delay = next_tick - time.monotonic()
            if delay > 0:
                self._stop_event.wait(delay)
            else:
                next_tick = time.monotonic()

    def validate_velocity(self, vx_ms: float, vy_ms: float, vz_rads: float) -> tuple[float, float, float]:
        """Validate (and reject or clip per config) a body-frame velocity command."""
        values = (vx_ms, vy_ms, vz_rads)
        labels = ("x.vel", "y.vel", "theta.vel")
        limits = (self.config.max_vx_ms, self.config.max_vy_ms, self.config.max_vz_rads)
        checked: list[float] = []
        for value, label, limit in zip(values, labels, limits, strict=True):
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
                raise ValueError(f"{label} must be a finite number, got {value!r}")
            fval = float(value)
            if abs(fval) > limit:
                if self.config.reject_out_of_bounds:
                    raise ValueError(f"{label}={fval:.4f} exceeds configured limit ±{limit:.4f}")
                fval = max(-limit, min(limit, fval))
            checked.append(fval)
        return (checked[0], checked[1], checked[2])

    def get_latest_telemetry(self) -> ChassisTelemetry:
        """Return the latest fresh telemetry frame, raising TimeoutError if stale or missing."""
        now = time.monotonic()
        with self._lock:
            if not self._connected:
                raise RuntimeError("WheeltecOmniBase is not connected")
            if self._latest_telemetry is None or self._latest_rx_monotonic is None:
                raise TimeoutError("No WHEELTEC telemetry received yet")
            age_s = now - self._latest_rx_monotonic
            if age_s > self.config.stale_telemetry_timeout_s:
                raise TimeoutError(
                    f"WHEELTEC telemetry is stale (age={age_s:.3f}s > {self.config.stale_telemetry_timeout_s:.3f}s)"
                )
            return self._latest_telemetry

    def get_observation(self) -> dict[str, float]:
        """Build a flat LeRobot observation dictionary per configured detail level."""
        telemetry = self.get_latest_telemetry()
        obs: dict[str, float] = {
            "x.vel": telemetry.vx_ms,
            "y.vel": telemetry.vy_ms,
            "theta.vel": telemetry.vz_rads,
        }
        if self.config.want_imu:
            obs["imu.ax"] = telemetry.ax_ms2
            obs["imu.ay"] = telemetry.ay_ms2
            obs["imu.az"] = telemetry.az_ms2
            obs["imu.gx"] = telemetry.gx_rads
            obs["imu.gy"] = telemetry.gy_rads
            obs["imu.gz"] = telemetry.gz_rads
        if self.config.want_status:
            obs["battery.volt"] = telemetry.battery_v
            obs["base.enabled"] = 1.0 if telemetry.enabled else 0.0
        if self.config.want_odom:
            with self._lock:
                obs["x.pos"] = self._odom_x
                obs["y.pos"] = self._odom_y
                obs["theta.pos"] = self._odom_theta
        return obs

    def send_velocity(self, vx_ms: float, vy_ms: float, vz_rads: float) -> dict[str, float]:
        """Submit a bounded body-frame velocity command (refreshes the deadman watchdog)."""
        if self.config.read_only:
            raise PermissionError("WHEELTEC base is configured read-only")
        # Require fresh telemetry before accepting motion writes.
        self.get_latest_telemetry()
        validated = self.validate_velocity(vx_ms, vy_ms, vz_rads)

        now = time.monotonic()
        with self._lock:
            if not self._connected:
                raise RuntimeError("WheeltecOmniBase is not connected")
            self._requested_vel = validated
            self._applied_vel = validated
            self._last_cmd_monotonic = now
            self._watchdog_tripped = False
            self._stop_latched = False

        # Send immediately for low latency; watchdog thread maintains/zeros it thereafter.
        self._transport.write(encode_velocity_command(*validated))
        return {"x.vel": validated[0], "y.vel": validated[1], "theta.vel": validated[2]}

    def stop(self, timeout_s: float = 1.0) -> StopReceipt:
        """Command zero velocity and wait for independent uplink confirmation of stopping."""
        with self._lock:
            if not self._connected:
                return StopReceipt(False, None, None, None, None, "not_connected")
            self._requested_vel = (0.0, 0.0, 0.0)
            self._applied_vel = (0.0, 0.0, 0.0)
            self._stop_latched = True

        if not self.config.read_only:
            try:
                self._transport.write(encode_velocity_command(0.0, 0.0, 0.0))
            except Exception:
                return StopReceipt(False, None, None, None, None, "stop_write_failed")

        deadline = time.monotonic() + max(0.05, timeout_s)
        with self._frame_cond:
            while time.monotonic() < deadline and not self._stop_event.is_set():
                t = self._latest_telemetry
                now = time.monotonic()
                fresh = (
                    t is not None
                    and self._latest_rx_monotonic is not None
                    and (now - self._latest_rx_monotonic) <= self.config.stale_telemetry_timeout_s
                )
                if fresh and t is not None and self._consecutive_stopped_frames >= self.config.stop_confirm_frames:
                    return StopReceipt(
                        stop_confirmed=True,
                        flag_stop=t.flag_stop,
                        measured_vx_ms=t.vx_ms,
                        measured_vy_ms=t.vy_ms,
                        measured_vz_rads=t.vz_rads,
                        reason="disabled_flag_stop" if t.flag_stop != 0 else "velocity_zero_confirmed",
                    )
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._frame_cond.wait(timeout=min(remaining, 0.05))

            t = self._latest_telemetry
            return StopReceipt(
                stop_confirmed=False,
                flag_stop=t.flag_stop if t is not None else None,
                measured_vx_ms=t.vx_ms if t is not None else None,
                measured_vy_ms=t.vy_ms if t is not None else None,
                measured_vz_rads=t.vz_rads if t is not None else None,
                reason="stop_unconfirmed_timeout",
            )
