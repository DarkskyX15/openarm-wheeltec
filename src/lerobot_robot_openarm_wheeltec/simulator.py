"""Offline firmware-faithful simulator for WHEELTEC C50C 3-wheel omni chassis.

Models key behaviors verified from ``WHEELTEC_C50X_2026.12.21``:
- 100 Hz control tick with ``Vel_SmoothControl`` ramp (0.02 per 10 ms tick)
- 3-wheel omni inverse/forward kinematics and ±3.5 firmware speed clamp
- 20 Hz 24-byte UART3 status frame generation with BCC XOR checksum
- ``SecurityLevel = 1`` (stock default: no command-loss timeout!) vs ``0`` (1 s timeout)
- Boot delay (0..10 s ignore commands, 10..12 s self-check if EN==1)
- ``FlagStop`` conditions: E-stop (``estop=True``), low voltage (<20 V), software stop
- Firmware zeroing of uplink ``gz`` whenever ``FlagStop != 0``
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass

from .protocol import (
    CMD_FRAME_LEN,
    CMD_HEADER,
    CMD_MODE_VELOCITY,
    CMD_TAIL,
    FIRMWARE_MAX_SPEED,
    FIRMWARE_SMOOTH_STEP,
    LOW_VOLTAGE_CUTOFF_V,
    compute_bcc,
    decode_velocity_command,
    encode_status_frame,
    omni_forward_kinematics,
    omni_inverse_kinematics,
)


def _clamp(value: float, limit: float) -> float:
    return max(-limit, min(limit, value))


def _ramp(current: float, target: float, step: float) -> float:
    if current > target:
        return max(target, current - step)
    return min(target, current + step)


@dataclass
class FakeC50CConfig:
    """Configuration for the offline WHEELTEC C50C firmware simulator."""

    turn_radius_m: float = 0.180
    security_level: int = 1  # Stock firmware default is 1 (NO command-loss watchdog).
    battery_v: float = 25.2
    estop_active: bool = False
    boot_completed: bool = True  # Set False to test 0..12.3s startup sequence.
    smooth_step: float = FIRMWARE_SMOOTH_STEP
    max_speed: float = FIRMWARE_MAX_SPEED
    auto_tick: bool = True  # Background 100Hz sim / 20Hz uplink when used as a live byte transport.
    emit_uplink: bool = True  # Set False to simulate silent/dead serial link (stale telemetry).


class FakeWheeltecC50C:
    """In-memory byte-level simulator implementing the same interface as a serial transport."""

    def __init__(self, config: FakeC50CConfig | None = None) -> None:
        self.config = config or FakeC50CConfig()
        self._lock = threading.Lock()
        self._rx_queue: deque[bytes] = deque()
        self._rx_cond = threading.Condition(self._lock)
        self._tx_buf = bytearray()

        # Firmware internal state.
        self.time_count = 1300 if self.config.boot_completed else 0
        self.security_level = self.config.security_level
        self.battery_v = self.config.battery_v
        self.estop_active = self.config.estop_active
        self.emit_uplink = self.config.emit_uplink
        self.self_check_error = False

        self.cmd_vx = 0.0
        self.cmd_vy = 0.0
        self.cmd_vz = 0.0
        self.smooth_vx = 0.0
        self.smooth_vy = 0.0
        self.smooth_vz = 0.0
        self.wheel_a = 0.0
        self.wheel_b = 0.0
        self.wheel_c = 0.0
        self.command_lost_count = 0
        self.flag_stop = 1 if self._compute_turn_off() else 0
        self._prev_turn_off = bool(self.flag_stop)

        self.received_commands: list[tuple[float, float, float]] = []
        self._tick_counter = 0
        self._open = False
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def _compute_turn_off(self) -> bool:
        return (
            self.battery_v < LOW_VOLTAGE_CUTOFF_V
            or self.estop_active
            or self.self_check_error
        )

    @property
    def is_open(self) -> bool:
        with self._lock:
            return self._open

    def open(self) -> None:
        with self._lock:
            if self._open:
                return
            self._open = True
            self._stop_event.clear()
            if self.config.auto_tick:
                self._thread = threading.Thread(
                    target=self._run_loop, name="fake-wheeltec-c50c", daemon=True
                )
                self._thread.start()

    def close(self) -> None:
        with self._lock:
            if not self._open:
                return
            self._open = False
            self._stop_event.set()
            self._rx_cond.notify_all()
            thread = self._thread
            self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.0)

    def _run_loop(self) -> None:
        next_tick = time.monotonic()
        while not self._stop_event.is_set():
            self.step_10ms()
            next_tick += 0.01
            delay = next_tick - time.monotonic()
            if delay > 0:
                self._stop_event.wait(delay)
            else:
                next_tick = time.monotonic()

    def write(self, data: bytes) -> int:
        with self._lock:
            if not self._open:
                raise RuntimeError("FakeWheeltecC50C transport is not open")
            self._consume_tx_locked(data)
            return len(data)

    def read(self, max_bytes: int = 256, timeout_s: float = 0.05) -> bytes:
        deadline = time.monotonic() + max(0.0, timeout_s)
        with self._rx_cond:
            while self._open and not self._rx_queue:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return b""
                self._rx_cond.wait(timeout=remaining)
            if not self._rx_queue:
                return b""
            out = bytearray()
            while self._rx_queue and len(out) < max_bytes:
                chunk = self._rx_queue.popleft()
                if len(out) + len(chunk) <= max_bytes:
                    out.extend(chunk)
                else:
                    take = max_bytes - len(out)
                    out.extend(chunk[:take])
                    self._rx_queue.appendleft(chunk[take:])
                    break
            return bytes(out)

    def _consume_tx_locked(self, data: bytes) -> None:
        # Mirror USART3_IRQHandler: ignore all bytes during first 10s (time_count < 1000).
        if self.time_count < 1000:
            return
        self._tx_buf.extend(data)
        while self._tx_buf:
            if self._tx_buf[0] != CMD_HEADER:
                del self._tx_buf[0]
                continue
            if len(self._tx_buf) < CMD_FRAME_LEN:
                break
            candidate = bytes(self._tx_buf[:CMD_FRAME_LEN])
            if candidate[10] == CMD_TAIL and compute_bcc(candidate[:9]) == candidate[9]:
                cmd = decode_velocity_command(candidate)
                self.command_lost_count = 0
                if cmd.mode == CMD_MODE_VELOCITY:
                    self.cmd_vx = cmd.vx_ms
                    self.cmd_vy = cmd.vy_ms
                    self.cmd_vz = cmd.vz_rads
                    self.received_commands.append((cmd.vx_ms, cmd.vy_ms, cmd.vz_rads))
                del self._tx_buf[:CMD_FRAME_LEN]
            else:
                del self._tx_buf[0]

    def step_10ms(self) -> bytes | None:
        """Advance firmware by one 10 ms control tick; returns a 24B frame every 5th tick (20 Hz)."""
        with self._lock:
            if self.time_count < 3000:
                self.time_count += 1

            # Startup self-check window (10.0s .. 12.3s) mirrors balance_task.c:63-74.
            target_vx, target_vy, target_vz = 0.0, 0.0, 0.0
            if 1000 < self.time_count < 1200:
                target_vx = 0.2
            elif 1200 < self.time_count < 1230:
                target_vx = 0.0
            elif self.time_count > 1230:
                if self.security_level == 0:
                    self.command_lost_count += 1
                    if self.command_lost_count > 100:
                        self.cmd_vx = 0.0
                        self.cmd_vy = 0.0
                        self.cmd_vz = 0.0
                target_vx, target_vy, target_vz = self.cmd_vx, self.cmd_vy, self.cmd_vz

            turn_off = self._compute_turn_off()
            if not turn_off and self._prev_turn_off:
                # Re-enable clears stale target & smooth velocity (balance_task.c:1157-1164).
                self.cmd_vx = self.cmd_vy = self.cmd_vz = 0.0
                self.smooth_vx = self.smooth_vy = self.smooth_vz = 0.0
                target_vx = target_vy = target_vz = 0.0
            self._prev_turn_off = turn_off
            self.flag_stop = 1 if turn_off else 0

            if self.flag_stop == 0 and self.time_count > 1000:
                t_vx = _clamp(target_vx, self.config.max_speed)
                t_vy = _clamp(target_vy, self.config.max_speed)
                t_vz = _clamp(target_vz, self.config.max_speed)
                self.smooth_vx = _ramp(self.smooth_vx, t_vx, self.config.smooth_step)
                self.smooth_vy = _ramp(self.smooth_vy, t_vy, self.config.smooth_step)
                self.smooth_vz = _ramp(self.smooth_vz, t_vz, self.config.smooth_step)
                va, vb, vc = omni_inverse_kinematics(
                    self.smooth_vx, self.smooth_vy, self.smooth_vz, self.config.turn_radius_m
                )
                self.wheel_a = _clamp(va, self.config.max_speed)
                self.wheel_b = _clamp(vb, self.config.max_speed)
                self.wheel_c = _clamp(vc, self.config.max_speed)
            else:
                # UnResponseControl(UN_LOCK): cut PWM; wheels coast quickly to zero in sim.
                self.wheel_a = _ramp(self.wheel_a, 0.0, self.config.smooth_step * 2.0)
                self.wheel_b = _ramp(self.wheel_b, 0.0, self.config.smooth_step * 2.0)
                self.wheel_c = _ramp(self.wheel_c, 0.0, self.config.smooth_step * 2.0)

            self._tick_counter += 1
            if self._tick_counter % 5 != 0:
                return None

            vx, vy, vz = omni_forward_kinematics(
                self.wheel_a, self.wheel_b, self.wheel_c, self.config.turn_radius_m
            )
            frame = encode_status_frame(
                flag_stop=self.flag_stop,
                vx_ms=vx,
                vy_ms=vy,
                vz_rads=vz,
                ax_ms2=0.0,
                ay_ms2=0.0,
                az_ms2=9.8,
                gx_rads=0.0,
                gy_rads=0.0,
                gz_rads=vz,
                battery_v=self.battery_v,
            )
            if self.emit_uplink:
                self._rx_queue.append(frame)
                self._rx_cond.notify_all()
            return frame

    def set_estop(self, active: bool) -> None:
        with self._lock:
            self.estop_active = bool(active)

    def set_battery_voltage(self, voltage_v: float) -> None:
        with self._lock:
            self.battery_v = float(voltage_v)

    def set_emit_uplink(self, enabled: bool) -> None:
        with self._lock:
            self.emit_uplink = bool(enabled)

    def inject_raw_uplink(self, data: bytes) -> None:
        """Inject arbitrary bytes (e.g., noise or auxiliary frames) into the uplink stream."""
        with self._rx_cond:
            self._rx_queue.append(data)
            self._rx_cond.notify_all()
