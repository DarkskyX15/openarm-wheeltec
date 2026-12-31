"""Safe keyboard teleoperation CLI for WHEELTEC C50C omni base (+ optional OpenArm).

Design priorities:
- Safe by default: controls ONLY the mobile base unless ``--arms-read-only`` is
  explicitly passed; conservative speed defaults (0.15 m/s linear, 0.30 rad/s
  angular); ``--read-only`` mode emits zero TX bytes; ``--simulate`` runs offline.
- Never relies on fragile key-release events over SSH: in terminal (``termios``)
  mode, every keypress activates a short bounded deadman pulse (default 0.22 s)
  that automatically decays back to ``(0, 0, 0)``. Desktop ``pynput`` mode is
  supported via ``--input=pynput`` (or ``--input=auto`` when ``DISPLAY`` is set).
- Pressing ``Space`` immediately latches zero velocity and calls ``stop()``,
  displaying the resulting ``StopReceipt`` confirmation evidence.
"""

from __future__ import annotations

import argparse
import os
import select
import sys
import termios
import threading
import time
import tty
from dataclasses import dataclass

from .base import StopReceipt, WheeltecBaseConfig, WheeltecOmniBase
from .protocol import DEFAULT_BAUDRATE

HELP_BANNER = """\
Controls:
  W / S   : forward / backward  (+/- x.vel)
  A / D   : strafe left / right (+/- y.vel)
  Q / E   : rotate CCW / CW     (+/- theta.vel)
  [ / ]   : decrease / increase speed scale (20% .. 100%)
  Space   : immediate STOP (zero velocity + stop confirmation)
  P / Esc : stop and quit (Ctrl+C also stops cleanly)
"""


@dataclass
class KeyVelocityMapper:
    """Maps active keys to bounded ``(x.vel, y.vel, theta.vel)`` commands."""

    linear_speed_ms: float = 0.15
    angular_speed_rads: float = 0.30
    speed_scale: float = 1.0
    min_scale: float = 0.2
    max_scale: float = 1.0
    scale_step: float = 0.1
    key_hold_s: float = 0.22

    def __post_init__(self) -> None:
        if self.linear_speed_ms <= 0.0 or self.angular_speed_rads <= 0.0:
            raise ValueError("linear_speed_ms and angular_speed_rads must be strictly positive")
        if self.key_hold_s <= 0.0:
            raise ValueError("key_hold_s must be strictly positive")
        self._active_pulses: dict[str, float] = {}
        self._held_keys: set[str] = set()
        self._stop_requested = False

    def adjust_scale(self, delta: float) -> float:
        self.speed_scale = round(
            max(self.min_scale, min(self.max_scale, self.speed_scale + delta)), 2
        )
        return self.speed_scale

    def clear_motion(self) -> None:
        self._active_pulses.clear()
        self._held_keys.clear()
        self._stop_requested = True

    def on_key_pulse(self, key: str, now_s: float) -> str | None:
        """Register a terminal keypress (auto-expires after ``key_hold_s``)."""
        k = key.lower()
        if k == " ":
            self.clear_motion()
            return "stop"
        if k in ("\x1b", "p", "\x03"):
            self.clear_motion()
            return "quit"
        if k in ("[", "-", "z"):
            self.adjust_scale(-self.scale_step)
            return "scale"
        if k in ("]", "=", "+", "x"):
            self.adjust_scale(+self.scale_step)
            return "scale"
        if k in ("w", "s", "a", "d", "q", "e"):
            self._stop_requested = False
            # Pressing an opposite axis clears its opposite immediately for crisp reversal.
            opposites = {"w": "s", "s": "w", "a": "d", "d": "a", "q": "e", "e": "q"}
            self._active_pulses.pop(opposites[k], None)
            self._active_pulses[k] = now_s + self.key_hold_s
            return "move"
        return None

    def on_key_down(self, key: str) -> str | None:
        """Register a desktop press event (paired with ``on_key_up``)."""
        k = key.lower()
        if k == " ":
            self.clear_motion()
            return "stop"
        if k in ("esc", "p"):
            self.clear_motion()
            return "quit"
        if k in ("[", "-", "z"):
            self.adjust_scale(-self.scale_step)
            return "scale"
        if k in ("]", "=", "+", "x"):
            self.adjust_scale(+self.scale_step)
            return "scale"
        if k in ("w", "s", "a", "d", "q", "e"):
            self._stop_requested = False
            self._held_keys.add(k)
            return "move"
        return None

    def on_key_up(self, key: str) -> None:
        self._held_keys.discard(key.lower())

    def current_velocity(self, now_s: float) -> tuple[float, float, float]:
        """Compute current target ``(vx_ms, vy_ms, vz_rads)`` with automatic pulse expiry."""
        expired = [k for k, deadline in self._active_pulses.items() if now_s >= deadline]
        for k in expired:
            del self._active_pulses[k]

        if self._stop_requested:
            return (0.0, 0.0, 0.0)

        active = set(self._active_pulses) | self._held_keys
        vx_dir = (1.0 if "w" in active else 0.0) - (1.0 if "s" in active else 0.0)
        vy_dir = (1.0 if "a" in active else 0.0) - (1.0 if "d" in active else 0.0)
        vz_dir = (1.0 if "q" in active else 0.0) - (1.0 if "e" in active else 0.0)

        lin = self.linear_speed_ms * self.speed_scale
        ang = self.angular_speed_rads * self.speed_scale
        return (vx_dir * lin, vy_dir * lin, vz_dir * ang)


def _select_input_backend(requested: str) -> str:
    if requested == "terminal":
        return "terminal"
    if requested == "pynput":
        return "pynput"
    # Auto: prefer pynput only when a local display is available and pynput imports cleanly.
    if os.environ.get("DISPLAY"):
        try:
            import pynput  # type: ignore[import-not-found]  # noqa: F401
        except Exception:
            return "terminal"
        return "pynput"
    return "terminal"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="openarm-wheeltec-teleop",
        description="Safe keyboard teleoperation for WHEELTEC C50C omni chassis (+ optional OpenArm).",
    )
    parser.add_argument(
        "--port",
        default="/dev/serial/by-id/usb-WCH.CN_USB_Single_Serial_0002-if00",
        help="WHEELTEC C50C UART3 serial device path.",
    )
    parser.add_argument("--baudrate", type=int, default=DEFAULT_BAUDRATE)
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="Run against offline FakeWheeltecC50C firmware simulator (no hardware).",
    )
    parser.add_argument(
        "--read-only",
        action="store_true",
        help="Passive telemetry viewer only (writes zero bytes to serial).",
    )
    parser.add_argument(
        "--linear-speed",
        type=float,
        default=0.15,
        help="Base linear speed at 100%% scale in m/s (default: 0.15).",
    )
    parser.add_argument(
        "--angular-speed",
        type=float,
        default=0.30,
        help="Base angular speed at 100%% scale in rad/s (default: 0.30).",
    )
    parser.add_argument(
        "--max-linear",
        type=float,
        default=0.30,
        help="Hard fail-closed linear velocity ceiling in m/s (default: 0.30).",
    )
    parser.add_argument(
        "--max-angular",
        type=float,
        default=0.50,
        help="Hard fail-closed angular velocity ceiling in rad/s (default: 0.50).",
    )
    parser.add_argument(
        "--watchdog-timeout",
        type=float,
        default=0.25,
        help="Host watchdog timeout in seconds (default: 0.25).",
    )
    parser.add_argument(
        "--key-hold",
        type=float,
        default=0.22,
        help="Terminal pulse hold duration per keypress in seconds (default: 0.22).",
    )
    parser.add_argument(
        "--hz",
        type=float,
        default=20.0,
        help="Control and HUD refresh loop rate in Hz (default: 20).",
    )
    parser.add_argument(
        "--input",
        choices=("auto", "terminal", "pynput"),
        default="auto",
        help="Keyboard input backend (default: auto; uses terminal over SSH).",
    )
    parser.add_argument(
        "--detailed-obs",
        action="store_true",
        help="Include IMU and host-integrated odometry in status output.",
    )
    parser.add_argument(
        "--arms-read-only",
        action="store_true",
        help="Also connect bimanual OpenArm arms in read-only observation mode via OpenArmWheeltec.",
    )
    parser.add_argument("--left-can", default="can0", help="Left OpenArm SocketCAN port.")
    parser.add_argument("--right-can", default="can1", help="Right OpenArm SocketCAN port.")
    parser.add_argument(
        "--invert-left-gripper",
        action="store_true",
        help="Mirror left gripper sign & limits (required on dy3070 OpenArm 2.0).",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Optional finite run duration in seconds (useful for automated smoke tests).",
    )
    return parser


def _format_hud(
    *,
    mode_label: str,
    cmd_vel: tuple[float, float, float],
    obs: dict[str, float],
    scale: float,
    detailed: bool,
) -> str:
    enabled = obs.get("base.enabled", 0.0) >= 0.5
    volt = obs.get("battery.volt", 0.0)
    base_part = (
        f"[{mode_label}] scale={int(round(scale * 100)):3d}% "
        f"cmd=({cmd_vel[0]:+.2f},{cmd_vel[1]:+.2f},{cmd_vel[2]:+.2f}) "
        f"meas=({obs['x.vel']:+.2f},{obs['y.vel']:+.2f},{obs['theta.vel']:+.2f}) "
        f"en={'ON ' if enabled else 'OFF'} V={volt:5.2f}V"
    )
    if detailed and "x.pos" in obs and "imu.az" in obs:
        base_part += (
            f" odom=({obs['x.pos']:+.2f},{obs['y.pos']:+.2f},{obs['theta.pos']:+.2f})"
            f" az={obs['imu.az']:+.2f}"
        )
    return base_part


def _run_with_terminal_input(
    *,
    base: WheeltecOmniBase,
    mapper: KeyVelocityMapper,
    hz: float,
    read_only: bool,
    mode_label: str,
    detailed: bool,
    duration_s: float | None,
    read_obs_fn,
) -> None:
    period_s = 1.0 / hz
    is_tty = sys.stdin.isatty()
    fd = sys.stdin.fileno() if is_tty else -1
    old_settings = termios.tcgetattr(fd) if is_tty else None
    t_start = time.monotonic()

    try:
        if is_tty:
            tty.setcbreak(fd)
        while True:
            now = time.monotonic()
            if duration_s is not None and (now - t_start) >= duration_s:
                break

            action_event: str | None = None
            if is_tty:
                while select.select([fd], [], [], 0.0)[0]:
                    ch = os.read(fd, 1).decode("utf-8", errors="ignore")
                    if not ch:
                        break
                    ev = mapper.on_key_pulse(ch, time.monotonic())
                    if ev in ("quit", "stop"):
                        action_event = ev
                        break

            if action_event == "quit":
                break
            if action_event == "stop" and not read_only:
                receipt: StopReceipt = base.stop(timeout_s=0.6)
                sys.stdout.write(
                    f"\r\n[STOP] confirmed={receipt.stop_confirmed} reason={receipt.reason} "
                    f"flag_stop={receipt.flag_stop}\r\n"
                )
                sys.stdout.flush()

            cmd_vel = (0.0, 0.0, 0.0) if read_only else mapper.current_velocity(time.monotonic())
            if not read_only:
                base.send_velocity(*cmd_vel)

            obs = read_obs_fn()
            line = _format_hud(
                mode_label=mode_label,
                cmd_vel=cmd_vel,
                obs=obs,
                scale=mapper.speed_scale,
                detailed=detailed,
            )
            sys.stdout.write(f"\r{line:<115}")
            sys.stdout.flush()
            time.sleep(period_s)
    finally:
        if old_settings is not None:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
        sys.stdout.write("\r\n")
        sys.stdout.flush()


def _run_with_pynput_input(
    *,
    base: WheeltecOmniBase,
    mapper: KeyVelocityMapper,
    hz: float,
    read_only: bool,
    mode_label: str,
    detailed: bool,
    duration_s: float | None,
    read_obs_fn,
) -> None:
    from pynput import keyboard  # type: ignore[import-not-found]

    quit_event = threading.Event()
    stop_event = threading.Event()
    lock = threading.Lock()

    def _key_name(key) -> str:
        if key == keyboard.Key.space:
            return " "
        if key == keyboard.Key.esc:
            return "esc"
        char = getattr(key, "char", None)
        return char if isinstance(char, str) else ""

    def on_press(key) -> bool | None:
        name = _key_name(key)
        if not name:
            return None
        with lock:
            ev = mapper.on_key_down(name)
        if ev == "quit":
            quit_event.set()
            return False
        if ev == "stop":
            stop_event.set()
        return None

    def on_release(key) -> None:
        name = _key_name(key)
        if name:
            with lock:
                mapper.on_key_up(name)

    period_s = 1.0 / hz
    t_start = time.monotonic()
    listener = keyboard.Listener(on_press=on_press, on_release=on_release)
    listener.start()
    try:
        while not quit_event.is_set():
            now = time.monotonic()
            if duration_s is not None and (now - t_start) >= duration_s:
                break
            if stop_event.is_set() and not read_only:
                stop_event.clear()
                receipt = base.stop(timeout_s=0.6)
                sys.stdout.write(
                    f"\r\n[STOP] confirmed={receipt.stop_confirmed} reason={receipt.reason} "
                    f"flag_stop={receipt.flag_stop}\r\n"
                )
                sys.stdout.flush()

            with lock:
                cmd_vel = (0.0, 0.0, 0.0) if read_only else mapper.current_velocity(now)
                scale = mapper.speed_scale
            if not read_only:
                base.send_velocity(*cmd_vel)

            obs = read_obs_fn()
            line = _format_hud(
                mode_label=mode_label,
                cmd_vel=cmd_vel,
                obs=obs,
                scale=scale,
                detailed=detailed,
            )
            sys.stdout.write(f"\r{line:<115}")
            sys.stdout.flush()
            time.sleep(period_s)
    finally:
        listener.stop()
        sys.stdout.write("\r\n")
        sys.stdout.flush()


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.linear_speed > args.max_linear:
        parser.error(f"--linear-speed ({args.linear_speed}) exceeds --max-linear ({args.max_linear})")
    if args.angular_speed > args.max_angular:
        parser.error(
            f"--angular-speed ({args.angular_speed}) exceeds --max-angular ({args.max_angular})"
        )

    base_cfg = WheeltecBaseConfig(
        port=args.port,
        baudrate=args.baudrate,
        simulate=args.simulate,
        read_only=args.read_only,
        max_vx_ms=args.max_linear,
        max_vy_ms=args.max_linear,
        max_vz_rads=args.max_angular,
        watchdog_timeout_s=args.watchdog_timeout,
        include_status=True,  # Always show battery.volt & base.enabled in teleop HUD.
        include_imu=args.detailed_obs,
        include_odom=args.detailed_obs,
    )

    mapper = KeyVelocityMapper(
        linear_speed_ms=args.linear_speed,
        angular_speed_rads=args.angular_speed,
        key_hold_s=args.key_hold,
    )
    backend = _select_input_backend(args.input)

    mode_parts = ["SIM" if args.simulate else "LIVE"]
    if args.read_only:
        mode_parts.append("RO")
    if args.arms_read_only:
        mode_parts.append("ARMS-RO")
    mode_label = "/".join(mode_parts)

    robot = None
    if args.arms_read_only:
        from .arms import OpenArmArmConfig
        from .config_openarm_wheeltec import OpenArmWheeltecConfig
        from .openarm_wheeltec import OpenArmWheeltec

        robot_cfg = OpenArmWheeltecConfig(
            enable_arms=True,
            enable_base=True,
            arms_read_only=True,
            simulate=args.simulate,
            invert_left_gripper=args.invert_left_gripper,
            left_arm_config=OpenArmArmConfig(port=args.left_can, side="left", use_can_fd=False),
            right_arm_config=OpenArmArmConfig(port=args.right_can, side="right", use_can_fd=False),
            base_config=base_cfg,
        )
        robot = OpenArmWheeltec(robot_cfg)
        assert robot.base is not None
        base = robot.base
        read_obs_fn = robot.get_observation
    else:
        base = WheeltecOmniBase(base_cfg)
        read_obs_fn = base.get_observation

    print(
        f"openarm-wheeltec keyboard teleop [{mode_label}] input={backend} "
        f"port={'<simulator>' if args.simulate else args.port}"
    )
    print(
        f"Limits: linear<={args.max_linear:.2f} m/s (100%={args.linear_speed:.2f}), "
        f"angular<={args.max_angular:.2f} rad/s (100%={args.angular_speed:.2f}), "
        f"watchdog={args.watchdog_timeout:.2f}s"
    )
    print(HELP_BANNER)

    if robot is not None:
        robot.connect(calibrate=False)
    else:
        base.connect()

    try:
        runner = _run_with_pynput_input if backend == "pynput" else _run_with_terminal_input
        runner(
            base=base,
            mapper=mapper,
            hz=args.hz,
            read_only=args.read_only,
            mode_label=mode_label,
            detailed=args.detailed_obs,
            duration_s=args.duration,
            read_obs_fn=read_obs_fn,
        )
    except KeyboardInterrupt:
        pass
    finally:
        if robot is not None:
            receipt = robot.stop_base(timeout_s=0.8) if not args.read_only else None
            robot.disconnect()
        else:
            receipt = base.disconnect()
        if receipt is not None:
            print(
                f"Disconnected. Final stop_confirmed={receipt.stop_confirmed} "
                f"reason={receipt.reason} flag_stop={receipt.flag_stop}"
            )
        else:
            print("Disconnected.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
