"""Safe keyboard teleoperation CLI for WHEELTEC C50C omni base and bimanual OpenArm.

Design priorities:
- Safe by default: controls ONLY the mobile base unless ``--with-arms``,
  ``--arms-only``, or ``--arms-read-only`` is explicitly passed; conservative
  limits (0.15 m/s linear, 0.30 rad/s angular, 2.0 deg arm step, 5.0 deg
  ``max_relative_target``); ``--read-only`` emits zero motion commands;
  ``--simulate`` runs fully offline.
- Sync-on-enable for arms: initializes arm targets from current measured joint
  angles right after connect so enabling teleop never jumps to 0 deg.
- Never relies on fragile key-release events over SSH: in terminal (``termios``)
  mode, base motion keys activate a short bounded deadman pulse (default 0.22 s)
  that automatically decays back to ``(0, 0, 0)``. Desktop ``pynput`` mode is
  supported via ``--input=pynput`` (or ``--input=auto`` when ``DISPLAY`` is set).
- Pressing ``Space`` immediately stops the base (reporting ``StopReceipt``) and
  re-syncs arm targets to current measured angles.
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
from typing import Any

from .arms import (
    OPENARM_MOTOR_NAMES,
    STATION_DY3070_POSITION_KD,
    STATION_DY3070_POSITION_KP,
    BiOpenArmAdapter,
    OpenArmArmConfig,
    default_joint_limits_for_side,
)
from .base import StopReceipt, WheeltecBaseConfig, WheeltecOmniBase
from .protocol import DEFAULT_BAUDRATE

HELP_BANNER = """\
Base Controls:
  W / S   : forward / backward  (+/- x.vel)
  A / D   : strafe left / right (+/- y.vel)
  Q / E   : rotate CCW / CW     (+/- theta.vel)
  [ / ]   : decrease / increase base speed scale (20% .. 100%)

Bimanual Arm Controls (active with --with-arms or --arms-only):
  L / R   : select LEFT / RIGHT arm (Tab also toggles arm)
  1 .. 7  : select joint_1 .. joint_7 on active arm
  8 / G   : select gripper on active arm
  I / K   : active joint +step / -step (degrees)
  O / U   : quick OPEN (-step) / CLOSE (+step) active arm gripper
  H       : re-sync arm targets to current measured pose

Global:
  Space   : immediate STOP base + HOLD arms at current pose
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


class ArmKeyboardController:
    """Incremental joint-space keyboard controller for bimanual OpenArm follower arms.

    Maintains canonical target positions (degrees) initialized from measured
    observations (sync-on-enable) and clamped to per-side canonical joint limits.
    """

    def __init__(
        self,
        *,
        joint_step_deg: float = 2.0,
        gripper_step_deg: float = 5.0,
        left_limits: dict[str, tuple[float, float]] | None = None,
        right_limits: dict[str, tuple[float, float]] | None = None,
    ) -> None:
        if joint_step_deg <= 0.0 or gripper_step_deg <= 0.0:
            raise ValueError("joint_step_deg and gripper_step_deg must be strictly positive")
        self.joint_step_deg = float(joint_step_deg)
        self.gripper_step_deg = float(gripper_step_deg)
        self.limits: dict[str, dict[str, tuple[float, float]]] = {
            "left": dict(left_limits or default_joint_limits_for_side("left")),
            "right": dict(right_limits or default_joint_limits_for_side("right")),
        }
        self.active_side: str = "left"
        self.active_motor: str = "joint_1"
        self.targets: dict[str, float] = {
            f"{side}_{motor}.pos": 0.0
            for side in ("left", "right")
            for motor in OPENARM_MOTOR_NAMES
        }

    def sync_from_observation(self, obs: dict[str, Any]) -> None:
        """Snap all arm targets to the latest measured joint positions."""
        for key in list(self.targets):
            if key in obs:
                self.targets[key] = float(obs[key])

    @property
    def active_key(self) -> str:
        return f"{self.active_side}_{self.active_motor}.pos"

    def _nudge(self, side: str, motor: str, delta_deg: float) -> float:
        key = f"{side}_{motor}.pos"
        low, high = self.limits[side][motor]
        updated = max(low, min(high, self.targets[key] + delta_deg))
        self.targets[key] = updated
        return updated

    def handle_key(self, key: str) -> str | None:
        """Handle an arm selection or nudge key. Returns event label or ``None``."""
        k = key.lower()
        if k == "l":
            self.active_side = "left"
            return "arm_select"
        if k == "r":
            self.active_side = "right"
            return "arm_select"
        if k in ("\t", "tab"):
            self.active_side = "right" if self.active_side == "left" else "left"
            return "arm_select"
        if k in ("1", "2", "3", "4", "5", "6", "7"):
            self.active_motor = f"joint_{k}"
            return "arm_select"
        if k in ("8", "g"):
            self.active_motor = "gripper"
            return "arm_select"
        if k == "i":
            step = self.gripper_step_deg if self.active_motor == "gripper" else self.joint_step_deg
            self._nudge(self.active_side, self.active_motor, +step)
            return "arm_move"
        if k == "k":
            step = self.gripper_step_deg if self.active_motor == "gripper" else self.joint_step_deg
            self._nudge(self.active_side, self.active_motor, -step)
            return "arm_move"
        if k == "o":
            # Canonical OpenArm gripper convention: negative opens (-65..0 deg).
            self._nudge(self.active_side, "gripper", -self.gripper_step_deg)
            return "arm_move"
        if k == "u":
            self._nudge(self.active_side, "gripper", +self.gripper_step_deg)
            return "arm_move"
        if k == "h":
            return "arm_resync"
        return None

    def current_action(self) -> dict[str, float]:
        return dict(self.targets)


class _StandaloneCombinedRobot:
    """Fallback combined holder when upstream ``lerobot`` is not installed locally."""

    def __init__(self, arms: BiOpenArmAdapter | None, base: WheeltecOmniBase | None) -> None:
        self.arms = arms
        self.base = base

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

    def get_observation(self) -> dict[str, Any]:
        obs: dict[str, Any] = {}
        if self.arms is not None:
            obs.update(self.arms.get_observation())
        if self.base is not None:
            obs.update(self.base.get_observation())
        return obs

    def send_action(self, action: dict[str, Any]) -> dict[str, Any]:
        sent: dict[str, Any] = {}
        if self.arms is not None:
            arm_act = {k: v for k, v in action.items() if k.startswith(("left_", "right_"))}
            if arm_act:
                sent.update(self.arms.send_action(arm_act))
        if self.base is not None and all(k in action for k in ("x.vel", "y.vel", "theta.vel")):
            sent.update(self.base.send_velocity(action["x.vel"], action["y.vel"], action["theta.vel"]))
        return sent

    def stop_base(self, timeout_s: float = 1.0) -> StopReceipt | None:
        return None if self.base is None else self.base.stop(timeout_s=timeout_s)

    def disconnect(self) -> None:
        if self.base is not None and self.base.is_connected:
            self.base.disconnect()
        if self.arms is not None and self.arms.is_connected:
            self.arms.disconnect()


def _select_input_backend(requested: str) -> str:
    if requested == "terminal":
        return "terminal"
    if requested == "pynput":
        return "pynput"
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
        description="Safe keyboard teleoperation for WHEELTEC C50C omni chassis and bimanual OpenArm.",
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
        help="Run against offline simulators (FakeWheeltecC50C + SimulatedOpenArmFollower).",
    )
    parser.add_argument(
        "--read-only",
        action="store_true",
        help="Passive telemetry viewer only (zero motion commands to base or arms).",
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
        help="Terminal pulse hold duration per base keypress in seconds (default: 0.22).",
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
        help="Include IMU and host-integrated odometry in base status output.",
    )

    arm_mode = parser.add_mutually_exclusive_group()
    arm_mode.add_argument(
        "--with-arms",
        action="store_true",
        help="Enable BOTH mobile base and writable bimanual OpenArm keyboard control.",
    )
    arm_mode.add_argument(
        "--arms-only",
        action="store_true",
        help="Disable mobile base and test ONLY bimanual OpenArm keyboard control.",
    )
    arm_mode.add_argument(
        "--arms-read-only",
        action="store_true",
        help="Connect bimanual OpenArm arms in read-only observation mode alongside the base.",
    )

    parser.add_argument("--robot-id", default="my_bimanual_follower", help="LeRobot calibration ID.")
    parser.add_argument("--left-can", default="can0", help="Left OpenArm SocketCAN port.")
    parser.add_argument("--right-can", default="can1", help="Right OpenArm SocketCAN port.")
    parser.add_argument(
        "--invert-left-gripper",
        action="store_true",
        help="Mirror left gripper sign & limits (required on dy3070 OpenArm 2.0).",
    )
    parser.add_argument(
        "--arm-step-deg",
        type=float,
        default=2.0,
        help="Degrees per keypress for arm joints J1..J7 (default: 2.0).",
    )
    parser.add_argument(
        "--gripper-step-deg",
        type=float,
        default=5.0,
        help="Degrees per keypress for grippers (default: 5.0).",
    )
    parser.add_argument(
        "--max-relative-target",
        type=float,
        default=5.0,
        help="Per-step arm safety cap in degrees passed to OpenArmFollower (default: 5.0).",
    )
    parser.add_argument(
        "--soft-gains",
        action="store_true",
        help="Use softer dy3070 shoulder kp/kd (30/1.5) instead of upstream defaults (240/5.0).",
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
    cmd_vel: tuple[float, float, float] | None,
    obs: dict[str, Any],
    scale: float,
    detailed: bool,
    arm_ctrl: ArmKeyboardController | None,
) -> str:
    parts = [f"[{mode_label}]"]
    if cmd_vel is not None and "x.vel" in obs:
        enabled = obs.get("base.enabled", 0.0) >= 0.5
        volt = obs.get("battery.volt", 0.0)
        parts.append(
            f"scl={int(round(scale * 100)):3d}% "
            f"cmd=({cmd_vel[0]:+.2f},{cmd_vel[1]:+.2f},{cmd_vel[2]:+.2f}) "
            f"meas=({obs['x.vel']:+.2f},{obs['y.vel']:+.2f},{obs['theta.vel']:+.2f}) "
            f"en={'ON' if enabled else 'OFF'} {volt:5.2f}V"
        )
        if detailed and "x.pos" in obs and "imu.az" in obs:
            parts.append(
                f"odom=({obs['x.pos']:+.2f},{obs['y.pos']:+.2f},{obs['theta.pos']:+.2f}) "
                f"az={obs['imu.az']:+.2f}"
            )
    if arm_ctrl is not None:
        key = arm_ctrl.active_key
        tgt = arm_ctrl.targets[key]
        meas = float(obs.get(key, 0.0))
        lg = float(obs.get("left_gripper.pos", 0.0))
        rg = float(obs.get("right_gripper.pos", 0.0))
        side_tag = "L" if arm_ctrl.active_side == "left" else "R"
        parts.append(
            f"arm={side_tag}:{arm_ctrl.active_motor} tgt={tgt:+5.1f} meas={meas:+5.1f} "
            f"grip=({lg:+5.1f},{rg:+5.1f})"
        )
    return " | ".join(parts)


def _step_robot(
    *,
    robot: Any,
    base_writable: bool,
    arms_writable: bool,
    cmd_vel: tuple[float, float, float] | None,
    arm_ctrl: ArmKeyboardController | None,
) -> dict[str, Any]:
    action: dict[str, float] = {}
    if base_writable and cmd_vel is not None:
        action["x.vel"] = cmd_vel[0]
        action["y.vel"] = cmd_vel[1]
        action["theta.vel"] = cmd_vel[2]
    if arms_writable and arm_ctrl is not None:
        action.update(arm_ctrl.current_action())
    if action:
        robot.send_action(action)
    return robot.get_observation()


def _run_with_terminal_input(
    *,
    robot: Any,
    mapper: KeyVelocityMapper,
    arm_ctrl: ArmKeyboardController | None,
    hz: float,
    base_enabled: bool,
    base_writable: bool,
    arms_writable: bool,
    mode_label: str,
    detailed: bool,
    duration_s: float | None,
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
            resync_arms = False
            if is_tty:
                while select.select([fd], [], [], 0.0)[0]:
                    ch = os.read(fd, 1).decode("utf-8", errors="ignore")
                    if not ch:
                        break
                    ev = mapper.on_key_pulse(ch, time.monotonic())
                    if ev in ("quit", "stop"):
                        action_event = ev
                        break
                    if ev is None and arm_ctrl is not None:
                        arm_ev = arm_ctrl.handle_key(ch)
                        if arm_ev == "arm_resync":
                            resync_arms = True

            if action_event == "quit":
                break
            if action_event == "stop":
                if base_writable:
                    receipt = robot.stop_base(timeout_s=0.6)
                    if receipt is not None:
                        sys.stdout.write(
                            f"\r\n[STOP] confirmed={receipt.stop_confirmed} reason={receipt.reason} "
                            f"flag_stop={receipt.flag_stop}\r\n"
                        )
                        sys.stdout.flush()
                resync_arms = True

            if resync_arms and arm_ctrl is not None:
                arm_ctrl.sync_from_observation(robot.get_observation())

            cmd_vel: tuple[float, float, float] | None = None
            if base_enabled:
                cmd_vel = (0.0, 0.0, 0.0) if not base_writable else mapper.current_velocity(time.monotonic())

            obs = _step_robot(
                robot=robot,
                base_writable=base_writable,
                arms_writable=arms_writable,
                cmd_vel=cmd_vel,
                arm_ctrl=arm_ctrl,
            )
            line = _format_hud(
                mode_label=mode_label,
                cmd_vel=cmd_vel,
                obs=obs,
                scale=mapper.speed_scale,
                detailed=detailed,
                arm_ctrl=arm_ctrl,
            )
            sys.stdout.write(f"\r{line:<135}")
            sys.stdout.flush()
            time.sleep(period_s)
    finally:
        if old_settings is not None:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
        sys.stdout.write("\r\n")
        sys.stdout.flush()


def _run_with_pynput_input(
    *,
    robot: Any,
    mapper: KeyVelocityMapper,
    arm_ctrl: ArmKeyboardController | None,
    hz: float,
    base_enabled: bool,
    base_writable: bool,
    arms_writable: bool,
    mode_label: str,
    detailed: bool,
    duration_s: float | None,
) -> None:
    from pynput import keyboard  # type: ignore[import-not-found]

    quit_event = threading.Event()
    stop_event = threading.Event()
    resync_event = threading.Event()
    lock = threading.Lock()

    def _key_name(key: Any) -> str:
        if key == keyboard.Key.space:
            return " "
        if key == keyboard.Key.esc:
            return "esc"
        if key == keyboard.Key.tab:
            return "tab"
        char = getattr(key, "char", None)
        return char if isinstance(char, str) else ""

    def on_press(key: Any) -> bool | None:
        name = _key_name(key)
        if not name:
            return None
        with lock:
            ev = mapper.on_key_down(name)
            if ev is None and arm_ctrl is not None:
                arm_ev = arm_ctrl.handle_key(name)
                if arm_ev == "arm_resync":
                    resync_event.set()
        if ev == "quit":
            quit_event.set()
            return False
        if ev == "stop":
            stop_event.set()
        return None

    def on_release(key: Any) -> None:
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
            if stop_event.is_set():
                stop_event.clear()
                if base_writable:
                    receipt = robot.stop_base(timeout_s=0.6)
                    if receipt is not None:
                        sys.stdout.write(
                            f"\r\n[STOP] confirmed={receipt.stop_confirmed} reason={receipt.reason} "
                            f"flag_stop={receipt.flag_stop}\r\n"
                        )
                        sys.stdout.flush()
                resync_event.set()

            if resync_event.is_set() and arm_ctrl is not None:
                resync_event.clear()
                obs_sync = robot.get_observation()
                with lock:
                    arm_ctrl.sync_from_observation(obs_sync)

            with lock:
                cmd_vel = (
                    None
                    if not base_enabled
                    else ((0.0, 0.0, 0.0) if not base_writable else mapper.current_velocity(now))
                )
                scale = mapper.speed_scale

            obs = _step_robot(
                robot=robot,
                base_writable=base_writable,
                arms_writable=arms_writable,
                cmd_vel=cmd_vel,
                arm_ctrl=arm_ctrl,
            )
            line = _format_hud(
                mode_label=mode_label,
                cmd_vel=cmd_vel,
                obs=obs,
                scale=scale,
                detailed=detailed,
                arm_ctrl=arm_ctrl,
            )
            sys.stdout.write(f"\r{line:<135}")
            sys.stdout.flush()
            time.sleep(period_s)
    finally:
        listener.stop()
        sys.stdout.write("\r\n")
        sys.stdout.flush()


def _build_robot(
    *,
    args: argparse.Namespace,
    enable_arms: bool,
    enable_base: bool,
    arms_read_only: bool,
    base_cfg: WheeltecBaseConfig,
) -> Any:
    kp = list(STATION_DY3070_POSITION_KP) if args.soft_gains else None
    kd = list(STATION_DY3070_POSITION_KD) if args.soft_gains else None

    left_kwargs: dict[str, Any] = {
        "port": args.left_can,
        "side": "left",
        "use_can_fd": False,
        "max_relative_target": args.max_relative_target,
    }
    right_kwargs: dict[str, Any] = {
        "port": args.right_can,
        "side": "right",
        "use_can_fd": False,
        "max_relative_target": args.max_relative_target,
    }
    if kp is not None and kd is not None:
        left_kwargs["position_kp"] = kp
        left_kwargs["position_kd"] = kd
        right_kwargs["position_kp"] = list(kp)
        right_kwargs["position_kd"] = list(kd)

    left_cfg = OpenArmArmConfig(**left_kwargs)
    right_cfg = OpenArmArmConfig(**right_kwargs)

    try:
        from .config_openarm_wheeltec import OpenArmWheeltecConfig
        from .openarm_wheeltec import OpenArmWheeltec
    except ImportError:
        arms = (
            BiOpenArmAdapter(
                left_cfg,
                right_cfg,
                robot_id=args.robot_id,
                invert_left_gripper=args.invert_left_gripper,
                read_only=arms_read_only,
                simulate=args.simulate,
            )
            if enable_arms
            else None
        )
        base = WheeltecOmniBase(base_cfg) if enable_base else None
        return _StandaloneCombinedRobot(arms, base)

    robot_cfg = OpenArmWheeltecConfig(
        id=args.robot_id,
        enable_arms=enable_arms,
        enable_base=enable_base,
        arms_read_only=arms_read_only,
        simulate=args.simulate,
        invert_left_gripper=args.invert_left_gripper,
        left_arm_config=left_cfg,
        right_arm_config=right_cfg,
        base_config=base_cfg,
    )
    return OpenArmWheeltec(robot_cfg)


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.linear_speed > args.max_linear:
        parser.error(f"--linear-speed ({args.linear_speed}) exceeds --max-linear ({args.max_linear})")
    if args.angular_speed > args.max_angular:
        parser.error(
            f"--angular-speed ({args.angular_speed}) exceeds --max-angular ({args.max_angular})"
        )

    enable_base = not args.arms_only
    enable_arms = args.with_arms or args.arms_only or args.arms_read_only
    arms_read_only = args.read_only or args.arms_read_only
    base_writable = enable_base and not args.read_only
    arms_writable = enable_arms and not arms_read_only

    base_cfg = WheeltecBaseConfig(
        port=args.port,
        baudrate=args.baudrate,
        simulate=args.simulate,
        read_only=args.read_only,
        max_vx_ms=args.max_linear,
        max_vy_ms=args.max_linear,
        max_vz_rads=args.max_angular,
        watchdog_timeout_s=args.watchdog_timeout,
        include_status=True,
        include_imu=args.detailed_obs,
        include_odom=args.detailed_obs,
    )

    mapper = KeyVelocityMapper(
        linear_speed_ms=args.linear_speed,
        angular_speed_rads=args.angular_speed,
        key_hold_s=args.key_hold,
    )
    arm_ctrl = (
        ArmKeyboardController(
            joint_step_deg=args.arm_step_deg,
            gripper_step_deg=args.gripper_step_deg,
        )
        if enable_arms
        else None
    )
    backend = _select_input_backend(args.input)

    mode_parts = ["SIM" if args.simulate else "LIVE"]
    if enable_base:
        mode_parts.append("BASE-RO" if args.read_only else "BASE")
    if enable_arms:
        mode_parts.append("ARMS-RO" if arms_read_only else "ARMS")
    mode_label = "+".join(mode_parts)

    robot = _build_robot(
        args=args,
        enable_arms=enable_arms,
        enable_base=enable_base,
        arms_read_only=arms_read_only,
        base_cfg=base_cfg,
    )

    print(
        f"openarm-wheeltec keyboard teleop [{mode_label}] input={backend} "
        f"base={'off' if not enable_base else ('<simulator>' if args.simulate else args.port)} "
        f"arms={'off' if not enable_arms else f'{args.left_can}/{args.right_can}'}"
    )
    if enable_base:
        print(
            f"Base limits: linear<={args.max_linear:.2f} m/s (100%={args.linear_speed:.2f}), "
            f"angular<={args.max_angular:.2f} rad/s (100%={args.angular_speed:.2f}), "
            f"watchdog={args.watchdog_timeout:.2f}s"
        )
    if enable_arms:
        print(
            f"Arm settings: step={args.arm_step_deg:.1f} deg, gripper_step={args.gripper_step_deg:.1f} deg, "
            f"max_relative_target={args.max_relative_target:.1f} deg, "
            f"invert_left_gripper={args.invert_left_gripper}, soft_gains={args.soft_gains}"
        )
    print(HELP_BANNER)

    robot.connect(calibrate=False)
    try:
        # Sync arm targets to current measured angles before sending any command (prevents jump).
        if arm_ctrl is not None:
            arm_ctrl.sync_from_observation(robot.get_observation())

        runner = _run_with_pynput_input if backend == "pynput" else _run_with_terminal_input
        runner(
            robot=robot,
            mapper=mapper,
            arm_ctrl=arm_ctrl,
            hz=args.hz,
            base_enabled=enable_base,
            base_writable=base_writable,
            arms_writable=arms_writable,
            mode_label=mode_label,
            detailed=args.detailed_obs,
            duration_s=args.duration,
        )
    except KeyboardInterrupt:
        pass
    finally:
        receipt = robot.stop_base(timeout_s=0.8) if base_writable else None
        robot.disconnect()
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
