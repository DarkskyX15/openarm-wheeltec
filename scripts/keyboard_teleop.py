#!/usr/bin/env python3
"""External config-driven keyboard teleop test script for OpenArm + WHEELTEC C50C.

Lives outside ``src/lerobot_robot_openarm_wheeltec/`` so the installable LeRobot
plugin stays pure and hardware/station parameters are never silently defaulted
inside a test script. Requires an explicit ``--config <station.yaml>`` file.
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
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any

import yaml

# Allow direct execution from repository root even before editable install.
_REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if _REPO_SRC.is_dir() and str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))

from lerobot_robot_openarm_wheeltec.arms import (  # noqa: E402
    OPENARM_MOTOR_NAMES,
    BiOpenArmAdapter,
    OpenArmArmConfig,
    default_joint_limits_for_side,
)
from lerobot_robot_openarm_wheeltec.base import (  # noqa: E402
    StopReceipt,
    WheeltecBaseConfig,
    WheeltecOmniBase,
)

HELP_BANNER = """\
Base Controls:
  W / S   : forward / backward  (+/- x.vel)
  A / D   : strafe left / right (+/- y.vel)
  Q / E   : rotate CCW / CW     (+/- theta.vel)
  [ / ]   : decrease / increase base speed scale (20% .. 100%)

Bimanual Arm Controls (active when enable_arms=true and arms_read_only=false):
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

_ALLOWED_TOP_KEYS = {"robot", "teleop"}
_ALLOWED_ROBOT_KEYS = {
    "type",
    "id",
    "enable_arms",
    "enable_base",
    "simulate",
    "arms_read_only",
    "invert_left_gripper",
    "left_arm_config",
    "right_arm_config",
    "base_config",
}
_ALLOWED_ARM_KEYS = {f.name for f in fields(OpenArmArmConfig)} - {"cameras"}
_ALLOWED_BASE_KEYS = {f.name for f in fields(WheeltecBaseConfig)}
_ALLOWED_TELEOP_KEYS = {
    "linear_speed_ms",
    "angular_speed_rads",
    "arm_step_deg",
    "gripper_step_deg",
    "key_hold_s",
    "hz",
}


@dataclass(frozen=True)
class TeleopSettings:
    """Keyboard teleop pacing and increment settings loaded from YAML."""

    linear_speed_ms: float = 0.10
    angular_speed_rads: float = 0.25
    arm_step_deg: float = 2.0
    gripper_step_deg: float = 5.0
    key_hold_s: float = 0.22
    hz: float = 20.0

    def __post_init__(self) -> None:
        for name in (
            "linear_speed_ms",
            "angular_speed_rads",
            "arm_step_deg",
            "gripper_step_deg",
            "key_hold_s",
            "hz",
        ):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"teleop.{name} must be strictly positive")


@dataclass(frozen=True)
class LoadedStationConfig:
    """Validated station configuration parsed strictly from a YAML config file."""

    robot_id: str | None
    enable_arms: bool
    enable_base: bool
    simulate: bool
    arms_read_only: bool
    invert_left_gripper: bool
    left_arm_config: OpenArmArmConfig
    right_arm_config: OpenArmArmConfig
    base_config: WheeltecBaseConfig
    teleop: TeleopSettings


def _require_mapping(obj: Any, label: str) -> dict[str, Any]:
    if not isinstance(obj, dict):
        raise ValueError(f"Config section '{label}' must be a YAML mapping")
    return obj


def _reject_unknown_keys(mapping: dict[str, Any], allowed: set[str], label: str) -> None:
    unknown = sorted(set(mapping) - allowed)
    if unknown:
        raise ValueError(f"Unknown key(s) in '{label}': {unknown}")


def _parse_arm_config(raw: Any, label: str) -> OpenArmArmConfig:
    data = _require_mapping(raw, label)
    _reject_unknown_keys(data, _ALLOWED_ARM_KEYS, label)
    if "port" not in data:
        raise ValueError(f"Missing required key '{label}.port'")
    kwargs = dict(data)
    if "joint_limits" in kwargs and kwargs["joint_limits"] is not None:
        kwargs["joint_limits"] = {
            str(k): (float(v[0]), float(v[1])) for k, v in kwargs["joint_limits"].items()
        }
    return OpenArmArmConfig(**kwargs)


def _parse_base_config(raw: Any) -> WheeltecBaseConfig:
    data = _require_mapping(raw, "robot.base_config")
    _reject_unknown_keys(data, _ALLOWED_BASE_KEYS, "robot.base_config")
    if "port" not in data:
        raise ValueError("Missing required key 'robot.base_config.port'")
    return WheeltecBaseConfig(**data)


def load_station_config(config_path: str | Path) -> LoadedStationConfig:
    """Load and strictly validate a station YAML config file (fail-closed on unknown keys)."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Station config file not found: {path}")

    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    top = _require_mapping(raw, "root")
    _reject_unknown_keys(top, _ALLOWED_TOP_KEYS, "root")
    if "robot" not in top:
        raise ValueError("Missing required top-level 'robot' section in config")

    robot = _require_mapping(top["robot"], "robot")
    _reject_unknown_keys(robot, _ALLOWED_ROBOT_KEYS, "robot")

    robot_type = robot.get("type")
    if robot_type != "openarm_wheeltec":
        raise ValueError(f"Expected robot.type='openarm_wheeltec', got {robot_type!r}")

    enable_arms = bool(robot.get("enable_arms", True))
    enable_base = bool(robot.get("enable_base", True))
    if not enable_arms and not enable_base:
        raise ValueError("At least one of robot.enable_arms or robot.enable_base must be true")

    if enable_arms:
        if "left_arm_config" not in robot or "right_arm_config" not in robot:
            raise ValueError(
                "robot.left_arm_config and robot.right_arm_config are required when enable_arms=true"
            )
        left_arm_cfg = _parse_arm_config(robot["left_arm_config"], "robot.left_arm_config")
        right_arm_cfg = _parse_arm_config(robot["right_arm_config"], "robot.right_arm_config")
    else:
        left_arm_cfg = (
            _parse_arm_config(robot["left_arm_config"], "robot.left_arm_config")
            if "left_arm_config" in robot
            else OpenArmArmConfig(port="can0", side="left", use_can_fd=False)
        )
        right_arm_cfg = (
            _parse_arm_config(robot["right_arm_config"], "robot.right_arm_config")
            if "right_arm_config" in robot
            else OpenArmArmConfig(port="can1", side="right", use_can_fd=False)
        )

    if enable_base:
        if "base_config" not in robot:
            raise ValueError("robot.base_config is required when enable_base=true")
        base_cfg = _parse_base_config(robot["base_config"])
    else:
        base_cfg = (
            _parse_base_config(robot["base_config"])
            if "base_config" in robot
            else WheeltecBaseConfig()
        )

    teleop_raw = top.get("teleop", {})
    teleop_map = _require_mapping(teleop_raw, "teleop")
    _reject_unknown_keys(teleop_map, _ALLOWED_TELEOP_KEYS, "teleop")
    teleop = TeleopSettings(**teleop_map)

    if enable_base:
        if teleop.linear_speed_ms > min(base_cfg.max_vx_ms, base_cfg.max_vy_ms):
            raise ValueError(
                f"teleop.linear_speed_ms ({teleop.linear_speed_ms}) exceeds "
                f"base_config limits (max_vx_ms={base_cfg.max_vx_ms}, max_vy_ms={base_cfg.max_vy_ms})"
            )
        if teleop.angular_speed_rads > base_cfg.max_vz_rads:
            raise ValueError(
                f"teleop.angular_speed_rads ({teleop.angular_speed_rads}) exceeds "
                f"base_config.max_vz_rads ({base_cfg.max_vz_rads})"
            )

    return LoadedStationConfig(
        robot_id=robot.get("id"),
        enable_arms=enable_arms,
        enable_base=enable_base,
        simulate=bool(robot.get("simulate", False)),
        arms_read_only=bool(robot.get("arms_read_only", False)),
        invert_left_gripper=bool(robot.get("invert_left_gripper", False)),
        left_arm_config=left_arm_cfg,
        right_arm_config=right_arm_cfg,
        base_config=base_cfg,
        teleop=teleop,
    )


@dataclass
class KeyVelocityMapper:
    """Maps active keys to bounded ``(x.vel, y.vel, theta.vel)`` commands."""

    linear_speed_ms: float = 0.10
    angular_speed_rads: float = 0.25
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
    """Incremental joint-space keyboard controller for bimanual OpenArm follower arms."""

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
        prog="scripts/keyboard_teleop.py",
        description="Config-driven keyboard teleop test script for OpenArm + WHEELTEC C50C.",
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to station YAML config file (required, e.g. configs/station_dy3070.example.yaml).",
    )
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="Override robot.simulate=true for offline simulation using the station config.",
    )
    parser.add_argument(
        "--read-only",
        action="store_true",
        help="Override both base and arms to read-only passive observation mode.",
    )
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument(
        "--base-only",
        action="store_true",
        help="Override enable_arms=false, enable_base=true.",
    )
    subset.add_argument(
        "--arms-only",
        action="store_true",
        help="Override enable_base=false, enable_arms=true.",
    )
    subset.add_argument(
        "--arms-read-only",
        action="store_true",
        help="Override arms_read_only=true while keeping base per config.",
    )
    parser.add_argument(
        "--detailed-obs",
        action="store_true",
        help="Include IMU and host-integrated odometry in the live HUD.",
    )
    parser.add_argument(
        "--input",
        choices=("auto", "terminal", "pynput"),
        default="auto",
        help="Keyboard input backend (default: auto; uses terminal over SSH).",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Optional finite run duration in seconds (for automated smoke tests).",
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
                cmd_vel = (
                    (0.0, 0.0, 0.0)
                    if not base_writable
                    else mapper.current_velocity(time.monotonic())
                )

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
    station: LoadedStationConfig,
    enable_arms: bool,
    enable_base: bool,
    simulate: bool,
    arms_read_only: bool,
    base_cfg: WheeltecBaseConfig,
) -> Any:
    try:
        from lerobot_robot_openarm_wheeltec.config_openarm_wheeltec import OpenArmWheeltecConfig
        from lerobot_robot_openarm_wheeltec.openarm_wheeltec import OpenArmWheeltec
    except ImportError:
        arms = (
            BiOpenArmAdapter(
                station.left_arm_config,
                station.right_arm_config,
                robot_id=station.robot_id,
                invert_left_gripper=station.invert_left_gripper,
                read_only=arms_read_only,
                simulate=simulate,
            )
            if enable_arms
            else None
        )
        base = WheeltecOmniBase(base_cfg) if enable_base else None
        return _StandaloneCombinedRobot(arms, base)

    robot_cfg = OpenArmWheeltecConfig(
        id=station.robot_id,
        enable_arms=enable_arms,
        enable_base=enable_base,
        arms_read_only=arms_read_only,
        simulate=simulate,
        invert_left_gripper=station.invert_left_gripper,
        left_arm_config=station.left_arm_config,
        right_arm_config=station.right_arm_config,
        base_config=base_cfg,
    )
    return OpenArmWheeltec(robot_cfg)


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    station = load_station_config(args.config)

    enable_arms = station.enable_arms
    enable_base = station.enable_base
    if args.base_only:
        enable_arms = False
        enable_base = True
    elif args.arms_only:
        enable_arms = True
        enable_base = False

    simulate = station.simulate or args.simulate
    arms_read_only = station.arms_read_only or args.read_only or args.arms_read_only
    base_read_only = station.base_config.read_only or args.read_only
    detailed = args.detailed_obs or station.base_config.want_imu or station.base_config.want_odom

    base_cfg = replace(
        station.base_config,
        simulate=simulate,
        read_only=base_read_only,
        include_status=True,  # Always display battery & enabled status in teleop HUD.
        include_imu=station.base_config.want_imu or args.detailed_obs,
        include_odom=station.base_config.want_odom or args.detailed_obs,
    )

    base_writable = enable_base and not base_read_only
    arms_writable = enable_arms and not arms_read_only

    mapper = KeyVelocityMapper(
        linear_speed_ms=station.teleop.linear_speed_ms,
        angular_speed_rads=station.teleop.angular_speed_rads,
        key_hold_s=station.teleop.key_hold_s,
    )
    arm_ctrl = (
        ArmKeyboardController(
            joint_step_deg=station.teleop.arm_step_deg,
            gripper_step_deg=station.teleop.gripper_step_deg,
            left_limits=station.left_arm_config.resolved_joint_limits(),
            right_limits=station.right_arm_config.resolved_joint_limits(),
        )
        if enable_arms
        else None
    )
    backend = _select_input_backend(args.input)

    mode_parts = ["SIM" if simulate else "LIVE"]
    if enable_base:
        mode_parts.append("BASE-RO" if base_read_only else "BASE")
    if enable_arms:
        mode_parts.append("ARMS-RO" if arms_read_only else "ARMS")
    mode_label = "+".join(mode_parts)

    robot = _build_robot(
        station=station,
        enable_arms=enable_arms,
        enable_base=enable_base,
        simulate=simulate,
        arms_read_only=arms_read_only,
        base_cfg=base_cfg,
    )

    print(
        f"openarm-wheeltec keyboard teleop [{mode_label}] config={args.config} input={backend} "
        f"base={'off' if not enable_base else ('<simulator>' if simulate else base_cfg.port)} "
        f"arms={'off' if not enable_arms else f'{station.left_arm_config.port}/{station.right_arm_config.port}'}"
    )
    if enable_base:
        print(
            f"Base limits: max_vx={base_cfg.max_vx_ms:.2f}, max_vy={base_cfg.max_vy_ms:.2f} m/s "
            f"(100%={station.teleop.linear_speed_ms:.2f}), max_vz={base_cfg.max_vz_rads:.2f} rad/s "
            f"(100%={station.teleop.angular_speed_rads:.2f}), watchdog={base_cfg.watchdog_timeout_s:.2f}s"
        )
    if enable_arms:
        print(
            f"Arm settings: id={station.robot_id}, step={station.teleop.arm_step_deg:.1f} deg, "
            f"gripper_step={station.teleop.gripper_step_deg:.1f} deg, "
            f"invert_left_gripper={station.invert_left_gripper}"
        )
    print(HELP_BANNER)

    robot.connect(calibrate=False)
    try:
        if arm_ctrl is not None:
            arm_ctrl.sync_from_observation(robot.get_observation())

        runner = _run_with_pynput_input if backend == "pynput" else _run_with_terminal_input
        runner(
            robot=robot,
            mapper=mapper,
            arm_ctrl=arm_ctrl,
            hz=station.teleop.hz,
            base_enabled=enable_base,
            base_writable=base_writable,
            arms_writable=arms_writable,
            mode_label=mode_label,
            detailed=detailed,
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
