"""Drive a trained Go2 policy with a gamepad and watch it in the MuJoCo viewer.

Purpose: verify on the PC that a checkpoint actually walks forward and turns,
using the same observation/action interface the deployment uses.

Only a gamepad is accepted.  The process refuses to start when no gamepad is
connected, and there is no keyboard fallback.

Command routing: ``ManagerBasedRlEnv.step`` calls ``command_manager.compute()``
at the end of each step, and ``UniformVelocityCommand`` only overwrites the
command when it resamples or when a heading/standing mask is set.  This script
freezes resampling, clears those masks, and writes the gamepad command into
``vel_command_b`` before every policy call, so the policy always sees the stick.

Typical use::

  python scripts/play_gamepad.py Unitree-Go2-DreamWaQ-Rough-AdaBoot \\
      --checkpoint-file logs/rsl_rl/go2_dreamwaq/<run>/model_<iter>.pt

Axis mapping defaults follow the reference ``gamepad.py`` (left stick Y for
forward, right stick X for yaw).  Run with ``--list-axes`` to print live axis
values if your pad is mapped differently.
"""

from __future__ import annotations

# Run directly from a checkout, including after moving the whole directory.
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


import os
import select
import struct
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import torch
import tyro

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from go2_dreamwaq.registry import list_tasks, load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends
from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer


# ---------------------------------------------------------------------------
# Gamepad backends.
# ---------------------------------------------------------------------------


class GamepadError(RuntimeError):
  """Raised when no usable gamepad is available."""


class _PygameGamepad:
  """Gamepad via pygame/SDL (needs ``pip install pygame``)."""

  def __init__(self, index: int) -> None:
    import pygame

    self._pygame = pygame
    pygame.init()
    pygame.joystick.init()
    if pygame.joystick.get_count() <= index:
      pygame.quit()
      raise GamepadError("pygame found no gamepad")
    self._js = pygame.joystick.Joystick(index)
    self._js.init()
    self.name = self._js.get_name()
    self._axes = [0.0] * self._js.get_numaxes()

  def poll(self) -> list[float]:
    self._pygame.event.pump()
    for event in self._pygame.event.get():
      if event.type == self._pygame.JOYAXISMOTION:
        self._axes[event.axis] = event.value
    return list(self._axes)

  def close(self) -> None:
    self._pygame.quit()


class _RawJsGamepad:
  """Gamepad via the Linux joystick API (``/dev/input/js*``, no dependencies)."""

  _EVENT = struct.Struct("IhBB")
  _AXIS = 0x02
  _INIT = 0x80

  def __init__(self, device: str) -> None:
    self._fd = os.open(device, os.O_RDONLY | os.O_NONBLOCK)
    self.name = device
    self._axes = [0.0] * 8
    self.poll()

  def poll(self) -> list[float]:
    while select.select([self._fd], [], [], 0)[0]:
      try:
        buf = os.read(self._fd, self._EVENT.size * 64)
      except BlockingIOError:
        break
      if not buf:
        break
      for offset in range(0, len(buf) - self._EVENT.size + 1, self._EVENT.size):
        _, value, kind, number = self._EVENT.unpack_from(buf, offset)
        if kind & self._AXIS and number < len(self._axes):
          self._axes[number] = max(-1.0, value / 32767.0)
    return list(self._axes)

  def close(self) -> None:
    os.close(self._fd)


def open_gamepad(index: int = 0) -> _PygameGamepad | _RawJsGamepad:
  """Open a gamepad or raise ``GamepadError`` with an actionable message."""
  try:
    return _PygameGamepad(index)
  except ImportError:
    pygame_problem = "pygame is not installed"
  except GamepadError as exc:
    pygame_problem = str(exc)

  devices = sorted(Path("/dev/input").glob("js*"))
  if devices:
    return _RawJsGamepad(str(devices[0]))

  raise GamepadError(
    f"no gamepad detected ({pygame_problem}, and no /dev/input/js* device).\n"
    "Connect the gamepad first, then rerun. On Linux you can also run "
    "`sudo modprobe joydev`, or install pygame with "
    "`pip install pygame`."
  )


class _ScriptedGamepad:
  """Dev-only stand-in used to check the wiring without hardware."""

  name = "scripted-selftest"

  def __init__(self) -> None:
    self._t0 = time.time()

  def poll(self) -> list[float]:
    # Axes are expressed in the same slots the real pad uses: 1 = forward,
    # 2 = turn.  Profile: forward, left turn, right turn, stop.
    t = time.time() - self._t0
    axes = [0.0] * 8
    if t < 3.0:
      axes[1] = -1.0  # Stick forward is negative Y.
    elif t < 5.0:
      axes[2] = 1.0  # Turn left.
    elif t < 7.0:
      axes[2] = -1.0  # Turn right.
    return axes

  def close(self) -> None:
    return None


# ---------------------------------------------------------------------------
# Command bridge.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GamepadConfig:
  checkpoint_file: str | None = None
  """Checkpoint to load.  Defaults to the newest ``model_*.pt`` for the task."""

  num_envs: int = 1
  """How many parallel robots to show.  All of them follow the same stick."""

  device: str | None = None
  viewer: Literal["auto", "native", "viser"] = "auto"

  axis_forward: int = 1
  axis_turn: int = 3
  axis_strafe: int = 0
  """Axis index for lateral velocity; ``-1`` disables it."""

  invert_forward: bool = False
  invert_turn: bool = False

  deadzone: float = 0.15
  smoothing: float = 0.35
  """Low-pass factor per control step.  1.0 disables smoothing."""

  max_forward: float = 1.0
  max_backward: float = 0.5
  max_strafe: float = 0.5
  max_yaw: float = 1.0
  """Defaults match deploy/robots/go2/config/policy/velocity/v0/params/deploy.yaml."""

  no_terminations: bool = False
  """Keep running after a fall instead of resetting the episode."""

  max_steps: int | None = None
  """Stop after N control steps (headless runs)."""

  headless: bool = False
  """No viewer; useful for checking that commands reach the policy."""

  list_axes: bool = False
  """Print live axis values and exit; use this to find your axis numbers."""

  _selftest: tyro.conf.Suppress[bool] = False


def _apply_deadzone(value: float, deadzone: float) -> float:
  if abs(value) <= deadzone:
    return 0.0
  return (value - deadzone * (1.0 if value > 0 else -1.0)) / (1.0 - deadzone)


class GamepadCommandBridge:
  """Writes the gamepad stick into the environment's ``twist`` command."""

  def __init__(self, env: ManagerBasedRlEnv, pad, cfg: GamepadConfig) -> None:
    self._term = env.command_manager.get_term("twist")
    self._pad = pad
    self._cfg = cfg
    self._device = env.device
    self._command = torch.zeros(1, 3, device=self._device)

    # Freeze the velocity curriculum and the play-mode steering helpers: the
    # stick is the only source of commands from here on.
    term_cfg = self._term.cfg
    term_cfg.heading_command = False
    term_cfg.rel_standing_envs = 0.0
    term_cfg.rel_heading_envs = 0.0
    term_cfg.resampling_time_range = (1e9, 1e9)
    term_cfg.ranges.lin_vel_x = (-cfg.max_backward, cfg.max_forward)
    term_cfg.ranges.lin_vel_y = (-cfg.max_strafe, cfg.max_strafe)
    term_cfg.ranges.ang_vel_z = (-cfg.max_yaw, cfg.max_yaw)
    self._term.is_heading_env[:] = False
    self._term.is_standing_env[:] = False
    self._term.time_left[:] = 1e9

    # Episode resets resample the command; make them keep the stick instead.
    def _resample(env_ids) -> None:
      del env_ids
      self._write()

    self._term._resample_command = _resample  # type: ignore[method-assign]
    self._write()

  @property
  def command(self) -> torch.Tensor:
    return self._command[0]

  def update(self) -> None:
    axes = self._pad.poll()
    cfg = self._cfg

    forward = axes[cfg.axis_forward] if cfg.axis_forward >= 0 else 0.0
    if cfg.invert_forward:
      forward = -forward
    forward = _apply_deadzone(-forward, cfg.deadzone)  # Stick forward = negative Y.

    yaw = axes[cfg.axis_turn] if cfg.axis_turn >= 0 else 0.0
    if cfg.invert_turn:
      yaw = -yaw
    yaw = _apply_deadzone(-yaw, cfg.deadzone)

    strafe = axes[cfg.axis_strafe] if cfg.axis_strafe >= 0 else 0.0
    strafe = _apply_deadzone(-strafe, cfg.deadzone)

    limit = cfg.max_forward if forward >= 0 else cfg.max_backward
    target = torch.tensor(
      [
        forward * limit,
        strafe * cfg.max_strafe,
        yaw * cfg.max_yaw,
      ],
      device=self._device,
    )
    alpha = min(max(cfg.smoothing, 0.0), 1.0)
    self._command[0] = (1.0 - alpha) * self._command[0] + alpha * target
    self._write()

  def _write(self) -> None:
    self._term.vel_command_b[:] = self._command


class GamepadPolicy:
  """Policy wrapper: read the stick, then call the trained policy."""

  def __init__(
    self,
    policy,
    bridge: GamepadCommandBridge,
    env: ManagerBasedRlEnv,
    report_interval_s: float = 1.0,
  ) -> None:
    self._policy = policy
    self._bridge = bridge
    self._robot = env.scene["robot"]
    self._report_interval = report_interval_s
    self._last_report = 0.0

  @property
  def output_std(self):
    return getattr(self._policy, "output_std", None)

  def __call__(self, obs):
    self._bridge.update()
    with torch.no_grad():
      actions = self._policy(obs)
    self._report()
    return actions

  def _report(self) -> None:
    now = time.time()
    if now - self._last_report < self._report_interval:
      return
    self._last_report = now
    cmd = self._bridge.command
    lin = self._robot.data.root_link_lin_vel_b[0]
    ang = self._robot.data.root_link_ang_vel_b[0]
    print(
      f"[cmd] vx={cmd[0]:+.2f} vy={cmd[1]:+.2f} wz={cmd[2]:+.2f}  |  "
      f"[measured] vx={lin[0]:+.2f} vy={lin[1]:+.2f} wz={ang[2]:+.2f}"
    )


# ---------------------------------------------------------------------------
# Entry points.
# ---------------------------------------------------------------------------


def _resolve_checkpoint(task_id: str, cfg: GamepadConfig) -> Path:
  if cfg.checkpoint_file is not None:
    path = Path(cfg.checkpoint_file)
    if not path.exists():
      raise FileNotFoundError(f"checkpoint not found: {path}")
    return path
  exp = load_rl_cfg(task_id).experiment_name
  candidates = sorted((Path("logs") / "rsl_rl" / exp).glob("*/model_*.pt"))
  if not candidates:
    raise FileNotFoundError(
      f"no checkpoint under logs/rsl_rl/{exp}/; pass --checkpoint-file"
    )
  return candidates[-1]


def _ensure_tasks_registered() -> None:
  """Populate the task registry when called outside ``main()``."""
  from go2_dreamwaq.registry import register_tasks
  register_tasks()  # noqa: F401


def run_gamepad_play(task_id: str, cfg: GamepadConfig) -> None:
  _ensure_tasks_registered()
  configure_torch_backends()
  device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

  # Refuse to start without a gamepad unless the wiring self-test is used.
  if cfg._selftest:
    pad = _ScriptedGamepad()
  else:
    pad = open_gamepad()
  print(f"[INFO] Gamepad: {pad.name}")

  if cfg.list_axes:
    print("Move each stick; Ctrl-C to exit. Axis values are printed in place.")
    try:
      while True:
        print("\r" + "  ".join(f"a{i}={v:+.2f}" for i, v in enumerate(pad.poll())), end="")
        time.sleep(0.05)
    except KeyboardInterrupt:
      pass
    finally:
      pad.close()
    return

  env_cfg = load_env_cfg(task_id, play=True)
  agent_cfg = load_rl_cfg(task_id)
  if cfg.no_terminations:
    env_cfg.terminations = {}
    print("[INFO] Terminations disabled")
  env_cfg.scene.num_envs = cfg.num_envs

  if "twist" not in env_cfg.commands:
    raise ValueError(f"task {task_id} has no 'twist' command to drive")

  checkpoint = _resolve_checkpoint(task_id, cfg)
  print(f"[INFO] Checkpoint: {checkpoint}")

  env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

  runner_cls = load_runner_cls(task_id)
  runner = runner_cls(env, asdict(agent_cfg), str(checkpoint.parent), device)
  runner.load(str(checkpoint), load_cfg={"actor": True}, strict=True, map_location=device)
  policy = runner.get_inference_policy(device=device)

  bridge = GamepadCommandBridge(env.unwrapped, pad, cfg)
  driven_policy = GamepadPolicy(policy, bridge, env.unwrapped)

  print("[INFO] Controls: left stick forward/back, right stick turn. Ctrl-C to quit.")

  try:
    if cfg.headless:
      obs = env.get_observations()
      step = 0
      while cfg.max_steps is None or step < cfg.max_steps:
        actions = driven_policy(obs)
        obs, _, _, _ = env.step(actions)
        step += 1
      print(f"[INFO] finished {step} steps")
    else:
      viewer = cfg.viewer
      if viewer == "auto":
        viewer = "native" if os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY") else "viser"
      if viewer == "native":
        NativeMujocoViewer(env, driven_policy).run()
      else:
        ViserPlayViewer(env, driven_policy).run()
  finally:
    pad.close()
    env.close()


def main() -> None:
  from go2_dreamwaq.registry import register_tasks
  register_tasks()  # noqa: F401

  all_tasks = list_tasks()
  chosen_task, remaining_args = tyro.cli(
    tyro.extras.literal_type_from_choices(all_tasks),
    add_help=False,
    return_unknown_args=True,
  )
  cfg = tyro.cli(
    GamepadConfig,
    args=remaining_args,
    prog=sys.argv[0] + f" {chosen_task}",
  )
  try:
    run_gamepad_play(chosen_task, cfg)
  except GamepadError as exc:
    print(f"\n[ERROR] {exc}\n")
    sys.exit(1)


if __name__ == "__main__":
  main()
