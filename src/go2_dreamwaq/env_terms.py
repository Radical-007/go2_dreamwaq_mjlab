"""External-force windows, privileged disturbance observation and contact termination.

The observation reads the exact wrench written by the force event. Reward
formulas live in rewards.py; network and algorithm code live in rl/.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.envs import mdp as envs_mdp
from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


_DEFAULT_ASSET_CFG = SceneEntityCfg("robot", body_names=("base_link",))


def external_disturbance(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Return the base-link external force in the base frame.

  MuJoCo stores applied external wrenches in the world frame.  DreamWaQ's
  privileged disturbance vector is expressed in the robot frame, so rotate the
  force with the current root orientation.  The wrench is the exact buffer that
  ``apply_external_force_torque_window`` writes, so ``d_t`` is zero whenever no
  disturbance window is active.
  """

  asset: Entity = env.scene[asset_cfg.name]
  body_ids = asset_cfg.body_ids
  if body_ids is None:
    raise ValueError("external_disturbance requires one configured body")

  wrench_w = asset.data.body_external_wrench[:, body_ids, :]
  if wrench_w.ndim != 3 or wrench_w.shape[1] != 1:
    raise ValueError(
      "external_disturbance expects exactly one body, "
      f"got wrench shape {tuple(wrench_w.shape)}"
    )

  force_w = wrench_w[:, 0, :3]
  return quat_apply_inverse(asset.data.root_link_quat_w, force_w)


class apply_external_force_torque_window:
  """Apply a base-link force for a sampled window, then zero it.

  ``mjlab.envs.mdp.apply_external_force_torque`` writes a persistent wrench:
  whatever it writes stays in ``xfrc_applied`` until another call.  DreamWaQ
  needs ``d_t`` to be non-zero only while a disturbance actually acts, so this
  term reuses ``apply_external_force_torque`` for the write itself and adds an
  on/off schedule on top of it:

  1. Cooldown: no force, timer sampled from ``cooldown_s``.
  2. Active: one force sample written to ``base_link``, held for a duration
     sampled from ``duration_s``.
  3. Expiry: the wrench is zeroed and the cooldown restarts.

  The wrench is also zeroed on episode reset, so a new episode never inherits
  the previous episode's ``d_t``.  After a reset the cooldown is resampled from
  ``[0, cooldown_s[1]]`` rather than from the full range: early training
  episodes last a second or two, and a full-length cooldown on every reset
  would starve the disturbance entirely.  Use with ``mode="step"``.
  """

  def __init__(self, cfg, env: ManagerBasedRlEnv) -> None:
    asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
    if not isinstance(asset_cfg.body_ids, list) or len(asset_cfg.body_ids) != 1:
      raise ValueError(
        "apply_external_force_torque_window requires exactly one body, "
        f"got body_ids={asset_cfg.body_ids!r}"
      )
    self._asset: Entity = env.scene[asset_cfg.name]
    self._asset_cfg = asset_cfg
    self._num_envs = env.num_envs
    self._device = env.device
    self._step_dt = env.step_dt
    self._cooldown_s: tuple[float, float] = cfg.params["cooldown_s"]

    self._time_remaining = torch.zeros(self._num_envs, device=self._device)
    self._cooldown_remaining = self._sample_cooldown(self._num_envs)
    self._active = torch.zeros(self._num_envs, device=self._device, dtype=torch.bool)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    force_range: tuple[float, float],
    torque_range: tuple[float, float],
    duration_s: tuple[float, float],
    cooldown_s: tuple[float, float],
    asset_cfg: SceneEntityCfg,
  ) -> None:
    del env_ids, cooldown_s  # Step events tick all environments; range cached at init.
    dt = self._step_dt

    # Expire finished windows and zero their wrench before the observation is read.
    self._time_remaining[self._active] -= dt
    expired = self._active & (self._time_remaining <= 0.0)
    if expired.any():
      expired_ids = expired.nonzero(as_tuple=False).squeeze(-1)
      self._clear(expired_ids)
      self._active[expired_ids] = False
      self._time_remaining[expired_ids] = 0.0
      self._cooldown_remaining[expired_ids] = self._sample_cooldown(
        len(expired_ids)
      )

    # Tick cooldown for idle environments and start new windows.
    idle = ~self._active
    self._cooldown_remaining[idle] -= dt
    eligible = idle & (self._cooldown_remaining <= 0.0)
    if not eligible.any():
      return

    trigger_ids = eligible.nonzero(as_tuple=False).squeeze(-1)
    envs_mdp.apply_external_force_torque(
      env, trigger_ids, force_range, torque_range, asset_cfg
    )
    self._time_remaining[trigger_ids] = self._sample(
      duration_s, len(trigger_ids)
    )
    self._active[trigger_ids] = True
    self._cooldown_remaining[trigger_ids] = 0.0

  def reset(self, env_ids: torch.Tensor | None = None) -> None:
    """Zero the wrench and the timers for the reset environments."""
    ids = slice(None) if env_ids is None else env_ids
    self._clear(ids)
    self._active[ids] = False
    self._time_remaining[ids] = 0.0
    num_envs = self._num_envs if env_ids is None else len(env_ids)
    self._cooldown_remaining[ids] = self._sample_cooldown(num_envs)

  def _sample_cooldown(self, size: int) -> torch.Tensor:
    """Sample a cooldown that is not locked to episode boundaries."""
    return self._sample((0.0, self._cooldown_s[1]), size)

  def _sample(
    self,
    bounds: tuple[float, float],
    size: int,
    dtype: torch.dtype = torch.float32,
  ) -> torch.Tensor:
    low, high = bounds
    if high <= low:
      return torch.full((size,), low, device=self._device, dtype=dtype)
    return torch.rand(size, device=self._device, dtype=dtype) * (high - low) + low

  def _clear(self, env_ids: torch.Tensor | slice) -> None:
    size = self._num_envs if isinstance(env_ids, slice) else len(env_ids)
    zeros = torch.zeros((size, 1, 3), device=self._device)
    self._asset.write_external_wrench_to_sim(
      zeros, zeros, env_ids=env_ids, body_ids=self._asset_cfg.body_ids
    )



from mjlab.sensor import ContactSensor

def illegal_contact(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  force_threshold: float = 10.0,
) -> torch.Tensor:
  sensor: ContactSensor = env.scene[sensor_name]
  data = sensor.data
  if data.force_history is not None:
    # force_history: [B, N, H, 3]
    force_mag = torch.norm(data.force_history, dim=-1)  # [B, N, H]
    return (force_mag > force_threshold).any(dim=-1).any(dim=-1)  # [B]
  assert data.found is not None
  return torch.any(data.found, dim=-1)
