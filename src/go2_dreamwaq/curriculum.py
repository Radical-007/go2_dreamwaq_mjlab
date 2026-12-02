"""Per-terrain episode curricula and auditable attempt/success counters."""

from dataclasses import dataclass

import torch

from mjlab.utils.lab_api.math import quat_apply

from .terrain import sample_ground, terrain_masks, terrain_names


@dataclass
class DreamWaQCurriculumSettings:
  command_name: str = "twist"
  min_command_speed: float = 0.1
  min_mode_time_s: float = 2.0
  tracking_abs_tolerance: float = 0.10  # m/s; max(abs, relative), not their sum
  tracking_rel_tolerance: float = 0.30
  yaw_abs_tolerance: float = 0.15  # rad/s
  yaw_rel_tolerance: float = 0.30
  rotation_max_drift_speed: float = 0.1
  rough_distance_fraction: float = 0.5  # cumulative path > this fraction of tile length
  rough_up: float = 0.80
  rough_down: float = 0.45
  slope_distance: float = 1.5
  slope_up: float = 0.75
  slope_down: float = 0.40
  stairs_steps: int = 3
  stairs_up_tracking: float = 0.70
  stairs_down_tracking: float = 0.70
  stairs_low_tracking: float = 0.40
  stairs_stall_expected_distance: float = 2.5
  stairs_stall_progress_ratio: float = 0.35
  stable_support_s: float = 0.1
  max_vertical_speed: float = 0.3
  max_tilt_rate: float = 1.5
  flat_tracking: float = 0.80

  def __post_init__(self):
    for value in (self.rough_up, self.rough_down, self.slope_up, self.slope_down,
                  self.stairs_up_tracking, self.stairs_down_tracking,
                  self.stairs_low_tracking, self.flat_tracking):
      if not 0 <= value <= 1:
        raise ValueError("Tracking fractions must be in [0, 1]")
    if self.rough_down >= self.rough_up or self.slope_down >= self.slope_up:
      raise ValueError("Downgrade thresholds must be below upgrade thresholds")
    if self.stairs_steps < 1 or self.min_mode_time_s <= 0:
      raise ValueError("Positive stair count and minimum mode time are required")


class DreamWaQTerrainProgress:
  """Accumulate at MetricsManager.compute, evaluate BEFORE reset/command resample.

  Translation, rotation and standing have separate denominators. Counts are
  grouped by the terrain and level BEFORE promotion and survive checkpoints.
  """

  _fields = ("mode_time", "mode_good", "distance", "expected", "actual_progress", "outward_expected",
             "slope_path", "max_stairs", "stable_time", "samples")

  def __init__(self, env, settings):
    self.env, self.settings = env, settings
    self.names = terrain_names(env)
    self.rows = env.scene.terrain.cfg.terrain_generator.num_rows
    generator = env.scene.terrain.cfg.terrain_generator
    for name in ("pyramid_stairs", "pyramid_stairs_inv"):
      if name in generator.sub_terrains:
        sub = generator.sub_terrains[name]
        available = int((min(generator.size) - 2 * sub.border_width - sub.platform_width)
                        / (2 * sub.step_width))
        if settings.stairs_steps > available:
          raise ValueError(f"stairs_steps={settings.stairs_steps} exceeds the {available} generated steps")
    n = env.num_envs
    # Metrics may first be called inside runner.inference_mode. Allocate normal
    # tensors so checkpoint loading and resets outside that context are legal.
    with torch.inference_mode(False):
      self.mode_time = torch.zeros(n, 3, device=env.device)
      self.mode_good = torch.zeros_like(self.mode_time)
      for name in self._fields[2:]:
        setattr(self, name, torch.zeros(n, device=env.device))
      self.previous_pos = torch.zeros(n, 3, device=env.device)
      self.previous_valid = torch.zeros(n, dtype=torch.bool, device=env.device)
      shape = (len(self.names), self.rows, 3)
      self.attempts = torch.zeros(shape, dtype=torch.long, device=env.device)
      self.successes = torch.zeros_like(self.attempts)
      self.failures = torch.zeros_like(self.attempts)

  def observe(self):
    env, cfg = self.env, self.settings
    robot = env.scene["robot"]
    pos = robot.data.root_link_pos_w
    command = env.command_manager.get_command(cfg.command_name)
    speed = command[:, :2].norm(dim=-1)
    moving = speed >= cfg.min_command_speed
    rotating = ~moving & (command[:, 2].abs() >= cfg.min_command_speed)
    standing = ~moving & ~rotating
    mode = torch.stack((moving, rotating, standing), dim=-1)
    linear_error = (command[:, :2] - robot.data.root_link_lin_vel_b[:, :2]).norm(dim=-1)
    yaw_error = (command[:, 2] - robot.data.root_link_ang_vel_b[:, 2]).abs()
    linear_good = linear_error <= torch.clamp(
      cfg.tracking_rel_tolerance * speed, min=cfg.tracking_abs_tolerance
    )
    # Near the translation deadband, standing still must not count as tracking.
    actual_speed = robot.data.root_link_lin_vel_b[:, :2].norm(dim=-1)
    linear_good &= ~moving | (actual_speed >= 0.5 * speed)
    yaw_good = yaw_error <= torch.clamp(
      cfg.yaw_rel_tolerance * command[:, 2].abs(), min=cfg.yaw_abs_tolerance
    )
    good = torch.stack((linear_good, yaw_good & (linear_error <= cfg.rotation_max_drift_speed),
                        (linear_error <= cfg.rotation_max_drift_speed) & yaw_good), dim=-1)
    dt = env.step_dt
    self.mode_time += mode * dt
    self.mode_good += mode * good * dt
    delta = pos[:, :2] - self.previous_pos[:, :2]
    length = delta.norm(dim=-1)
    # Never count initial/reset teleports as movement.
    valid_step = self.previous_valid & (length < 0.2)
    self.distance += length * valid_step * moving
    self.expected += speed * moving * dt

    relative = pos[:, :2] - env.scene.env_origins[:, :2]
    radial = relative.abs().amax(-1)  # square pyramids: Chebyshev radius
    axis = relative.abs().argmax(-1)
    outward = torch.zeros_like(relative).scatter_(
      1, axis[:, None], relative.gather(1, axis[:, None]).sign()
    )
    world_command = quat_apply(
      robot.data.root_link_quat_w, torch.cat((command[:, :2], torch.zeros_like(speed[:, None])), -1)
    )[:, :2]
    command_direction = world_command / speed[:, None].clamp_min(1e-4)
    actual_world_velocity = quat_apply(
      robot.data.root_link_quat_w,
      torch.cat((robot.data.root_link_lin_vel_b[:, :2], torch.zeros_like(speed[:, None])), -1),
    )[:, :2]
    forward_velocity = (actual_world_velocity * command_direction).sum(-1)
    self.actual_progress += forward_velocity * dt * moving
    self.outward_expected += (world_command * outward).sum(-1).clamp_min(0) * moving * dt
    contacts = env.scene["feet_ground_contact"].data.found
    contacts = contacts.reshape(env.num_envs, 4, -1).any(-1).sum(-1)
    stable = ((contacts >= 2) & (robot.data.root_link_lin_vel_b[:, 2].abs() <= cfg.max_vertical_speed)
              & (robot.data.root_link_ang_vel_b[:, :2].norm(dim=-1) <= cfg.max_tilt_rate))
    self.stable_time.copy_(torch.where(stable, self.stable_time + dt, torch.zeros_like(self.stable_time)))
    supported = self.stable_time >= cfg.stable_support_s
    masks = terrain_masks(env)
    generator = env.scene.terrain.cfg.terrain_generator
    for name in ("pyramid_stairs", "pyramid_stairs_inv"):
      if name not in masks:
        continue
      sub = generator.sub_terrains[name]
      # Derive the actual central platform from the generator dimensions.
      inner = min(generator.size) - 2 * sub.border_width
      steps = int((inner - sub.platform_width) / (2 * sub.step_width))
      half_platform = (inner - 2 * steps * sub.step_width) / 2
      # Footprint must cross the riser by 0.1 m; avoid credit for leaning over it.
      crossed = torch.floor(((radial - half_platform - 0.1) / sub.step_width).clamp_min(0)) + (
        radial > half_platform + 0.1
      )
      crossed = crossed.clamp_max(steps)
      inside = radial < min(generator.size) / 2
      self.max_stairs.copy_(torch.maximum(
        self.max_stairs, crossed * masks[name] * supported * moving * inside * valid_step
      ))

    _, normals, valid = sample_ground(env, pos[:, None, :])
    for name in ("hf_pyramid_slope", "hf_pyramid_slope_inv"):
      if name in masks:
        # Only actual inclined surface contributes; central/outer flat areas do not.
        inclined = normals[:, 0, :2].norm(dim=-1) > 1e-4
        self.slope_path += length * valid_step * moving * masks[name] * inclined * valid[:, 0] * supported
    self.samples += 1
    self.previous_pos.copy_(pos)
    self.previous_valid[:] = True
    return (mode & good).any(-1).float()

  def decisions(self, ids):
    """Return move_up/down plus per-mode eligibility and success for completed episodes."""
    env, cfg = self.env, self.settings
    masks = terrain_masks(env)
    fraction = self.mode_good[ids] / self.mode_time[ids].clamp_min(1e-6)
    failed = env.termination_manager.terminated[ids]
    observed = self.samples[ids] > 0
    eligible = self.mode_time[ids] >= cfg.min_mode_time_s
    # A real early failure is a failed attempt even before the minimum duration,
    # but only for modes actually commanded; initial/manual resets are not failures.
    eligible |= failed[:, None] & (self.mode_time[ids] > 0)
    success = (fraction >= cfg.flat_tracking) & ~failed[:, None]
    up = torch.zeros_like(failed)
    down = torch.zeros_like(failed)
    for name, mask in masks.items():
      selected = mask[ids]
      if name == "flat":
        continue
      if name == "random_rough":
        required = env.scene.terrain.cfg.terrain_generator.size[0] * cfg.rough_distance_fraction
        passed = (self.distance[ids] > required) & (fraction[:, 0] >= cfg.rough_up)
        low = fraction[:, 0] < cfg.rough_down
      elif name.startswith("hf_pyramid_slope"):
        passed = (self.slope_path[ids] >= cfg.slope_distance) & (fraction[:, 0] >= cfg.slope_up)
        low = fraction[:, 0] < cfg.slope_down
        # A short platform-only command is not a failed slope traversal attempt.
        eligible[:, 0] &= ~selected | (self.outward_expected[ids] >= cfg.slope_distance) | failed
      elif name in ("pyramid_stairs", "pyramid_stairs_inv"):
        threshold = cfg.stairs_up_tracking if name.endswith("_inv") else cfg.stairs_down_tracking
        passed = (self.max_stairs[ids] >= cfg.stairs_steps) & (fraction[:, 0] >= threshold)
        valid_stair_move = self.expected[ids] > cfg.stairs_stall_expected_distance
        progress_ratio = self.actual_progress[ids] / self.expected[ids].clamp_min(1e-4)
        stalled = valid_stair_move & (progress_ratio < cfg.stairs_stall_progress_ratio)
        low = (fraction[:, 0] < cfg.stairs_low_tracking) | stalled
        eligible[:, 0] &= ~selected | valid_stair_move | passed | failed
      else:
        raise ValueError(f"Unknown DreamWaQ terrain: {name}")
      success[selected, 0] = passed[selected] & ~failed[selected]
      up |= selected & eligible[:, 0] & passed & ~failed
      down |= selected & (failed | (eligible[:, 0] & low))
    eligible &= observed[:, None]
    return up & observed, down & observed & ~up, eligible, success & eligible

  def finish(self, ids, update_levels):
    if len(ids) == 0:
      return
    env = self.env
    terrain = env.scene.terrain
    up, down, eligible, success = self.decisions(ids)
    old_levels = terrain.terrain_levels[ids].clone()
    masks = terrain_masks(env)
    failed = env.termination_manager.terminated[ids]
    family = torch.stack([masks[name][ids] for name in self.names], dim=-1).long().argmax(-1)
    groups = ((family * self.rows + old_levels)[:, None] * 3
              + torch.arange(3, device=env.device)[None, :])
    # Three reductions for the whole batch, not one CUDA synchronization per
    # terrain/level/mode on every environment reset.
    for counters, valid in (
      (self.attempts, eligible),
      (self.successes, success),
      (self.failures, eligible & failed[:, None]),
    ):
      counters.view(-1).add_(torch.bincount(groups[valid], minlength=counters.numel()))
    if update_levels:
      # Keep successful top-level environments at the top (no upstream random wrap).
      levels = (old_levels + up.long() - down.long()).clamp(0, self.rows - 1)
      flat = masks.get("flat", torch.zeros(env.num_envs, dtype=torch.bool, device=env.device))
      levels[flat[ids]] = 0
      terrain.terrain_levels[ids] = levels
      terrain.env_origins[ids] = terrain.terrain_origins[levels, terrain.terrain_types[ids]]

  def clear(self, ids):
    for field in self._fields:
      getattr(self, field)[ids] = 0
    self.previous_valid[ids] = False

  def mean_level(self):
    levels = self.env.scene.terrain.terrain_levels
    flat = terrain_masks(self.env).get("flat", torch.zeros_like(levels, dtype=torch.bool))
    return levels[~flat].float().mean() if (~flat).any() else levels.new_tensor(0.0, dtype=torch.float)

  def log_values(self):
    values = {}
    # Copy once per log interval, rather than synchronizing the GPU per scalar.
    attempts, successes, failures = (v.cpu().tolist() for v in (self.attempts, self.successes, self.failures))
    for i, name in enumerate(self.names):
      for level in range(self.rows):
        for mode, label in enumerate(("move", "rotate", "stand")):
          prefix = f"Terrain/{name}/level_{level}/{label}"
          count = attempts[i][level][mode]
          values[f"{prefix}/attempts"] = count
          values[f"{prefix}/successes"] = successes[i][level][mode]
          if count:
            values[f"{prefix}/success_rate"] = successes[i][level][mode] / count
            values[f"{prefix}/early_failure_rate"] = failures[i][level][mode] / count
    return values

  def state_dict(self):
    generator = self.env.scene.terrain.cfg.terrain_generator
    return {"names": self.names, "rows": self.rows, "num_cols": generator.num_cols,
            "proportions": tuple(float(generator.sub_terrains[name].proportion) for name in self.names),
            "attempts": self.attempts,
            "successes": self.successes, "failures": self.failures}

  def load_state_dict(self, state):
    if tuple(state["names"]) != self.names or state["rows"] != self.rows:
      raise ValueError("Terrain statistics layout changed; start a new run")
    current = self.state_dict()
    if state.get("num_cols") != current["num_cols"] or tuple(
      state.get("proportions", ())
    ) != current["proportions"]:
      return False
    for name in ("attempts", "successes", "failures"):
      getattr(self, name).copy_(state[name].to(self.env.device))
    return True


def get_progress(env, settings=None):
  state = getattr(env, "dreamwaq_terrain_progress", None)
  if state is None:
    state = DreamWaQTerrainProgress(env, settings or DreamWaQCurriculumSettings())
    env.terrain_progress = state
  return state


class DreamWaQProgressMetric:
  def __init__(self, cfg, env):
    self.env = env
    self.state = get_progress(env, cfg.params["settings"])

  def __call__(self, env, settings):
    del settings
    return self.state.observe()

  def reset(self, env_ids):
    if "terrain_levels" not in self.env.cfg.curriculum:
      self.state.finish(env_ids, update_levels=False)
    self.state.clear(env_ids)


def dreamwaq_terrain_levels(env, env_ids):
  state = get_progress(env)
  if env_ids is None or isinstance(env_ids, slice):
    env_ids = torch.arange(env.num_envs, device=env.device)[env_ids or slice(None)]
  state.finish(env_ids, update_levels=True)
  return state.mean_level()
