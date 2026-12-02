"""DreamWaQ training runner.

Observation timing, checkpointing, TensorBoard metrics, actor-only inference
and curriculum/randomization provenance logging.

The runner uses rsl_rl's Logger with the local DreamWaQPPO algorithm.
It does not inherit the generic runner's rollout timing.
"""

from __future__ import annotations

import os
import time

import torch

from rsl_rl.env import VecEnv
from rsl_rl.utils.logger import Logger

from .ppo import DreamWaQPPO


class DreamWaQOnPolicyRunner:
  """On-policy runner specialized for the DreamWaQ observation timing."""

  alg: DreamWaQPPO

  def __init__(
    self,
    env: VecEnv,
    train_cfg: dict,
    log_dir: str | None = None,
    device: str = "cpu",
    **_unused,
  ) -> None:
    self.env = env
    self.cfg = train_cfg
    self.device = device

    # rsl_rl's Logger expects these optional keys to exist even when unused.
    self.cfg.setdefault("multi_gpu", None)
    self.cfg.setdefault("algorithm", {})
    self.cfg["algorithm"].setdefault("rnd_cfg", None)
    self.cfg["algorithm"].setdefault("symmetry_cfg", None)
    self.cfg.setdefault("num_steps_per_env", 24)
    self.cfg.setdefault("save_interval", 100)

    obs = self.env.get_observations()
    self.alg = DreamWaQPPO.construct_algorithm(obs, self.env, self.cfg, self.device)

    self.logger = Logger(
      log_dir=log_dir,
      cfg=self.cfg,
      env_cfg=self.env.cfg,
      num_envs=self.env.num_envs,
      is_distributed=False,
      gpu_world_size=1,
      gpu_global_rank=0,
      device=self.device,
    )
    self.current_learning_iteration = 0

  def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
    if init_at_random_ep_len:
      self.env.episode_length_buf = torch.randint_like(
        self.env.episode_length_buf, high=int(self.env.max_episode_length)
      )

    obs = self.env.get_observations().to(self.device)
    self.alg.train_mode()
    self.logger.init_logging_writer()
    self._log_run_setup()

    start_it = self.current_learning_iteration
    total_it = start_it + num_learning_iterations
    for it in range(start_it, total_it):
      start = time.time()
      for _ in range(self.cfg["num_steps_per_env"]):
        # Inference mode covers action sampling and the env step only.  Storage
        # writes happen outside it: in-place updates to rollout buffers inside
        # inference mode would tag them as inference tensors, which cannot be
        # zeroed later or reused in autograd.
        with torch.inference_mode():
          actions = self.alg.act(obs)
          obs, rewards, dones, extras = self.env.step(actions.to(self.env.device))
        obs, rewards, dones = obs.to(self.device), rewards.to(self.device), dones.to(self.device)
        self.alg.process_env_step(obs, rewards, dones, extras)
        self.logger.process_env_step(rewards, dones, extras)
      stop = time.time()
      collect_time = stop - start
      start = stop
      # Must run outside inference mode: it writes in place into the rollout
      # buffers, and that would tag them as inference tensors.
      self.alg.compute_returns(obs)

      loss_dict = self.alg.update()
      learn_time = time.time() - start
      self.current_learning_iteration = it

      self.logger.log(
        it=it,
        start_it=start_it,
        total_it=total_it,
        collect_time=collect_time,
        learn_time=learn_time,
        loss_dict=loss_dict,
        learning_rate=self.alg.learning_rate,
        action_std=self.alg.get_policy().output_std,
        rnd_weight=None,
      )
      self._log_dreamwaq_metrics(it)

      if self.logger.writer is not None and it % self.cfg["save_interval"] == 0:
        self.save(os.path.join(self.logger.log_dir, f"model_{it}.pt"))

    if self.logger.writer is not None:
      self.save(
        os.path.join(self.logger.log_dir, f"model_{self.current_learning_iteration}.pt")
      )
      self.logger.stop_logging_writer()

  # Logging.

  def _log_dreamwaq_metrics(self, it: int) -> None:
    writer = self.logger.writer
    if writer is None:
      return
    for key, value in self.alg.metrics.items():
      writer.add_scalar(key, value, it)
    # Record the actual active randomization and curriculum settings.
    writer.add_scalar("Config/adaboot_mode", {"fixed_0": 0.0, "fixed_1": 1.0, "adaptive": 2.0}[self.alg.adaboot_mode], it)
    writer.add_scalar("Config/learning_rate", self.alg.learning_rate, it)
    env_cfg = self.env.unwrapped.cfg
    # Derive the provenance from the live managers: tyro rebuilds the env config
    # from its dataclass fields, so ad-hoc attributes do not survive the CLI.
    stage = self._randomization_stage()
    if stage is not None:
      writer.add_scalar("Config/randomization_stage", float(stage), it)
    writer.add_scalar(
      "Config/curriculum_enabled", float(bool(getattr(env_cfg, "curriculum", {}))), it
    )
    terrain_level = self._terrain_level()
    if terrain_level is not None:
      writer.add_scalar("Curriculum/mean_terrain_level", terrain_level, it)
    progress = getattr(self.env.unwrapped, "dreamwaq_terrain_progress", None)
    if progress is not None and it % 10 == 0:
      for key, value in progress.log_values().items():
        writer.add_scalar(key, value, it)

  def _log_run_setup(self) -> None:
    """Print the randomness switches once so logs are self-describing."""
    env = self.env.unwrapped
    events = sorted(env.cfg.events)
    print(f"[INFO] DreamWaQ AdaBoot mode: {self.alg.adaboot_mode} "
          f"(window={self.alg.adaboot_window}, min_episodes={self.alg.adaboot_min_episodes})")
    print(f"[INFO] Event terms: {events}")
    curriculum = sorted(getattr(env.cfg, "curriculum", {}) or {})
    print(f"[INFO] Curriculum terms: {curriculum}")
    print(f"[INFO] DreamWaQ randomization stage: {self._randomization_stage()}")

  def _randomization_stage(self) -> int | None:
    """Infer the randomization stage from the active event terms."""
    from ..env_cfg import _RANDOMIZATION_EVENTS, _STAGE_EVENTS

    active = set(self.env.unwrapped.cfg.events)
    dr_active = active & set(_RANDOMIZATION_EVENTS)
    for stage, events in sorted(_STAGE_EVENTS.items(), reverse=True):
      if dr_active == set(events):
        return stage
    return None

  def _terrain_level(self) -> float | None:
    progress = getattr(self.env.unwrapped, "dreamwaq_terrain_progress", None)
    if progress is not None:
      return float(progress.mean_level())
    terrain = getattr(self.env.unwrapped.scene, "terrain", None)
    levels = getattr(terrain, "terrain_levels", None)
    if levels is None:
      return None
    return float(levels.float().mean())

  # Checkpointing.

  def save(self, path: str, infos=None) -> None:
    env_state = {"common_step_counter": self.env.unwrapped.common_step_counter}
    progress = getattr(self.env.unwrapped, "dreamwaq_terrain_progress", None)
    if progress is not None:
      env_state["terrain_statistics"] = progress.state_dict()
      terrain = self.env.unwrapped.scene.terrain
      env_state["terrain_levels"] = terrain.terrain_levels.clone()
      env_state["terrain_types"] = terrain.terrain_types.clone()
    infos = {**(infos or {}), "env_state": env_state}
    saved_dict = self.alg.save()
    saved_dict["iter"] = self.current_learning_iteration
    saved_dict["infos"] = infos
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(saved_dict, path)
    if self.cfg.get("upload_model", False):
      self.logger.save_model(path, self.current_learning_iteration)

  def load(
    self,
    path: str,
    load_cfg: dict | None = None,
    strict: bool = True,
    map_location: str | None = None,
  ) -> dict:
    loaded_dict = torch.load(path, map_location=map_location, weights_only=False)
    load_iteration = self.alg.load(loaded_dict, load_cfg, strict)
    if load_iteration:
      self.current_learning_iteration = loaded_dict["iter"]
    infos = loaded_dict["infos"]
    if infos and "env_state" in infos:
      self.env.unwrapped.common_step_counter = infos["env_state"]["common_step_counter"]
      state = infos["env_state"]
      env = self.env.unwrapped
      progress = getattr(env, "dreamwaq_terrain_progress", None)
      if progress is not None and "terrain_statistics" in state:
        statistics = state["terrain_statistics"]
        if tuple(statistics["names"]) != progress.names or statistics["rows"] != progress.rows:
          print("[INFO] Terrain layout changed: starting fresh terrain statistics and levels.")
          return infos
        statistics_compatible = progress.load_state_dict(statistics)
        if not statistics_compatible:
          print("[INFO] Terrain columns/proportions changed: resetting terrain statistics and levels.")
        progress.clear(torch.arange(env.num_envs, device=env.device))
        terrain = env.scene.terrain
        levels = state.get("terrain_levels")
        types = state.get("terrain_types")
        if statistics_compatible and levels is not None and len(levels) == env.num_envs:
          terrain.terrain_levels.copy_(levels.to(env.device))
          terrain.terrain_types.copy_(types.to(env.device))
          terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
          # Reset to the restored origins, then discard the unfinished episode.
          with torch.inference_mode():
            self.env.reset()
    return infos

  def get_inference_policy(self, device: str | None = None):
    """Return the actor-only policy (no critic, no privileged inputs)."""
    self.alg.eval_mode()
    return self.alg.get_policy().to(device or self.device)

  def add_git_repo_to_log(self, repo_file_path: str) -> None:
    # A cut-out project can be used without Git metadata.
    from pathlib import Path
    if any((p / ".git").exists() for p in Path(repo_file_path).resolve().parents):
      self.logger.git_status_repos.append(repo_file_path)


__all__ = ["DreamWaQOnPolicyRunner"]
