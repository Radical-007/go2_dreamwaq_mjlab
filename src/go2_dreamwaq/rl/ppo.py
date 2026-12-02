"""DreamWaQ rollout storage and PPO update.

CENet-supervised PPO with AdaBoot. The environment,
runner, and task registration live in sibling modules.

Rollout contents per policy step:

- ``obs_history_t`` (225) and ``critic_obs_t`` (238);
- ``v_true_t`` (3) from the critic's privileged slice ``s_t[45:48]``;
- ``next_obs_t`` (45) taken from the next environment observation;
- ``boot_mask_t`` and the ``v_input_t`` actually fed to the actor;
- ``z_t`` actually fed to the actor (detached), so PPO recomputes log-probs
  with the same code the policy saw;
- action, old log-prob, old distribution params, value, reward, done.

AdaBoot feeds ``p_boot`` from the coefficient of variation of completed
episode returns.  Terminal transitions keep their velocity target and only
mask the reconstruction loss.
"""

from __future__ import annotations

import math
from collections import deque
from itertools import chain
from typing import Any

import torch
import torch.nn as nn
import torch.optim as optim

from .models import (
  CENet,
  CENetCfg,
  DreamWaQActor,
  DreamWaQActorCriticCfg,
  DreamWaQCritic,
  DreamWaQDistribution,
  DreamWaQPolicy,
  current_frame_from_history,
)


_ADABOOT_MODES = ("fixed_0", "fixed_1", "adaptive")


class DreamWaQRolloutStorage:
  """Fixed-length on-policy storage for DreamWaQ transitions."""

  def __init__(
    self,
    num_envs: int,
    num_steps: int,
    history_dim: int,
    critic_dim: int,
    obs_dim: int,
    velocity_dim: int,
    latent_dim: int,
    action_dim: int,
    device: str,
  ) -> None:
    self.num_envs = num_envs
    self.num_steps = num_steps
    self.device = device

    def zeros(*shape: int) -> torch.Tensor:
      return torch.zeros(*shape, device=device)

    self.obs_history = zeros(num_steps, num_envs, history_dim)
    self.critic_obs = zeros(num_steps, num_envs, critic_dim)
    self.v_true = zeros(num_steps, num_envs, velocity_dim)
    self.z = zeros(num_steps, num_envs, latent_dim)
    self.boot_mask = zeros(num_steps, num_envs, 1)
    self.v_input = zeros(num_steps, num_envs, velocity_dim)
    self.actions = zeros(num_steps, num_envs, action_dim)
    self.log_probs = zeros(num_steps, num_envs, 1)
    self.old_mu = zeros(num_steps, num_envs, action_dim)
    self.old_std = zeros(num_steps, num_envs, action_dim)
    self.values = zeros(num_steps, num_envs, 1)
    self.next_obs = zeros(num_steps, num_envs, obs_dim)
    self.rewards = zeros(num_steps, num_envs, 1)
    self.dones = zeros(num_steps, num_envs, 1)
    self.returns = zeros(num_steps, num_envs, 1)
    self.advantages = zeros(num_steps, num_envs, 1)
    self.step = 0

  def add_transition(self, transition: dict[str, torch.Tensor]) -> None:
    if self.step >= self.num_steps:
      raise RuntimeError("DreamWaQ rollout storage is full; clear() it first")
    # Rollout tensors may carry a graph (or come from inference mode); the
    # storage must hold plain copies so PPO can build a fresh graph per batch.
    with torch.no_grad():
      for name, tensor in transition.items():
        buffer = getattr(self, name, None)
        if buffer is None:
          raise KeyError(f"unknown transition field '{name}'")
        if buffer.dim() == 2:
          buffer[self.step] = tensor.reshape(self.num_envs)
        else:
          buffer[self.step] = tensor
    self.step += 1

  def clear(self) -> None:
    """Reset the write cursor and zero every buffer."""
    self.step = 0
    for name in self._buffer_names():
      getattr(self, name).zero_()

  def _buffer_names(self) -> tuple[str, ...]:
    return (
      "obs_history",
      "critic_obs",
      "v_true",
      "z",
      "boot_mask",
      "v_input",
      "actions",
      "log_probs",
      "old_mu",
      "old_std",
      "values",
      "next_obs",
      "rewards",
      "dones",
      "returns",
      "advantages",
    )

  def mini_batch_generator(
    self, num_mini_batches: int, num_learning_epochs: int = 1
  ):
    """Yield shuffled flat mini-batches of the collected transitions."""
    if self.step != self.num_steps:
      raise RuntimeError(
        f"storage holds {self.step}/{self.num_steps} transitions; "
        "do not update a partial rollout"
      )
    batch_size = self.num_envs * self.num_steps
    mini_batch_size = batch_size // num_mini_batches
    if mini_batch_size == 0:
      raise ValueError("mini-batch size is zero; reduce num_mini_batches")

    flat_names = self._buffer_names()
    flattened = {
      name: getattr(self, name).reshape(batch_size, *getattr(self, name).shape[2:])
      for name in flat_names
    }
    for _ in range(num_learning_epochs):
      indices = torch.randperm(batch_size, device=self.device)
      for start in range(0, batch_size, mini_batch_size):
        batch_ids = indices[start : start + mini_batch_size]
        yield {name: tensor[batch_ids] for name, tensor in flattened.items()}


class DreamWaQPPO:
  """PPO with CENet supervision and adaptive bootstrapping."""

  def __init__(
    self,
    actor: DreamWaQActor,
    critic: DreamWaQCritic,
    cenet: CENet,
    storage: DreamWaQRolloutStorage,
    cfg: dict[str, Any],
    device: str,
  ) -> None:
    self.device = device
    self.actor = actor.to(device)
    self.critic = critic.to(device)
    self.cenet = cenet.to(device)
    self.storage = storage
    self.cfg = cfg

    self.num_learning_epochs = cfg.get("num_learning_epochs", 5)
    self.num_mini_batches = cfg.get("num_mini_batches", 4)
    self.clip_param = cfg.get("clip_param", 0.2)
    self.gamma = cfg.get("gamma", 0.99)
    self.lam = cfg.get("lam", 0.95)
    self.value_loss_coef = cfg.get("value_loss_coef", 1.0)
    self.entropy_coef = cfg.get("entropy_coef", 0.0)
    self.max_grad_norm = cfg.get("max_grad_norm", 1.0)
    self.use_clipped_value_loss = cfg.get("use_clipped_value_loss", True)
    self.schedule = cfg.get("schedule", "adaptive")
    self.desired_kl = cfg.get("desired_kl", 0.01)
    self.learning_rate = cfg.get("learning_rate", 1e-3)

    # AdaBoot.
    self.adaboot_mode = cfg.get("adaboot_mode", "fixed_0")
    if self.adaboot_mode not in _ADABOOT_MODES:
      raise ValueError(
        f"adaboot_mode must be one of {_ADABOOT_MODES}, got {self.adaboot_mode!r}"
      )
    self.adaboot_window = cfg.get("adaboot_window", 50)
    self.adaboot_min_episodes = cfg.get("adaboot_min_episodes", 5)
    self.adaboot_eps = cfg.get("adaboot_eps", 1e-6)
    self._episode_returns: deque[float] = deque(maxlen=self.adaboot_window)
    self._running_return = torch.zeros(
      storage.num_envs, device=device, dtype=torch.float32
    )

    self.optimizer = optim.Adam(
      chain(actor.parameters(), critic.parameters(), cenet.parameters()),
      lr=self.learning_rate,
    )
    self.policy = DreamWaQPolicy(cenet=self.cenet, actor=self.actor, cfg=actor.cfg)

    self.transition: dict[str, torch.Tensor] | None = None
    self.metrics: dict[str, float] = {}
    self.rnd = None

  # AdaBoot.

  @property
  def cv_reward(self) -> float:
    """Coefficient of variation of completed episode returns."""
    if not self._episode_returns:
      return 0.0
    returns = torch.tensor(list(self._episode_returns), device=self.device)
    mean = returns.mean()
    cv = returns.std(unbiased=False) / torch.clamp(mean.abs(), min=self.adaboot_eps)
    return float(cv)

  @property
  def p_boot(self) -> float:
    """Probability of bootstrapping with the true velocity."""
    if self.adaboot_mode == "fixed_0":
      return 0.0
    if self.adaboot_mode == "fixed_1":
      return 1.0
    if len(self._episode_returns) < self.adaboot_min_episodes:
      return 0.0
    return float(torch.clamp(1.0 - torch.tanh(torch.tensor(self.cv_reward)), 0.0, 1.0))

  def _sample_boot_mask(self) -> torch.Tensor:
    num_envs = self.storage.num_envs
    p = self.p_boot
    if p <= 0.0:
      return torch.zeros(num_envs, 1, device=self.device, dtype=torch.bool)
    if p >= 1.0:
      return torch.ones(num_envs, 1, device=self.device, dtype=torch.bool)
    return torch.rand(num_envs, 1, device=self.device) < p

  # Rollout collection.

  def act(self, obs) -> torch.Tensor:
    """Sample an action for every environment and stage one transition."""
    obs_history = obs["actor"].to(self.device)
    critic_obs = obs["critic"].to(self.device)
    cfg = self.actor.cfg
    if obs_history.shape[-1] != cfg.history_dim:
      raise ValueError(
        f"actor history must be {cfg.history_dim}, got {obs_history.shape[-1]}"
      )
    if critic_obs.shape[-1] != cfg.critic_obs_dim:
      raise ValueError(
        f"critic observation must be {cfg.critic_obs_dim}, got {critic_obs.shape[-1]}"
      )

    obs_current = current_frame_from_history(
      obs_history, history_length=cfg.history_dim // cfg.obs_dim
    )
    v_true = critic_obs[:, cfg.obs_dim : cfg.obs_dim + cfg.velocity_dim]
    cenet_out = self.cenet(obs_history)
    boot_mask = self._sample_boot_mask()
    v_input = torch.where(boot_mask, cenet_out.velocity.detach(), v_true)
    z = cenet_out.z.detach()

    distribution = self.actor.distribution(obs_current, v_input, z)
    actions = distribution.sample()
    log_probs = distribution.log_prob(actions)
    values = self.critic(critic_obs)

    self.transition = {
      "obs_history": obs_history,
      "critic_obs": critic_obs,
      "v_true": v_true,
      "z": z,
      "boot_mask": boot_mask.float(),
      "v_input": v_input,
      "actions": actions,
      "log_probs": log_probs,
      "old_mu": distribution.mean,
      "old_std": distribution.std,
      "values": values,
    }
    return actions

  def process_env_step(
    self,
    obs,
    rewards: torch.Tensor,
    dones: torch.Tensor,
    extras: dict[str, torch.Tensor],
  ) -> None:
    if self.transition is None:
      raise RuntimeError("process_env_step called before act")
    next_obs = current_frame_from_history(
      obs["actor"].to(self.device),
      history_length=self.actor.cfg.history_dim // self.actor.cfg.obs_dim,
    )
    raw_rewards = rewards.to(self.device).float()
    self.transition["next_obs"] = next_obs
    self.transition["rewards"] = raw_rewards.reshape(-1, 1)
    self.transition["dones"] = dones.to(self.device).float().reshape(-1, 1)
    if "time_outs" in extras:
      # Bootstrap on time-outs exactly like the reference implementation.
      self.transition["rewards"] = self.transition["rewards"] + self.gamma * (
        self.transition["values"].detach()
        * extras["time_outs"].to(self.device).reshape(-1, 1)
      )

    self.storage.add_transition(self.transition)
    self.transition = None

    # AdaBoot bookkeeping uses raw (un-bootstrapped) rewards.
    self._running_return += raw_rewards
    done_ids = dones.to(self.device).reshape(-1).bool()
    if done_ids.any():
      for value in self._running_return[done_ids].tolist():
        self._episode_returns.append(float(value))
      self._running_return[done_ids] = 0.0

  def compute_returns(self, obs) -> None:
    st = self.storage
    # Returns are targets: never build a graph here.  Rollout observations may
    # also have been produced under ``torch.inference_mode``.
    with torch.no_grad():
      last_values = self.critic(obs["critic"].to(self.device))
      advantage = torch.zeros_like(last_values)
      for step in reversed(range(st.num_steps)):
        next_values = last_values if step == st.num_steps - 1 else st.values[step + 1]
        not_terminal = 1.0 - st.dones[step]
        delta = st.rewards[step] + not_terminal * self.gamma * next_values - st.values[step]
        advantage = delta + not_terminal * self.gamma * self.lam * advantage
        st.returns[step] = advantage + st.values[step]
      st.advantages = st.returns - st.values
      st.advantages = (st.advantages - st.advantages.mean()) / (
        st.advantages.std() + 1e-8
      )

  def update(self) -> dict[str, float]:
    """Run PPO epochs plus CENet velocity/reconstruction/KL supervision."""
    cfg = self.actor.cfg
    totals = {
      "surrogate": 0.0,
      "value": 0.0,
      "entropy": 0.0,
      "cenet_total": 0.0,
      "cenet_vel": 0.0,
      "cenet_recon": 0.0,
      "cenet_kl": 0.0,
    }
    num_updates = 0

    for batch in self.storage.mini_batch_generator(
      self.num_mini_batches, self.num_learning_epochs
    ):
      obs_current = current_frame_from_history(
        batch["obs_history"], history_length=cfg.history_dim // cfg.obs_dim
      )
      distribution = self.actor.distribution(
        obs_current, batch["v_input"], batch["z"]
      )
      log_probs = distribution.log_prob(batch["actions"])
      # Old log-prob was produced from the stored z/v_input, never resampled.
      ratio = torch.exp(log_probs - batch["log_probs"])
      advantage = batch["advantages"]
      surrogate = torch.minimum(
        ratio * advantage,
        torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param) * advantage,
      ).mean()

      values = self.critic(batch["critic_obs"])
      if self.use_clipped_value_loss:
        value_clipped = batch["values"] + (values - batch["values"]).clamp(
          -self.clip_param, self.clip_param
        )
        value_loss = torch.maximum(
          (values - batch["returns"]).pow(2),
          (value_clipped - batch["returns"]).pow(2),
        ).mean()
      else:
        value_loss = (values - batch["returns"]).pow(2).mean()

      entropy = distribution.entropy().mean()
      cenet_losses = self.cenet.compute_loss(
        batch["obs_history"],
        batch["v_true"],
        batch["next_obs"],
        batch["dones"].reshape(-1),
      )

      loss = (
        -surrogate
        + self.value_loss_coef * value_loss
        - self.entropy_coef * entropy
        + cenet_losses["loss"]
      )
      if not torch.isfinite(loss):
        raise ValueError("DreamWaQ loss became non-finite; aborting this update")

      self.optimizer.zero_grad()
      loss.backward()
      nn.utils.clip_grad_norm_(chain(self.actor.parameters(), self.critic.parameters(), self.cenet.parameters()), self.max_grad_norm)
      self.optimizer.step()

      with torch.no_grad():
        approx_kl = (batch["log_probs"] - log_probs).mean()
        self._adapt_learning_rate(float(approx_kl))

      totals["surrogate"] += float(surrogate.detach())
      totals["value"] += float(value_loss.detach())
      totals["entropy"] += float(entropy.detach())
      totals["cenet_total"] += float(cenet_losses["loss"].detach())
      totals["cenet_vel"] += float(cenet_losses["velocity_mse"].detach())
      totals["cenet_recon"] += float(cenet_losses["recon_mse"].detach())
      totals["cenet_kl"] += float(cenet_losses["kl"].detach())
      num_updates += 1

    mean = {key: value / num_updates for key, value in totals.items()}
    boot_fraction = float(self.storage.boot_mask.mean())
    logvar_abs_max = 0.0
    with torch.no_grad():
      out = self.cenet(self.storage.obs_history.reshape(-1, cfg.history_dim))
      logvar_abs_max = float(out.logvar.abs().max())
    self.metrics = {
      "CENet/vel_mse": mean["cenet_vel"],
      "CENet/recon_mse": mean["cenet_recon"],
      "CENet/kl_loss": mean["cenet_kl"],
      "CENet/logvar_abs_max": logvar_abs_max,
      "AdaBoot/p_boot": self.p_boot,
      "AdaBoot/cv_reward": self.cv_reward,
      "AdaBoot/boot_fraction": boot_fraction,
      "Policy/action_std": float(self.actor.std.mean().detach()),
    }
    self.storage.clear()
    return {
      "surrogate": mean["surrogate"],
      "value": mean["value"],
      "entropy": mean["entropy"],
      "cenet": mean["cenet_total"],
    }

  def _adapt_learning_rate(self, approx_kl: float) -> None:
    if self.schedule != "adaptive":
      return
    if approx_kl > 2.0 * self.desired_kl and self.learning_rate > 1e-5:
      self.learning_rate /= 1.5
    elif approx_kl < 0.5 * self.desired_kl and self.learning_rate < 1e-2:
      self.learning_rate *= 1.5
    else:
      return
    for param_group in self.optimizer.param_groups:
      param_group["lr"] = self.learning_rate

  # Modes, checkpointing, inference.

  def train_mode(self) -> None:
    self.actor.train()
    self.critic.train()
    self.cenet.train()

  def eval_mode(self) -> None:
    self.actor.eval()
    self.critic.eval()
    self.cenet.eval()

  def get_policy(self) -> DreamWaQPolicy:
    return self.policy

  def save(self) -> dict[str, Any]:
    return {
      "actor_state_dict": self.actor.state_dict(),
      "critic_state_dict": self.critic.state_dict(),
      "cenet_state_dict": self.cenet.state_dict(),
      "optimizer_state_dict": self.optimizer.state_dict(),
      "adaboot_state_dict": {
        "mode": self.adaboot_mode,
        "episode_returns": list(self._episode_returns),
      },
    }

  def load(
    self,
    loaded_dict: dict,
    load_cfg: dict | None = None,
    strict: bool = True,
  ) -> bool:
    if load_cfg is None:
      load_cfg = {"actor": True, "critic": True, "optimizer": True, "iteration": True}
    if load_cfg.get("actor"):
      self.actor.load_state_dict(loaded_dict["actor_state_dict"], strict=strict)
      self.cenet.load_state_dict(loaded_dict["cenet_state_dict"], strict=strict)
    if load_cfg.get("critic"):
      self.critic.load_state_dict(loaded_dict["critic_state_dict"], strict=strict)
    if load_cfg.get("optimizer") and "optimizer_state_dict" in loaded_dict:
      self.optimizer.load_state_dict(loaded_dict["optimizer_state_dict"])
    if load_cfg.get("iteration") and "adaboot_state_dict" in loaded_dict:
      adaboot = loaded_dict["adaboot_state_dict"]
      for value in adaboot.get("episode_returns", []):
        self._episode_returns.append(float(value))
    return load_cfg.get("iteration", False)

  @staticmethod
  def construct_algorithm(obs, env, cfg: dict, device: str) -> "DreamWaQPPO":
    algorithm_cfg = dict(cfg["algorithm"])
    algorithm_cfg.pop("class_name", None)
    algorithm_cfg.pop("rnd_cfg", None)
    algorithm_cfg.pop("symmetry_cfg", None)

    history_dim = int(obs["actor"].shape[-1])
    critic_dim = int(obs["critic"].shape[-1])
    action_dim = int(env.num_actions)

    obs_dim = 45
    velocity_dim = 3
    latent_dim = 16
    if history_dim != obs_dim * 5:
      raise ValueError(
        f"DreamWaQ expects a 225-dim actor history, got {history_dim}"
      )
    if critic_dim != obs_dim + velocity_dim + 3 + 187:
      raise ValueError(f"DreamWaQ expects a 238-dim critic input, got {critic_dim}")

    actor_cfg = DreamWaQActorCriticCfg(
      obs_dim=obs_dim,
      history_dim=history_dim,
      latent_dim=latent_dim,
      velocity_dim=velocity_dim,
      action_dim=action_dim,
      critic_obs_dim=critic_dim,
      actor_hidden_dims=tuple(cfg["actor"]["hidden_dims"]),
      critic_hidden_dims=tuple(cfg["critic"]["hidden_dims"]),
      init_std=float(cfg["actor"].get("distribution_cfg", {}).get("init_std", 1.0)),
    )
    cenet_cfg = CENetCfg(
      obs_dim=obs_dim,
      history_length=history_dim // obs_dim,
      latent_dim=latent_dim,
      velocity_dim=velocity_dim,
      logvar_clip=tuple(algorithm_cfg.pop("cenet_logvar_clip", (-8.0, 8.0))),
      beta=float(algorithm_cfg.pop("cenet_beta", 1e-3)),
      velocity_weight=float(algorithm_cfg.pop("cenet_velocity_weight", 1.0)),
      recon_weight=float(algorithm_cfg.pop("cenet_recon_weight", 1.0)),
    )

    actor = DreamWaQActor(actor_cfg)
    critic = DreamWaQCritic(actor_cfg)
    cenet = CENet(cenet_cfg)
    storage = DreamWaQRolloutStorage(
      num_envs=env.num_envs,
      num_steps=int(cfg["num_steps_per_env"]),
      history_dim=history_dim,
      critic_dim=critic_dim,
      obs_dim=obs_dim,
      velocity_dim=velocity_dim,
      latent_dim=latent_dim,
      action_dim=action_dim,
      device=device,
    )
    print(
      f"[INFO] DreamWaQ actor input {actor_cfg.actor_input_dim}, "
      f"critic input {critic_dim}, CENet input {history_dim}"
    )
    return DreamWaQPPO(actor, critic, cenet, storage, algorithm_cfg, device)


__all__ = ["DreamWaQPPO", "DreamWaQRolloutStorage"]
