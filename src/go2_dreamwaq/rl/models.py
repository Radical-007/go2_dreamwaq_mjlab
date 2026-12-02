"""DreamWaQ context-aided estimator network (CENet).

CENet, Actor, Critic, Gaussian actions and the actor-only inference policy.

Interface (design doc section 2.2)::

  o_t^H (225) -> Linear(128)+ELU -> Linear(64)+ELU
                                    |- velocity head: 3
                                    |- mu head:        16
                                    |- logvar head:    16
  z_t = mu + eps * exp(0.5 * clamp(logvar, -8, 8)), eps ~ N(0, I)
  [v_hat_t, z_t] (19) -> 64 -> 128 -> o_hat_{t+1} (45)

The reconstruction target is always named ``next_obs`` so callers cannot
accidentally supervise the current frame (the Isaac Gym reference does exactly
that).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class CENetCfg:
  """Shapes and loss weights of the CENet."""

  obs_dim: int = 45
  """Dimension of one body-frame observation frame ``o_t``."""

  history_length: int = 5
  """Number of stacked frames, including the current one (5 -> 225 inputs)."""

  latent_dim: int = 16
  """Dimension of the reparameterized latent ``z_t``."""

  velocity_dim: int = 3
  """Dimension of the estimated base velocity ``v_hat_t``."""

  trunk_hidden_dims: tuple[int, ...] = (128, 64)
  """Shared-trunk hidden layer widths."""

  decoder_hidden_dims: tuple[int, ...] = (64, 128)
  """Decoder hidden layer widths."""

  logvar_clip: tuple[float, float] = (-8.0, 8.0)
  """Clamp applied to ``log sigma^2`` before the exponential."""

  beta: float = 1e-3
  """KL weight.  Not a published DreamWaQ value; tune within 1e-2..1..0."""

  velocity_weight: float = 1.0
  """Weight of ``L_vel = MSE(v_hat_t, v_t)``."""

  recon_weight: float = 1.0
  """Weight of ``L_recon = MSE(o_hat_{t+1}, o_{t+1})``."""

  @property
  def history_dim(self) -> int:
    return self.obs_dim * self.history_length

  @property
  def decoder_input_dim(self) -> int:
    return self.velocity_dim + self.latent_dim


@dataclass
class CENetOutput:
  """CENet forward result.

  ``next_obs_hat`` predicts ``o_{t+1}``; it is never a reconstruction of the
  current frame.
  """

  velocity: torch.Tensor
  """Estimated base velocity ``v_hat_t``, shape ``[B, 3]``."""

  mu: torch.Tensor
  """Latent mean, shape ``[B, 16]``."""

  logvar: torch.Tensor
  """Clamped latent log-variance, shape ``[B, 16]``."""

  z: torch.Tensor
  """Sampled (or deterministic) latent ``z_t``, shape ``[B, 16]``."""

  next_obs_hat: torch.Tensor
  """Reconstruction of the next observation frame, shape ``[B, 45]``."""


_TERM_DIMS: tuple[int, ...] = (3, 3, 3, 12, 12, 12)
"""Per-term widths of ``o_t``: ang_vel, gravity, command, joint_pos, joint_vel, actions."""


def current_frame_from_history(
  obs_history: torch.Tensor,
  history_length: int = 5,
  term_dims: tuple[int, ...] = _TERM_DIMS,
) -> torch.Tensor:
  """Extract the newest frame ``o_t`` from a flattened history vector.

  mjlab keeps each observation term's history contiguous (term-major), e.g.
  ``[ang_vel x5][gravity x5][command x5][joint_pos x5]...``.  Slicing
  ``obs_history[..., -45:]`` therefore returns the tail of the last term, not
  the current frame.  This helper takes the newest slice of every term block
  and concatenates them in the original term order, which is exactly the same
  layout as the history-free critic body observation.
  """
  expected = sum(term_dims) * history_length
  if obs_history.shape[-1] != expected:
    raise ValueError(
      f"expected a {expected}-dim term-major history, got {obs_history.shape[-1]}"
    )
  frames: list[torch.Tensor] = []
  offset = 0
  for dim in term_dims:
    block = obs_history[..., offset : offset + dim * history_length]
    frames.append(block[..., -dim:])
    offset += dim * history_length
  return torch.cat(frames, dim=-1)


def _build_mlp(in_dim: int, hidden_dims: tuple[int, ...]) -> tuple[nn.Sequential, int]:
  layers: list[nn.Module] = []
  width = in_dim
  for hidden_dim in hidden_dims:
    layers.append(nn.Linear(width, hidden_dim))
    layers.append(nn.ELU())
    width = hidden_dim
  return nn.Sequential(*layers), width


class CENet(nn.Module):
  """Shared-trunk encoder with velocity, mean, and log-variance heads."""

  def __init__(self, cfg: CENetCfg | None = None) -> None:
    super().__init__()
    self.cfg = cfg if cfg is not None else CENetCfg()

    self.trunk, trunk_out_dim = _build_mlp(
      self.cfg.history_dim, self.cfg.trunk_hidden_dims
    )
    self.velocity_head = nn.Linear(trunk_out_dim, self.cfg.velocity_dim)
    self.mu_head = nn.Linear(trunk_out_dim, self.cfg.latent_dim)
    self.logvar_head = nn.Linear(trunk_out_dim, self.cfg.latent_dim)

    self.decoder, decoder_out_dim = _build_mlp(
      self.cfg.decoder_input_dim, self.cfg.decoder_hidden_dims
    )
    self.next_obs_head = nn.Linear(decoder_out_dim, self.cfg.obs_dim)

  @property
  def history_dim(self) -> int:
    return self.cfg.history_dim

  def forward(
    self,
    obs_history: torch.Tensor,
    deterministic: bool = False,
    eps: torch.Tensor | None = None,
  ) -> CENetOutput:
    """Encode a history window and decode the next observation.

    Args:
      obs_history: ``[B, 225]`` stacked body observations.
      deterministic: When True (inference), use ``z = mu`` instead of sampling.
      eps: Optional standard-normal noise for the reparameterization trick;
        sampled internally when omitted.
    """
    if obs_history.ndim != 2 or obs_history.shape[-1] != self.cfg.history_dim:
      raise ValueError(
        f"CENet expects obs_history of shape [B, {self.cfg.history_dim}], "
        f"got {tuple(obs_history.shape)}"
      )

    features = self.trunk(obs_history)
    velocity = self.velocity_head(features)
    mu = self.mu_head(features)
    low, high = self.cfg.logvar_clip
    logvar = self.logvar_head(features).clamp(low, high)

    if deterministic:
      z = mu
    else:
      if eps is None:
        eps = torch.randn_like(mu)
      # logvar is already clamped, so exp() cannot overflow.
      z = mu + eps * torch.exp(0.5 * logvar)

    decoded = self.decoder(torch.cat([velocity, z], dim=-1))
    next_obs_hat = self.next_obs_head(decoded)
    return CENetOutput(
      velocity=velocity,
      mu=mu,
      logvar=logvar,
      z=z,
      next_obs_hat=next_obs_hat,
    )

  def compute_loss(
    self,
    obs_history: torch.Tensor,
    velocity_target: torch.Tensor,
    next_obs: torch.Tensor,
    done: torch.Tensor | None = None,
  ) -> dict[str, torch.Tensor]:
    """Compute ``L_CE = w_v * L_vel + w_r * L_recon + beta * L_KL``.

    Args:
      obs_history: ``[B, 225]`` history windows.
      velocity_target: ``[B, 3]`` simulated base linear velocity ``v_t``.
      next_obs: ``[B, 45]`` observation at ``t+1``. Terminal transitions already
        hold the post-reset observation, so ``done`` masks them out of
        ``L_recon``.
      done: Optional ``[B]`` episode-done flags (``1`` on terminal steps).
    """
    out = self.forward(obs_history)
    velocity_mse = F.mse_loss(out.velocity, velocity_target)

    recon = F.mse_loss(out.next_obs_hat, next_obs, reduction="none").mean(dim=-1)
    if done is not None:
      recon = recon * (1.0 - done.to(recon.dtype))
    recon_mse = recon.mean()

    kl = -0.5 * (
      1.0 + out.logvar - out.mu.pow(2) - torch.exp(out.logvar)
    ).sum(dim=-1).mean()

    total = (
      self.cfg.velocity_weight * velocity_mse
      + self.cfg.recon_weight * recon_mse
      + self.cfg.beta * kl
    )
    return {
      "loss": total,
      "velocity_mse": velocity_mse,
      "recon_mse": recon_mse,
      "kl": kl,
    }


@dataclass
class DreamWaQActorCriticCfg:
  """Shapes of the DreamWaQ actor, critic, and their shared interface."""

  obs_dim: int = 45
  """Current body observation ``o_t``."""

  history_dim: int = 225
  """CENet input: ``history_length * obs_dim``."""

  latent_dim: int = 16
  """CENet latent ``z_t``."""

  velocity_dim: int = 3
  """Base velocity ``v_input_t``."""

  action_dim: int = 12
  """Joint position action dimension."""

  critic_obs_dim: int = 238
  """Privileged critic input: ``[o_t, v_t, d_t, h_t]``."""

  actor_hidden_dims: tuple[int, ...] = (512, 256, 128)
  critic_hidden_dims: tuple[int, ...] = (512, 256, 128)

  init_std: float = 1.0
  """Initial action standard deviation."""

  @property
  def actor_input_dim(self) -> int:
    return self.obs_dim + self.velocity_dim + self.latent_dim


class DreamWaQDistribution:
  """Diagonal Gaussian used by the DreamWaQ actor.

  Kept separate from the actor so rollout code can store and later restore the
  old ``(mean, std)`` parameters without touching network weights.
  """

  def __init__(self, mean: torch.Tensor, std: torch.Tensor) -> None:
    self.mean = mean
    self.std = std

  @property
  def params(self) -> tuple[torch.Tensor, torch.Tensor]:
    return self.mean, self.std

  @classmethod
  def from_params(cls, mean: torch.Tensor, std: torch.Tensor) -> "DreamWaQDistribution":
    return cls(mean=mean, std=std)

  def sample(self, eps: torch.Tensor | None = None) -> torch.Tensor:
    if eps is None:
      eps = torch.randn_like(self.mean)
    return self.mean + self.std * eps

  def log_prob(self, actions: torch.Tensor) -> torch.Tensor:
    var = self.std.pow(2)
    log_scale = torch.log(self.std)
    return torch.sum(
      -0.5 * ((actions - self.mean) ** 2 / var + 2.0 * log_scale + math.log(2 * math.pi)),
      dim=-1,
      keepdim=True,
    )

  def entropy(self) -> torch.Tensor:
    return torch.sum(0.5 + 0.5 * math.log(2 * math.pi) + torch.log(self.std), dim=-1)


class DreamWaQActor(nn.Module):
  """``[o_t, v_input_t, z_t] (64) -> 512 -> 256 -> 128 -> 12``."""

  def __init__(self, cfg: DreamWaQActorCriticCfg) -> None:
    super().__init__()
    self.cfg = cfg
    self.trunk, trunk_out_dim = _build_mlp(cfg.actor_input_dim, cfg.actor_hidden_dims)
    self.mean_head = nn.Linear(trunk_out_dim, cfg.action_dim)
    # Named ``log_std_param`` (not ``log_std``) so generic checkpoint migration
    # in mjlab's runner does not rename it to a distribution-module key.
    self.log_std_param = nn.Parameter(torch.full((cfg.action_dim,), math.log(cfg.init_std)))

  @property
  def std(self) -> torch.Tensor:
    return self.log_std_param.exp()

  def forward(
    self,
    obs_current: torch.Tensor,
    v_input: torch.Tensor,
    z: torch.Tensor,
  ) -> torch.Tensor:
    actor_input = torch.cat([obs_current, v_input, z], dim=-1)
    if actor_input.shape[-1] != self.cfg.actor_input_dim:
      raise ValueError(
        f"actor expects {self.cfg.actor_input_dim} inputs "
        f"[o_t({self.cfg.obs_dim}), v({self.cfg.velocity_dim}), "
        f"z({self.cfg.latent_dim})], got {actor_input.shape[-1]}"
      )
    return self.mean_head(self.trunk(actor_input))

  def distribution(
    self,
    obs_current: torch.Tensor,
    v_input: torch.Tensor,
    z: torch.Tensor,
  ) -> DreamWaQDistribution:
    mean = self.forward(obs_current, v_input, z)
    return DreamWaQDistribution(mean=mean, std=self.std.expand_as(mean))


class DreamWaQCritic(nn.Module):
  """``s_t (238) -> 512 -> 256 -> 128 -> 1``."""

  def __init__(self, cfg: DreamWaQActorCriticCfg) -> None:
    super().__init__()
    self.cfg = cfg
    self.trunk, trunk_out_dim = _build_mlp(cfg.critic_obs_dim, cfg.critic_hidden_dims)
    self.value_head = nn.Linear(trunk_out_dim, 1)

  def forward(self, critic_obs: torch.Tensor) -> torch.Tensor:
    if critic_obs.shape[-1] != self.cfg.critic_obs_dim:
      raise ValueError(
        f"critic expects {self.cfg.critic_obs_dim} inputs, got {critic_obs.shape[-1]}"
      )
    return self.value_head(self.trunk(critic_obs))


class DreamWaQPolicy(nn.Module):
  """Deterministic inference wrapper: actor history only.

  The forward pass touches ``obs["actor"]`` (225) and nothing else, so play and
  deployment code cannot accidentally read ``v_t``, ``d_t``, or ``h_t``.
  CENet runs deterministically (``z = mu``) and ``v_input`` is always ``v_hat``.
  """

  def __init__(
    self,
    cenet: CENet,
    actor: DreamWaQActor,
    cfg: DreamWaQActorCriticCfg,
  ) -> None:
    super().__init__()
    self.cenet = cenet
    self.actor = actor
    self.cfg = cfg

  @property
  def output_std(self) -> torch.Tensor:
    return self.actor.std.detach()

  def forward(self, obs) -> torch.Tensor:
    obs_history = obs["actor"] if not torch.is_tensor(obs) else obs
    if obs_history.shape[-1] != self.cfg.history_dim:
      raise ValueError(
        f"DreamWaQPolicy expects {self.cfg.history_dim} history inputs, "
        f"got {obs_history.shape[-1]}"
      )
    cenet_out = self.cenet(obs_history, deterministic=True)
    obs_current = current_frame_from_history(
      obs_history, history_length=self.cfg.history_dim // self.cfg.obs_dim
    )
    return self.actor(obs_current, cenet_out.velocity, cenet_out.z)


__all__ = [
  "CENet",
  "CENetCfg",
  "CENetOutput",
  "DreamWaQActor",
  "DreamWaQActorCriticCfg",
  "DreamWaQCritic",
  "DreamWaQDistribution",
  "DreamWaQPolicy",
]
