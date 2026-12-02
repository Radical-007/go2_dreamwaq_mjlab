"""RL configuration for the Go2 DreamWaQ task.

DreamWaQ-specific knobs live on subclasses of the stock RSL-RL config objects.
``scripts/train.py`` declares ``agent`` as the base runner config, but tyro
keeps the concrete subclass instance, so these fields reach the runner through
``asdict``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Tuple

from mjlab.rl import (
  RslRlModelCfg,
  RslRlOnPolicyRunnerCfg,
  RslRlPpoAlgorithmCfg,
)


@dataclass
class DreamWaQPpoAlgorithmCfg(RslRlPpoAlgorithmCfg):
  """PPO plus CENet supervision and AdaBoot switches."""

  class_name: str = "go2_dreamwaq.rl.ppo.DreamWaQPPO"

  cenet_beta: float = 1e-3
  """KL weight.  Provisional value, not a published DreamWaQ number."""

  cenet_logvar_clip: Tuple[float, float] = (-8.0, 8.0)
  """Clamp applied before ``exp`` in the reparameterization and the KL."""

  cenet_velocity_weight: float = 1.0
  """Weight of ``L_vel = MSE(v_hat, v_true)``."""

  cenet_recon_weight: float = 1.0
  """Weight of the next-frame reconstruction loss."""

  adaboot_mode: Literal["fixed_0", "fixed_1", "adaptive"] = "adaptive"
  """Velocity-source switch: ``fixed_0`` uses true velocity only, ``fixed_1`` always
  bootstraps from the CENet estimate, ``adaptive`` uses the reward CV rule."""

  adaboot_window: int = 50
  """Number of completed episodes kept for the CV statistic."""

  adaboot_min_episodes: int = 5
  """Minimum completed episodes before ``p_boot`` leaves zero."""


@dataclass
class DreamWaQRunnerCfg(RslRlOnPolicyRunnerCfg):
  algorithm: DreamWaQPpoAlgorithmCfg = field(
    default_factory=DreamWaQPpoAlgorithmCfg
  )
  obs_groups: dict[str, tuple[str, ...]] = field(
    default_factory=lambda: {"actor": ("actor",), "critic": ("critic",)}
  )
  experiment_name: str = "go2_dreamwaq"
  save_interval: int = 100
  num_steps_per_env: int = 24
  max_iterations: int = 10001
  logger: Literal["wandb", "tensorboard"] = "tensorboard"


def unitree_go2_dreamwaq_ppo_runner_cfg(
  adaboot_mode: Literal["fixed_0", "fixed_1", "adaptive"] = "adaptive",
) -> DreamWaQRunnerCfg:
  """Create the RL runner configuration for the Go2 DreamWaQ task.

  Args:
    adaboot_mode: Defaults to ``adaptive`` for the single AdaBoot task.
  """
  return DreamWaQRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=False,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "scalar",
      },
    ),
    critic=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=False,
    ),
    algorithm=DreamWaQPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.01,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=1.0e-3,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
      cenet_beta=1e-3,
      cenet_logvar_clip=(-8.0, 8.0),
      cenet_velocity_weight=1.0,
      cenet_recon_weight=1.0,
      adaboot_mode=adaboot_mode,
      adaboot_window=50,
      adaboot_min_episodes=5,
    ),
  )


__all__ = [
  "DreamWaQPpoAlgorithmCfg",
  "DreamWaQRunnerCfg",
  "unitree_go2_dreamwaq_ppo_runner_cfg",
]
