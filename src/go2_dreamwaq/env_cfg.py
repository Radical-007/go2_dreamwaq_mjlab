"""Complete Go2 DreamWaQ environment: no generic robot/task config inheritance.

Geometry: terrain.py; command behavior: commands.py; progression: curriculum.py;
reward formulas: rewards.py; reward weights: rewards.yaml.
"""
from __future__ import annotations
import copy
import math
from pathlib import Path
from typing import Any
import yaml
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg, GridPatternCfg, ObjRef, RayCastSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig
from .assets.go2.robot import get_go2_robot_cfg
from .commands import DreamWaQVelocityCommandCfg
from .curriculum import DreamWaQCurriculumSettings, DreamWaQProgressMetric, dreamwaq_terrain_levels
from .env_terms import apply_external_force_torque_window, external_disturbance, illegal_contact
from .terrain import make_dreamwaq_terrain_generator_cfg
from . import rewards as reward_funcs

# Domain randomization ranges for this task.
_FRICTION_RANGE = (0.6, 1.2)
_PAYLOAD_RANGE = (-0.5, 1.0)  # kg added to base_link.
_PD_SCALE_RANGE = (0.95, 1.05)
# External force is applied in the world frame to base_link for a short window.
_FORCE_RANGE = (-40.0, 40.0)  # N per component.
_TORQUE_RANGE = (0.0, 0.0)  # Force only; no torque.
_FORCE_DURATION_S = (0.5, 1.5)
_FORCE_COOLDOWN_S = (4.0, 6.0)
# Actor observation noise is half of the stock mjlab noise during the first runs.
_ACTOR_NOISE_SCALE = 0.5

# Randomization stages; reset poses and command sampling remain randomized.
#   0: no randomization, no observation noise         (initial debugging)
#   1: friction + payload + base COM                  (Rough, no external force)
#   2: + external force and actor observation noise
#   3: + PD gains, encoder bias, push-by-velocity     (full mild randomization)
_STAGE_EVENTS: dict[int, tuple[str, ...]] = {
  0: (),
  1: ("foot_friction", "base_payload", "base_com"),
  2: ("foot_friction", "base_payload", "base_com", "external_force"),
  3: (
    "foot_friction",
    "base_payload",
    "base_com",
    "external_force",
    "actuator_gains",
    "encoder_bias",
    "push_robot",
  ),
}
_RANDOMIZATION_EVENTS = tuple(_STAGE_EVENTS[3])
_MAX_STAGE = max(_STAGE_EVENTS)


def _resolve_stage(randomize: bool | None, stage: int | None, play: bool) -> int:
  if stage is not None:
    if stage not in _STAGE_EVENTS:
      raise ValueError(f"randomization stage must be 0..{_MAX_STAGE}, got {stage}")
    return stage
  if randomize is False:
    return 0
  if randomize is True:
    return _MAX_STAGE
  return 0 if play else _MAX_STAGE


def _apply_randomization_stage(cfg: ManagerBasedRlEnvCfg, stage: int) -> None:
  """Keep only the events belonging to ``stage`` and gate actor noise."""
  keep = set(_STAGE_EVENTS[stage])
  for name in _RANDOMIZATION_EVENTS:
    if name not in keep:
      cfg.events.pop(name, None)
  cfg.observations["actor"].enable_corruption = stage >= 2
  # Provenance for the runner's TensorBoard logging; not a dataclass field.
  cfg.dreamwaq_randomization_stage = stage



def _make_events(play: bool = False) -> dict[str, EventTermCfg]:
  events = {
    "reset_base": EventTermCfg(
      func=envs_mdp.reset_root_state_uniform,
      mode="reset",
      params={
        "pose_range": {
          "x": (-0.5, 0.5),
          "y": (-0.5, 0.5),
          "z": (0.0, 0.0),
          "yaw": (-3.14, 3.14),
        },
        "velocity_range": {},
      },
    ),
    "reset_robot_joints": EventTermCfg(
      func=envs_mdp.reset_joints_by_offset,
      mode="reset",
      params={
        "position_range": (-0.0, 0.0),
        "velocity_range": (-0.0, 0.0),
        "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
      },
    ),
    "push_robot": EventTermCfg(
      func=envs_mdp.push_by_setting_velocity,
      mode="interval",
      interval_range_s=(5.0, 6.0),
      params={
        "velocity_range": {
          "x": (-0.5, 0.5),
          "y": (-0.5, 0.5),
          "z": (-0.4, 0.4),
          "roll": (-0.52, 0.52),
          "pitch": (-0.52, 0.52),
          "yaw": (-0.78, 0.78),
        },
      },
    ),
    "foot_friction": EventTermCfg(
      mode="startup",
      func=dr.geom_friction,
      params={
        "asset_cfg": SceneEntityCfg("robot", geom_names=tuple(f"{name}_foot_collision" for name in ("FR", "FL", "RR", "RL"))), 
        "operation": "abs",
        "ranges": _FRICTION_RANGE,
        "shared_random": True,  # All foot geoms share the same friction.
      },
    ),
    "encoder_bias": EventTermCfg(
      mode="startup",
      func=dr.encoder_bias,
      params={
        "asset_cfg": SceneEntityCfg("robot"),
        "bias_range": (-0.015, 0.015),
      },
    ),
    "base_com": EventTermCfg(
      mode="startup",
      func=dr.body_com_offset,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=("base_link",)), 
        "operation": "add",
        "ranges": {
          0: (-0.05, 0.05),
          1: (-0.05, 0.05),
          2: (-0.05, 0.05),
        },
      },
    ),
  }
  events["base_payload"] = EventTermCfg(
    func=dr.body_mass,
    mode="startup",
    params={
      "asset_cfg": SceneEntityCfg("robot", body_names=("base_link",)),
      "operation": "add",
      "distribution": "uniform",
      "ranges": _PAYLOAD_RANGE,
    },
  )
  events["actuator_gains"] = EventTermCfg(
    func=dr.pd_gains,
    mode="startup",
    params={
      "asset_cfg": SceneEntityCfg("robot"),
      "kp_range": _PD_SCALE_RANGE,
      "kd_range": _PD_SCALE_RANGE,
      "operation": "scale",
    },
  )
  events["external_force"] = EventTermCfg(
    func=apply_external_force_torque_window,
    mode="step",
    params={
      "asset_cfg": SceneEntityCfg("robot", body_names=("base_link",)),
      "force_range": _FORCE_RANGE,
      "torque_range": _TORQUE_RANGE,
      "duration_s": _FORCE_DURATION_S,
      "cooldown_s": _FORCE_COOLDOWN_S,
    },
  )


  if play:
    events.pop("push_robot", None)
    events["randomize_terrain"] = EventTermCfg(func=envs_mdp.randomize_terrain, mode="reset", params={})
  return events


def _make_reward_bindings() -> dict[str, RewardTermCfg]:
  rewards = {
    "track_linear_velocity": RewardTermCfg(
      func=reward_funcs.track_linear_velocity,
      weight=0.0,
      params={"command_name": "twist", "std": math.sqrt(0.25)},
    ),
    "track_angular_velocity": RewardTermCfg(
      func=reward_funcs.track_angular_velocity,
      weight=0.0,
      params={"command_name": "twist", "std": math.sqrt(0.5)},
    ),
    "body_orientation_l2": RewardTermCfg(
      func=reward_funcs.body_orientation_l2,
      weight=0.0,
      params={"asset_cfg": SceneEntityCfg("robot", body_names=("base_link",))}, 
    ),
    "pose": RewardTermCfg(
      func=reward_funcs.variable_posture,
      weight=0.0,
      params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
        "command_name": "twist",
        "std_standing": {'.*(FR|FL|RR|RL)_hip_joint.*': 0.05, '.*(FR|FL|RR|RL)_thigh_joint.*': 0.1, '.*(FR|FL|RR|RL)_calf_joint.*': 0.15}, 
        "std_walking": {'.*(FR|FL|RR|RL)_hip_joint.*': 0.15, '.*(FR|FL|RR|RL)_thigh_joint.*': 0.35, '.*(FR|FL|RR|RL)_calf_joint.*': 0.5}, 
        "std_running": {'.*(FR|FL|RR|RL)_hip_joint.*': 0.15, '.*(FR|FL|RR|RL)_thigh_joint.*': 0.35, '.*(FR|FL|RR|RL)_calf_joint.*': 0.5}, 
        "walking_threshold": 0.1,
        "running_threshold": 1.5,
      },
    ),
    "body_ang_vel": RewardTermCfg(
      func=reward_funcs.body_angular_velocity_penalty,
      weight=0.0,
      params={"asset_cfg": SceneEntityCfg("robot", body_names=("base_link",))}, 
    ),
    "angular_momentum": RewardTermCfg(
      func=reward_funcs.angular_momentum_penalty,
      weight=0.0,
      params={"sensor_name": "robot/root_angmom"},
    ),
    "is_terminated": RewardTermCfg(func=envs_mdp.is_terminated, weight=0.0),
    "joint_acc_l2": RewardTermCfg(func=envs_mdp.joint_acc_l2, weight=0.0),
    "joint_pos_limits": RewardTermCfg(func=envs_mdp.joint_pos_limits, weight=0.0),
    "action_rate_l2": RewardTermCfg(func=envs_mdp.action_rate_l2, weight=0.0),
    "foot_gait": RewardTermCfg(
      func=reward_funcs.feet_gait,
      weight=0.0,
      params={
        "period": 0.6,
        "offset": [0.0, 0.5, 0.5, 0.0],
        "threshold": 0.56,
        "command_threshold": 0.1,
        "command_name": "twist",
        "sensor_name": "feet_ground_contact",
      }
    ),
    "foot_clearance": RewardTermCfg(
      func=reward_funcs.feet_clearance,
      weight=0.0,
      params={
        "target_height": 0.10,
        "command_name": "twist",
        "command_threshold": 0.1,
        "asset_cfg": SceneEntityCfg("robot", site_names=("FR", "FL", "RR", "RL")), 
      },
    ),
    "foot_slip": RewardTermCfg(
      func=reward_funcs.feet_slip,
      weight=0.0,
      params={
        "sensor_name": "feet_ground_contact",
        "command_name": "twist",
        "command_threshold": 0.1,
        "asset_cfg": SceneEntityCfg("robot", site_names=("FR", "FL", "RR", "RL")), 
      },
    ),
    "soft_landing": RewardTermCfg(
      func=reward_funcs.soft_landing,
      weight=0.0,
      params={
        "sensor_name": "feet_ground_contact",
        "command_name": "twist",
        "command_threshold": 0.1,
      },
    ),
    "stand_still": RewardTermCfg(
      func=reward_funcs.stand_still,
      weight=0.0,
      params={
        "command_name": "twist",
        "command_threshold": 0.1,
        "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
      },
    ),
  }
  rewards.update({
    "base_lin_vel_z_l2": RewardTermCfg(func=reward_funcs.base_lin_vel_z_l2, weight=0.0),
    "joint_power": RewardTermCfg(func=reward_funcs.joint_power, weight=0.0),
    "base_height": RewardTermCfg(func=reward_funcs.base_height, weight=0.0, params={"target_height": 0.32}),
    "action_smoothness_second_order": RewardTermCfg(func=reward_funcs.action_smoothness_second_order, weight=0.0),
    "power_distribution": RewardTermCfg(func=reward_funcs.power_distribution, weight=0.0),
    "stand_still_velocity": RewardTermCfg(func=reward_funcs.stand_still_velocity, weight=0.0),
    "feet_air_time": RewardTermCfg(func=reward_funcs.feet_air_time, weight=0.0),
  })
  return rewards


REWARD_TABLE_PATH = Path(__file__).with_name("rewards.yaml")

def load_reward_table(
  path: str | Path = REWARD_TABLE_PATH,
  profile: str | None = None,
) -> dict[str, Any]:
  """Read the YAML and return ``{"profile", "terms", "safety"}``.

  Args:
    profile: Profile name to use.  Defaults to the file's ``active`` entry.
  """
  table = yaml.safe_load(Path(path).read_text())
  if not isinstance(table, dict):
    raise ValueError(f"{path} is not a reward-table mapping")

  profiles = table.get("profiles") or {}
  resolved = profile or table.get("active")
  if resolved not in profiles:
    raise ValueError(
      f"reward profile {resolved!r} not found in {path}; "
      f"available: {sorted(profiles)}"
    )

  terms = profiles[resolved] or {}
  if not terms:
    raise ValueError(f"reward profile {resolved!r} in {path} is empty")

  return {
    "profile": resolved,
    "terms": terms,
    "safety": table.get("safety") or {},
  }

def apply_reward_table(
  cfg: ManagerBasedRlEnvCfg,
  path: str | Path = REWARD_TABLE_PATH,
  profile: str | None = None,
) -> str:
  """Apply a profile onto ``cfg.rewards`` in place; return the profile name.

  Unknown reward names fail explicitly.
  Terms present on the task but absent from the profile are zeroed, and their
  names are recorded on ``cfg.dreamwaq_disabled_rewards`` for logging.
  """
  table = load_reward_table(path, profile)
  terms: dict[str, Any] = table["terms"]
  safety: dict[str, Any] = table["safety"]

  for name, spec in terms.items():
    if not isinstance(spec, dict) or "weight" not in spec:
      raise ValueError(f"reward term {name!r} needs a 'weight' entry")
    term = cfg.rewards.get(name)
    if term is None:
      raise KeyError(f"Unknown reward term {name!r}; add its binding in env_cfg.py")
    term.weight = float(spec["weight"])
    extra = spec.get("params") or {}
    if extra:
      if term.params is None:
        term.params = dict(extra)
      else:
        term.params.update(extra)

  for name, weight in safety.items():
    if name in cfg.rewards:
      cfg.rewards[name].weight = float(weight)

  kept = set(terms) | set(safety)
  disabled = [name for name in cfg.rewards if name not in kept]
  for name in disabled:
    cfg.rewards[name].weight = 0.0

  # Provenance for the runner's logging; not dataclass fields.
  cfg.dreamwaq_reward_profile = table["profile"]
  cfg.dreamwaq_disabled_rewards = tuple(disabled)
  return table["profile"]


def make_env_cfg(
  play: bool = False,
  randomize: bool | None = None,
  stage: int | None = None,
  curriculum: bool | None = None,
  reward_profile: str | None = None,
) -> ManagerBasedRlEnvCfg:
  """Build the final Rough environment; play defaults to stage 0 and no progression.

  Explicit stage takes precedence over randomize. Stage 0 retains randomized
  reset poses and sampled commands; it disables domain randomization and noise.
  """
  terrain_scan = RayCastSensorCfg(
    name="terrain_scan",
    frame=ObjRef(type="body", name="base_link", entity="robot"), 
    ray_alignment="yaw",
    pattern=GridPatternCfg(size=(1.6, 1.0), resolution=0.1),
    max_distance=5.0,
    exclude_parent_body=True,
    debug_vis=True,
    viz=RayCastSensorCfg.VizCfg(show_normals=True),
  )

  foot_names = ("FR", "FL", "RR", "RL")
  site_names = ("FR", "FL", "RR", "RL")
  geom_names = tuple(f"{name}_foot_collision" for name in foot_names)

  feet_ground_cfg = ContactSensorCfg(
    name="feet_ground_contact",
    primary=ContactMatch(mode="geom", pattern=geom_names, entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
  )
  nonfoot_ground_cfg = ContactSensorCfg(
    name="nonfoot_ground_touch",
    primary=ContactMatch(
      mode="geom",
      entity="robot",
      # Grab all collision geoms...
      pattern=r".*_collision\d*$",
      # Except for the foot geoms.
      exclude=tuple(geom_names),
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )

  commands = {"twist": DreamWaQVelocityCommandCfg(
    entity_name="robot", resampling_time_range=(3.0, 8.0), rel_standing_envs=0.0,
    heading_command=True, heading_control_stiffness=0.5, debug_vis=True,
    ranges=DreamWaQVelocityCommandCfg.Ranges(lin_vel_x=(-0.5, 1.0), lin_vel_y=(-0.5, 0.5),
                                           ang_vel_z=(-0.6, 0.6), heading=(-math.pi, math.pi)),
    zero_probability=0.03, stairs_straight_probability=0.05,
    stairs_up_speed=(-0.3, 0.5), stairs_down_speed=(-0.3, 0.5),
  )}


  actor_terms = {
    "base_ang_vel": ObservationTermCfg(
      func=envs_mdp.builtin_sensor,
      params={"sensor_name": "robot/imu_ang_vel"},
      noise=Unoise(n_min=-0.2 * _ACTOR_NOISE_SCALE, n_max=0.2 * _ACTOR_NOISE_SCALE),
    ),
    "projected_gravity": ObservationTermCfg(
      func=envs_mdp.projected_gravity,
      noise=Unoise(
        n_min=-0.05 * _ACTOR_NOISE_SCALE, n_max=0.05 * _ACTOR_NOISE_SCALE
      ),
    ),
    "command": ObservationTermCfg(
      func=envs_mdp.generated_commands,
      params={"command_name": "twist"},
    ),
    "joint_pos": ObservationTermCfg(
      func=envs_mdp.joint_pos_rel,
      noise=Unoise(
        n_min=-0.01 * _ACTOR_NOISE_SCALE, n_max=0.01 * _ACTOR_NOISE_SCALE
      ),
    ),
    "joint_vel": ObservationTermCfg(
      func=envs_mdp.joint_vel_rel,
      noise=Unoise(n_min=-1.5 * _ACTOR_NOISE_SCALE, n_max=1.5 * _ACTOR_NOISE_SCALE),
    ),
    "actions": ObservationTermCfg(func=envs_mdp.last_action),
  }

  critic_terms = copy.deepcopy(actor_terms)
  critic_terms.update(
    {
      "base_lin_vel": ObservationTermCfg(
        func=envs_mdp.builtin_sensor,
        params={"sensor_name": "robot/imu_lin_vel"},
      ),
      "external_disturbance": ObservationTermCfg(
        func=external_disturbance,
        params={
          "asset_cfg": SceneEntityCfg(
            "robot",
            body_names=("base_link",),
          )
        },
      ),
      "height_scan": ObservationTermCfg(
        func=envs_mdp.height_scan,
        params={"sensor_name": "terrain_scan"},
        scale=1 / terrain_scan.max_distance,
      ),
    }
  )

  observations = {}
  observations["actor"] = ObservationGroupCfg(
    terms=actor_terms,
    concatenate_terms=True,
    enable_corruption=not play,
    history_length=5,
    flatten_history_dim=True,
  )
  observations["critic"] = ObservationGroupCfg(
    terms=critic_terms,
    concatenate_terms=True,
    enable_corruption=False,
    history_length=0,
    flatten_history_dim=True,
  )

  use_curriculum = (not play) if curriculum is None else curriculum
  metrics = {"mean_action_acc": MetricsTermCfg(func=envs_mdp.mean_action_acc)}
  if not play:
    metrics["terrain_progress"] = MetricsTermCfg(func=DreamWaQProgressMetric,
      params={"settings": DreamWaQCurriculumSettings()})
  terrain_generator = make_dreamwaq_terrain_generator_cfg()
  if play:
    terrain_generator.border_width = 10.0
    commands["twist"].rotation_probability = 0.0
    commands["twist"].stairs_straight_probability = 0.0
  cfg = ManagerBasedRlEnvCfg(
    scene=SceneCfg(entities={"robot": get_go2_robot_cfg()},
      terrain=TerrainEntityCfg(terrain_type="generator", terrain_generator=terrain_generator,
                               max_init_terrain_level=0),
      sensors=(terrain_scan, feet_ground_cfg, nonfoot_ground_cfg), num_envs=1, extent=2.0),
    observations=observations,
    actions={"joint_pos": JointPositionActionCfg(entity_name="robot", actuator_names=(".*",),
                                                 scale=0.25, use_default_offset=True)},
    commands=commands, events=_make_events(play), rewards=_make_reward_bindings(),
    terminations={
      "time_out": TerminationTermCfg(func=envs_mdp.time_out, time_out=True),
      "fell_over": TerminationTermCfg(func=envs_mdp.bad_orientation, params={"limit_angle": math.radians(70.0)}),
      "illegal_contact": TerminationTermCfg(func=illegal_contact,
        params={"sensor_name": "nonfoot_ground_touch", "force_threshold": 10.0}),
    },
    curriculum=({"terrain_levels": CurriculumTermCfg(func=dreamwaq_terrain_levels)} if use_curriculum else {}),
    metrics=metrics,
    viewer=ViewerConfig(origin_type=ViewerConfig.OriginType.ASSET_BODY, entity_name="robot",
                        body_name="base_link", distance=1.5, elevation=-10.0, azimuth=90.0),
    sim=SimulationCfg(nconmax=35, njmax=1500, contact_sensor_maxmatch=500,
      mujoco=MujocoCfg(timestep=0.005, iterations=10, ls_iterations=20, ccd_iterations=500)),
    decimation=4, episode_length_s=int(1e9) if play else 20.0,
  )
  apply_reward_table(cfg, profile=reward_profile)
  _apply_randomization_stage(cfg, _resolve_stage(randomize, stage, play))
  cfg.dreamwaq_curriculum = use_curriculum
  return cfg


def configure_dreamwaq_randomization_stage(cfg: ManagerBasedRlEnvCfg, stage: int) -> None:
  """Apply a startup CLI stage without rebuilding terrain, rewards or CLI overrides."""
  if stage not in _STAGE_EVENTS:
    raise ValueError(f"randomization stage must be 0..{_MAX_STAGE}, got {stage}")
  templates = _make_events()
  for name in _STAGE_EVENTS[stage]:
    if name not in cfg.events:
      cfg.events[name] = copy.deepcopy(templates[name])
  _apply_randomization_stage(cfg, stage)
