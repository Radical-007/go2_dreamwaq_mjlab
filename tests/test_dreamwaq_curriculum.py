"""Behavioral checks for command coverage, geometry-relative rewards and curricula.

Run from this project: PYTHONPATH=src python -m unittest discover -s tests -v
"""

import copy
import math
import unittest
from types import SimpleNamespace as NS

import torch

from go2_dreamwaq.env_cfg import (
  _STAGE_EVENTS,
  configure_dreamwaq_randomization_stage,
  make_env_cfg,
)
from go2_dreamwaq.commands import DreamWaQVelocityCommandCfg
from go2_dreamwaq.curriculum import (
  DreamWaQCurriculumSettings, DreamWaQTerrainProgress,
)
from go2_dreamwaq.terrain import sample_ground
from go2_dreamwaq.rewards import base_height, feet_clearance
from go2_dreamwaq.rewards import stand_still_velocity


class Scene(dict):
  pass


def fake_env(repeats=1):
  cfg = make_env_cfg(stage=0)
  generator = cfg.scene.terrain.terrain_generator
  names = tuple(generator.sub_terrains)
  proportions = torch.tensor([cfg.proportion for cfg in generator.sub_terrains.values()])
  edges = proportions.cumsum(0) / proportions.sum()
  columns = []
  for i in range(len(names)):
    lower = 0.0 if i == 0 else float(edges[i - 1])
    columns.append(min(generator.num_cols - 1, int((lower + float(edges[i])) * .5 * generator.num_cols)))
  n = len(generator.sub_terrains) * repeats
  origins = torch.zeros(5, generator.num_cols, 3)
  origins[:, :, 0] = torch.arange(generator.num_cols) * 10
  types = torch.tensor(columns).repeat_interleave(repeats)
  terrain = NS(cfg=NS(terrain_generator=generator), terrain_types=types,
               terrain_levels=torch.zeros(n, dtype=torch.long), terrain_origins=origins,
               env_origins=origins[0, types].clone())
  pos = terrain.env_origins.clone()
  pos[:, 2] = 0.32
  quat = torch.zeros(n, 4)
  quat[:, 0] = 1
  body = NS(root_link_pos_w=pos, root_link_quat_w=quat, heading_w=torch.zeros(n),
            root_link_lin_vel_b=torch.zeros(n, 3), root_link_ang_vel_b=torch.zeros(n, 3),
            site_pos_w=pos[:, None, :].repeat(1, 4, 1),
            site_lin_vel_w=torch.zeros(n, 4, 3))
  hits = pos[:, None, :].clone()
  hits[..., 2] = 0
  normals = torch.zeros_like(hits)
  normals[..., 2] = 1
  scan = NS(distances=torch.ones(n, 1), hit_pos_w=hits, normals_w=normals)
  scene = Scene(robot=NS(data=body), terrain_scan=NS(data=scan),
                feet_ground_contact=NS(data=NS(found=torch.ones(n, 4, 1, dtype=torch.bool))))
  scene.terrain = terrain
  scene.env_origins = terrain.env_origins
  cmd = torch.zeros(n, 3)
  env = NS(scene=scene, num_envs=n, device="cpu", step_dt=0.02, cfg=cfg,
           command_manager=NS(get_command=lambda _: cmd),
           termination_manager=NS(terminated=torch.zeros(n, dtype=torch.bool)))
  return env, body, cmd


class ConfigurationTests(unittest.TestCase):
  def test_actor_observation_has_no_privileged_terrain_or_true_velocity(self):
    cfg = make_env_cfg()
    self.assertEqual(set(cfg.observations["actor"].terms), {
      "base_ang_vel", "projected_gravity", "command", "joint_pos", "joint_vel", "actions"
    })
    self.assertTrue({"base_lin_vel", "external_disturbance", "height_scan"}.issubset(
      cfg.observations["critic"].terms
    ))

  def test_deployment_policy_needs_only_actor_history_and_ignores_critic(self):
    from go2_dreamwaq.rl.models import (
      CENet, DreamWaQActor, DreamWaQActorCriticCfg, DreamWaQPolicy,
    )
    cfg = DreamWaQActorCriticCfg()
    policy = DreamWaQPolicy(CENet(), DreamWaQActor(cfg), cfg).eval()
    history = torch.randn(2, 225)
    with torch.no_grad():
      action = policy({"actor": history})
      extra = policy({"actor": history, "critic": torch.full((2, 238), float("nan")),
                      "terrain_scan": torch.full((2, 187), float("nan"))})
    self.assertEqual(tuple(action.shape), (2, 12))
    self.assertTrue(torch.isfinite(action).all())
    torch.testing.assert_close(action, extra)

  def test_random_rough_geometry_gets_higher_with_difficulty_without_mutating_preset(self):
    import mujoco
    import numpy as np
    cfg = make_env_cfg().scene.terrain.terrain_generator.sub_terrains["random_rough"]
    heights = []
    for difficulty in (0.0, 1.0):
      spec = mujoco.MjSpec()
      spec.worldbody.add_body(name="terrain")
      output = cfg.function(difficulty, spec, np.random.default_rng(42))
      heights.append(output.geometries[0].hfield.size[2])
    self.assertGreater(heights[1], 3 * heights[0])
    self.assertEqual(cfg.noise_range, (-.04, .04))

  def test_train_cli_parses_stage_and_nested_curriculum_overrides(self):
    import mjlab
    import tyro
    from scripts.train import TrainConfig
    from go2_dreamwaq.rl_cfg import unitree_go2_dreamwaq_ppo_runner_cfg
    default = TrainConfig(env=make_env_cfg(),
                          agent=unitree_go2_dreamwaq_ppo_runner_cfg())
    parsed = tyro.cli(TrainConfig, default=default, config=mjlab.TYRO_FLAGS, args=[
      "--randomization-stage", "1", "--env.scene.num-envs", "12",
      "--env.metrics.terrain-progress.params.settings.rough-up", "0.85",
    ])
    self.assertEqual(parsed.randomization_stage, 1)
    self.assertEqual(parsed.env.scene.num_envs, 12)
    self.assertEqual(parsed.env.metrics["terrain_progress"].params["settings"].rough_up, .85)

  def test_stage_can_be_changed_both_directions_without_losing_overrides(self):
    cfg = make_env_cfg(stage=0)
    cfg.scene.num_envs = 17
    cfg.rewards["pose"].weight = 0.23
    for stage in (3, 1, 2, 0):
      configure_dreamwaq_randomization_stage(cfg, stage)
      actual = set(cfg.events) & set(_STAGE_EVENTS[3])
      self.assertEqual(actual, set(_STAGE_EVENTS[stage]))
      self.assertEqual(cfg.observations["actor"].enable_corruption, stage >= 2)
      self.assertEqual(cfg.scene.num_envs, 17)
      self.assertEqual(cfg.rewards["pose"].weight, 0.23)
      self.assertEqual(cfg.terminations["illegal_contact"].params["force_threshold"], 10)
    with self.assertRaises(ValueError):
      configure_dreamwaq_randomization_stage(cfg, 4)

  def test_six_families_five_levels_and_augmented_paper_rewards(self):
    cfg = make_env_cfg()
    generator = cfg.scene.terrain.terrain_generator
    self.assertEqual((generator.num_cols, generator.num_rows), (8, 5))
    self.assertEqual([v.proportion for v in generator.sub_terrains.values()],
                     [1.0, 1.0, 2.0, 2.0, 1.0, 1.0])
    edges = torch.tensor([v.proportion for v in generator.sub_terrains.values()]).cumsum(0) / 8
    family = torch.searchsorted(edges, torch.arange(8).float() / 8 + .001, right=True)
    self.assertEqual(torch.bincount(family, minlength=6).tolist(), [1, 1, 2, 2, 1, 1])
    self.assertEqual(cfg.scene.terrain.max_init_terrain_level, 0)
    for name, value in dict(pose=.3, foot_slip=-.1, soft_landing=-5e-4,
                            stand_still=-.3, foot_gait=0.0,
                            stand_still_velocity=-1.0).items():
      self.assertEqual(cfg.rewards[name].weight, value)
    self.assertEqual(cfg.rewards["stand_still_velocity"].params["yaw_weight"], .25)
    self.assertEqual(set(cfg.curriculum), {"terrain_levels"})
    self.assertEqual(cfg.rewards["base_height"].params["sensor_name"], "terrain_scan")
    flat = make_env_cfg(curriculum=False)
    self.assertFalse(flat.curriculum)
    self.assertIn("terrain_progress", flat.metrics)


class RewardTests(unittest.TestCase):
  def test_zero_command_penalizes_body_drift_but_motion_commands_disable_it(self):
    env, body, command = fake_env()
    body.root_link_lin_vel_b[:, 0] = 0.2
    body.root_link_ang_vel_b[:, 2] = 0.4
    cost = stand_still_velocity(env, "twist")
    torch.testing.assert_close(cost, torch.full((env.num_envs,), .04 + .25 * .16))
    command[:, 0] = .2
    self.assertTrue((stand_still_velocity(env, "twist") == 0).all())

  def test_height_and_clearance_are_invariant_to_world_translation(self):
    env, body, _ = fake_env()
    body.site_pos_w[..., :2] = body.root_link_pos_w[:, None, :2]
    body.site_pos_w[..., 2] = 0.08
    body.site_lin_vel_w[..., 0] = .4
    a = base_height(env, target_height=.32, sensor_name="terrain_scan")
    b = feet_clearance(env, target_height=.10, square_error=True, sensor_name="terrain_scan")
    body.root_link_pos_w[:, 2] += 2.5
    body.site_pos_w[..., 2] += 2.5
    env.scene["terrain_scan"].data.hit_pos_w[..., 2] += 2.5
    torch.testing.assert_close(a, base_height(env, target_height=.32, sensor_name="terrain_scan"))
    torch.testing.assert_close(b, feet_clearance(env, target_height=.10, square_error=True,
                                              sensor_name="terrain_scan"))

  def test_missing_rays_never_create_nan_or_world_zero_penalty(self):
    env, body, _ = fake_env()
    env.scene["terrain_scan"].data.distances[:] = -1
    height, _, valid = sample_ground(env, body.root_link_pos_w[:, None, :])
    self.assertFalse(valid.any())
    self.assertTrue(torch.isfinite(height).all())
    self.assertTrue((base_height(env, .32, sensor_name="terrain_scan") == 0).all())


class CurriculumTests(unittest.TestCase):
  def setUp(self):
    self.env, self.body, self.command = fake_env()
    self.state = DreamWaQTerrainProgress(self.env, DreamWaQCurriculumSettings())
    self.ids = torch.arange(6)

  def seed_completed(self):
    self.state.samples[:] = 1000
    self.state.mode_time[:, 0] = 10
    self.state.mode_good[:, 0] = 8
    self.state.outward_expected[:] = 4

  def test_rough_uses_strict_cumulative_half_tile_distance(self):
    self.seed_completed()
    self.state.distance[1] = 4
    up, _, _, _ = self.state.decisions(self.ids)
    self.assertFalse(up[1])
    self.state.distance[1] = 4.01
    up, _, _, _ = self.state.decisions(self.ids)
    self.assertTrue(up[1])

  def test_rough_counts_cumulative_path_even_when_returning_to_start(self):
    start = float(self.body.root_link_pos_w[1, 0])
    for direction in (1, -1) * 12:
      self.command[:, 0] = .4 * direction
      self.body.root_link_lin_vel_b[:, 0] = .4 * direction
      for _ in range(5):
        self.body.root_link_pos_w[:, 0] += .04 * direction
        self.state.observe()
    self.assertLess(abs(float(self.body.root_link_pos_w[1, 0]) - start), .01)
    self.assertGreater(float(self.state.distance[1]), 4)
    self.assertTrue(self.state.decisions(self.ids)[0][1])

  def test_failure_overrides_progress_and_flat_is_fixed(self):
    self.seed_completed()
    self.state.distance[:] = 10
    self.state.max_stairs[:] = 5
    self.state.slope_path[:] = 2
    self.env.termination_manager.terminated[1:] = True
    up, down, _, success = self.state.decisions(self.ids)
    self.assertFalse(up.any())
    self.assertTrue(down[1:].all())
    self.assertFalse(down[0])
    self.assertFalse(success[1:].any())

  def test_rotation_and_standing_do_not_fail_translation(self):
    self.state.samples[:] = 100
    self.state.mode_time[:, 1] = 5
    self.state.mode_good[:, 1] = 5
    up, down, eligible, success = self.state.decisions(self.ids)
    self.assertFalse(up.any())
    self.assertFalse(down.any())
    self.assertFalse(eligible[:, 0].any())
    self.assertTrue(success[:, 1].all())

  def test_stall_means_no_stair_progress_despite_sufficient_command(self):
    self.seed_completed()
    self.state.expected[:] = 3.0
    self.state.actual_progress[:] = 0.0
    up, down, eligible, _ = self.state.decisions(self.ids)
    self.assertFalse(up[2:4].any())
    self.assertTrue(down[2:4].all())
    self.assertTrue(eligible[2:4, 0].all())

  def test_stair_stall_uses_actual_vs_expected_projection_not_outward_heading(self):
    self.seed_completed()
    self.state.expected[:] = 3.0
    self.state.actual_progress[:] = 1.0
    self.state.outward_expected[:] = 0.0  # A turn need not point radially outward.
    _, down, _, _ = self.state.decisions(self.ids)
    self.assertTrue(down[2:4].all())
    self.state.actual_progress[:] = 1.06
    _, down, _, _ = self.state.decisions(self.ids)
    self.assertFalse(down[2:4].any())  # ratio == 0.35 is not below the threshold

  def test_direction_projected_progress_tracks_a_turning_command(self):
    self.command[:, 0] = .4
    self.body.root_link_lin_vel_b[:, 0] = .4
    self.state.observe()
    angle = math.pi / 2
    self.body.root_link_quat_w[:, 0] = math.cos(angle / 2)
    self.body.root_link_quat_w[:, 1] = 0
    self.body.root_link_quat_w[:, 2] = 0
    self.body.root_link_quat_w[:, 3] = math.sin(angle / 2)
    self.state.observe()
    torch.testing.assert_close(self.state.expected, torch.full((6,), .016))
    torch.testing.assert_close(self.state.actual_progress, self.state.expected, atol=1e-6, rtol=0)

  def test_both_stair_directions_upgrade_after_three_stable_steps_at_seventy_percent(self):
    self.seed_completed()
    self.state.mode_good[:, 0] = 7.2
    self.state.max_stairs[:] = 3
    self.state.expected[:] = 4.0
    self.state.actual_progress[:] = 4.0
    up, _, _, _ = self.state.decisions(self.ids)
    self.assertTrue(up[2])  # outward from pyramid top: down stairs
    self.assertTrue(up[3])  # outward from inverted bottom: up stairs
    self.state.max_stairs[3] = 2
    self.assertFalse(self.state.decisions(self.ids)[0][3])

  def test_short_platform_only_motion_is_not_a_stair_attempt(self):
    self.seed_completed()
    self.state.expected[:] = 1
    self.state.mode_good[:] = 0
    _, down, eligible, _ = self.state.decisions(self.ids)
    self.assertFalse(eligible[2:4, 0].any())
    self.assertFalse(down[2:4].any())

  def test_counts_use_old_levels_and_highest_level_does_not_wrap(self):
    self.seed_completed()
    self.state.distance[:] = 5
    self.state.max_stairs[:] = 5
    self.state.slope_path[:] = 2
    self.state.expected[:] = 5
    self.state.actual_progress[:] = 5
    self.env.scene.terrain.terrain_levels[:] = 4
    self.state.finish(self.ids, update_levels=True)
    self.assertEqual(int(self.env.scene.terrain.terrain_levels[0]), 0)
    self.assertTrue((self.env.scene.terrain.terrain_levels[1:] == 4).all())
    self.assertEqual(int(self.state.successes[1, 4, 0]), 1)
    self.assertEqual(int(self.state.attempts[1, 0, 0]), 0)
    other = DreamWaQTerrainProgress(self.env, DreamWaQCurriculumSettings())
    other.load_state_dict(copy.deepcopy(self.state.state_dict()))
    torch.testing.assert_close(other.successes, self.state.successes)

  def test_changed_column_layout_resets_old_curriculum_statistics(self):
    saved = self.state.state_dict()
    saved["num_cols"] = 100
    saved["attempts"].fill_(12)
    other = DreamWaQTerrainProgress(self.env, DreamWaQCurriculumSettings())
    self.assertFalse(other.load_state_dict(saved))
    self.assertEqual(int(other.attempts.sum()), 0)

  def test_reset_teleport_and_world_height_do_not_count_as_crossing(self):
    self.command[:, 0] = .4
    self.body.root_link_lin_vel_b[:, 0] = .4
    self.body.root_link_pos_w[:, 0] += 3.0
    self.body.root_link_pos_w[:, 2] += 2.0
    self.state.observe()
    self.assertTrue((self.state.distance == 0).all())
    self.assertTrue((self.state.max_stairs == 0).all())

  def test_stair_crossing_needs_support_and_does_not_accumulate_repeated_risers(self):
    self.command[:, 0] = .4
    self.body.root_link_lin_vel_b[:, 0] = .4
    self.env.scene["feet_ground_contact"].data.found[:] = False
    for _ in range(75):
      self.body.root_link_pos_w[:, 0] += .04
      self.state.observe()
    self.assertTrue((self.state.max_stairs == 0).all())
    self.env.scene["feet_ground_contact"].data.found[:] = True
    for _ in range(8):
      self.state.observe()
    self.assertTrue((self.state.max_stairs[2:4] == 5).all())
    for _ in range(8):
      self.state.observe()
    self.assertTrue((self.state.max_stairs[2:4] == 5).all())

  def test_platform_motion_does_not_count_as_slope_distance(self):
    self.command[:, 0] = .4
    self.body.root_link_lin_vel_b[:, 0] = .4
    for _ in range(10):
      self.body.root_link_pos_w[:, 0] += .02
      self.env.scene["terrain_scan"].data.hit_pos_w[..., 0] = self.body.root_link_pos_w[:, None, 0]
      self.state.observe()
    self.assertTrue((self.state.slope_path == 0).all())
    self.env.scene["terrain_scan"].data.normals_w[..., 0] = .1
    for _ in range(10):
      self.body.root_link_pos_w[:, 0] += .02
      self.env.scene["terrain_scan"].data.hit_pos_w[..., 0] = self.body.root_link_pos_w[:, None, 0]
      self.state.observe()
    self.assertTrue((self.state.slope_path[4:] > .1).all())

  def test_translation_observation_uses_each_step_command(self):
    self.command[:, 0] = .4
    self.body.root_link_lin_vel_b[:, 0] = .4
    self.state.observe()
    self.command[:] = 0
    self.command[:, 2] = .4
    self.body.root_link_lin_vel_b[:] = 0
    self.body.root_link_ang_vel_b[:, 2] = .4
    self.state.observe()
    torch.testing.assert_close(self.state.mode_time[:, 0], torch.full((6,), .02))
    torch.testing.assert_close(self.state.mode_time[:, 1], torch.full((6,), .02))
    torch.testing.assert_close(self.state.mode_good[:, :2], torch.full((6, 2), .02))

  def test_ignoring_small_movement_or_rotation_is_not_tracking(self):
    self.command[:, 0] = .2
    self.state.observe()
    self.assertTrue((self.state.mode_good[:, 0] == 0).all())
    self.command[:, 0] = 0
    self.command[:, 2] = .2
    self.state.observe()
    self.assertTrue((self.state.mode_good[:, 1] == 0).all())

  def test_inference_rollout_buffers_can_be_reset_outside_inference(self):
    with torch.inference_mode():
      self.state.observe()
    self.state.clear(self.ids)
    self.assertTrue((self.state.samples == 0).all())


class CommandTests(unittest.TestCase):
  def test_special_modes_keep_yaw_and_heading_control_cannot_overwrite_rotation(self):
    torch.manual_seed(27)
    env, body, _ = fake_env(repeats=100)
    base = env.cfg.commands["twist"]
    base.zero_probability = 0
    base.rotation_probability = 1
    base.stairs_straight_probability = 1
    body.root_link_pos_w[:, 0] += .2
    command = base.build(env)
    ids = torch.arange(env.num_envs)
    command._resample_command(ids)
    command._update_command()
    self.assertTrue((command.special_mode[:200] == 1).all())
    self.assertTrue((command.command[:200, :2] == 0).all())
    self.assertTrue((command.command[:200, 2].abs() >= .2).all())
    self.assertTrue((command.special_mode[200:400] == 2).all())
    for group in (slice(200, 300), slice(300, 400)):
      speed = command.command[group, 0]
      self.assertTrue(((speed >= -.3) & (speed <= .5)).all())
      self.assertTrue((speed < 0).any())
      self.assertTrue((speed > .4).any())
    sampled_speed = command.command[200:400, 0].clone()
    self.assertTrue((command.command[200:400, 1:] == 0).all())
    self.assertTrue((command.time_left[200:400] == 15).all())
    body.heading_w[200:400] = math.pi / 2
    command._update_command()
    self.assertTrue((command.command[200:400, 0] == 0).all())
    body.heading_w[200:400] = 0
    command._update_command()
    torch.testing.assert_close(command.command[200:400, 0], sampled_speed)

  def test_stair_terrain_types_select_separate_sampling_settings(self):
    env, body, _ = fake_env(repeats=100)
    cfg = env.cfg.commands["twist"]
    cfg.zero_probability = 0
    cfg.stairs_straight_probability = 1
    cfg.stairs_down_speed = (-.45, -.35)
    cfg.stairs_up_speed = (.8, .9)
    body.root_link_pos_w[:, 0] += .2
    command = cfg.build(env)
    command._resample_command(torch.arange(env.num_envs))
    command._update_command()
    self.assertTrue(((command.command[200:300, 0] >= -.45) &
                     (command.command[200:300, 0] <= -.35)).all())
    self.assertTrue(((command.command[300:400, 0] >= .8) &
                     (command.command[300:400, 0] <= .9)).all())

  def test_five_percent_is_conditioned_on_eligible_terrain(self):
    torch.manual_seed(13)
    env, _, _ = fake_env(repeats=3000)
    command = env.cfg.commands["twist"].build(env)
    command._resample_command(torch.arange(env.num_envs))
    rotation = (command.special_mode[:6000] == 1).float().mean().item()
    straight = (command.special_mode[6000:12000] == 2).float().mean().item()
    zero = (command.special_mode == 3).float().mean().item()
    self.assertAlmostEqual(rotation, .05, delta=.015)
    self.assertAlmostEqual(straight, .05, delta=.015)
    self.assertAlmostEqual(zero, .03, delta=.01)
    self.assertTrue((command.command[command.special_mode == 3] == 0).all())
    self.assertFalse(((command.special_mode[12000:] == 1) |
                      (command.special_mode[12000:] == 2)).any())

  def test_command_probabilities_are_disjoint_and_inherited_stand_mask_is_disabled(self):
    cfg = make_env_cfg().commands["twist"]
    self.assertEqual(cfg.zero_probability, .03)
    self.assertEqual(cfg.rotation_probability, .05)
    self.assertEqual(cfg.stairs_straight_probability, .05)
    self.assertEqual(cfg.rel_standing_envs, 0.0)

  def test_all_stair_commands_use_reduced_vx_range(self):
    torch.manual_seed(5)
    env, _, _ = fake_env(repeats=100)
    cfg = env.cfg.commands["twist"]
    cfg.zero_probability = 0
    cfg.rotation_probability = 0
    cfg.stairs_straight_probability = 0
    command = cfg.build(env)
    command._resample_command(torch.arange(env.num_envs))
    masks = __import__("go2_dreamwaq.terrain", fromlist=["terrain_masks"]).terrain_masks(env)
    for name in ("pyramid_stairs", "pyramid_stairs_inv"):
      vx = command.command[masks[name], 0]
      self.assertTrue(((vx >= -.3) & (vx <= .5)).all())
      self.assertTrue((vx < -.2).any())
      self.assertTrue((vx > .4).any())
    self.assertTrue((command.command[masks["flat"], 0] > .5).any())


if __name__ == "__main__":
  unittest.main()
