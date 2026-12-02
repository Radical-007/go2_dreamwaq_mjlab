"""Project boundary and standalone migration behavior."""
import ast
import importlib.util
import sys
import unittest
from pathlib import Path
from go2_dreamwaq.registry import TASK_ID, list_tasks, load_env_cfg, load_rl_cfg
from go2_dreamwaq.env_cfg import make_env_cfg, configure_dreamwaq_randomization_stage


class StandaloneTests(unittest.TestCase):
  def test_only_adaboot_task_is_supported(self):
    self.assertEqual(list_tasks(), [TASK_ID])
    self.assertEqual(load_rl_cfg().algorithm.adaboot_mode, "adaptive")
    with self.assertRaises(ValueError):
      load_env_cfg("Unitree-Go2-DreamWaQ-Flat")

  def test_configs_are_independent_and_play_has_no_progression(self):
    first = load_env_cfg()
    first.commands["twist"].ranges.lin_vel_x = (0, 0)
    self.assertEqual(load_env_cfg().commands["twist"].ranges.lin_vel_x, (-.5, 1.0))
    play = load_env_cfg(play=True)
    self.assertFalse(play.curriculum)
    self.assertNotIn("external_force", play.events)
    self.assertFalse(play.observations["actor"].enable_corruption)

  def test_stage_switch_retains_explicit_event_override(self):
    cfg = make_env_cfg(stage=3)
    cfg.events["foot_friction"].params["ranges"] = (.8, .9)
    configure_dreamwaq_randomization_stage(cfg, 1)
    self.assertEqual(cfg.events["foot_friction"].params["ranges"], (.8, .9))

  def test_reward_profiles_have_no_inherited_weights(self):
    paper = make_env_cfg(reward_profile="paper")
    self.assertEqual(paper.rewards["foot_gait"].weight, 0)
    self.assertEqual(paper.rewards["angular_momentum"].weight, 0)
    stock = make_env_cfg(reward_profile="stock")
    self.assertEqual(stock.rewards["foot_gait"].weight, .5)
    with self.assertRaises(ValueError):
      make_env_cfg(reward_profile="missing")

  def test_no_parent_project_imports_in_runtime_sources(self):
    import go2_dreamwaq
    source = Path(go2_dreamwaq.__file__).parent
    for path in source.rglob("*.py"):
      for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
          names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
          names = [node.module or ""]
        else:
          continue
        self.assertFalse(any(n == "src" or n.startswith("src.") for n in names), path)
    self.assertNotIn("src.tasks", sys.modules)

  def test_preview_uses_training_proportions(self):
    path = Path(__file__).resolve().parents[1] / "scripts/visualize_terrain.py"
    spec = importlib.util.spec_from_file_location("terrain_preview", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    self.assertEqual(set(module.ROBOT_CFG_GETTERS), {"None", "Unitree Go2"})
    cfg = module.make_dreamwaq_terrain_generator_cfg()
    self.assertEqual([c.proportion for c in cfg.sub_terrains.values()], [1, 1, 2, 2, 1, 1])


if __name__ == "__main__":
  unittest.main()
