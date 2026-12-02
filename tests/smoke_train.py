"""Integration check: python tests/smoke_train.py --output /tmp/go2-smoke."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import argparse
from dataclasses import asdict
import torch
import warp as wp
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from go2_dreamwaq.env_cfg import make_env_cfg
from go2_dreamwaq.rl_cfg import unitree_go2_dreamwaq_ppo_runner_cfg
from go2_dreamwaq.rl.runner import DreamWaQOnPolicyRunner
from go2_dreamwaq.curriculum import get_progress


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--checkpoint", type=Path)
  parser.add_argument("--device", default="cpu")
  args = parser.parse_args()
  args.output.mkdir(parents=True, exist_ok=True)
  wp.config.kernel_cache_dir = str(args.output / "warp-cache")
  torch.set_num_threads(2)
  cfg = make_env_cfg(stage=1)
  cfg.scene.num_envs = 6
  cfg.seed = 42
  cfg.scene.terrain.terrain_generator.seed = 42
  cfg.scene.sensors[0].debug_vis = False
  raw = ManagerBasedRlEnv(cfg=cfg, device=args.device)
  env = RslRlVecEnvWrapper(raw)
  try:
    obs = env.get_observations()
    assert obs["actor"].shape == (6, 225)
    assert obs["critic"].shape == (6, 238)
    agent = unitree_go2_dreamwaq_ppo_runner_cfg()
    agent.num_steps_per_env = 8
    agent.algorithm.num_learning_epochs = 1
    agent.algorithm.num_mini_batches = 2
    runner = DreamWaQOnPolicyRunner(env, asdict(agent), str(args.output / "training"), args.device)
    if args.checkpoint:
      runner.load(str(args.checkpoint), map_location=args.device)
      print("OLD_CHECKPOINT_OK", args.checkpoint.name)
    runner.add_git_repo_to_log(__file__)
    runner.learn(1)
    assert all(torch.isfinite(p).all() for p in runner.alg.actor.parameters())
    assert all(torch.isfinite(p).all() for p in runner.alg.cenet.parameters())
    for key, value in runner.alg.metrics.items():
      assert torch.isfinite(torch.as_tensor(value)).all(), (key, value)
    # mjlab sensor buffers first allocated during rollout are inference tensors.
    with torch.inference_mode():
      env.reset()
    progress = get_progress(raw)
    before = progress.state_dict()
    snapshot = args.output / "roundtrip.pt"
    runner.save(str(snapshot))
    policy = runner.get_inference_policy()
    history = env.get_observations()["actor"].clone()
    with torch.no_grad():
      expected = policy({"actor": history}).clone()
    restored = DreamWaQOnPolicyRunner(env, asdict(agent), device=args.device)
    restored.load(str(snapshot), map_location=args.device)
    with torch.no_grad():
      actual = restored.get_inference_policy()({"actor": history})
    torch.testing.assert_close(actual, expected)
    for name in ("attempts", "successes", "failures"):
      torch.testing.assert_close(progress.state_dict()[name], before[name])
    assert restored.current_learning_iteration == runner.current_learning_iteration
    assert list(restored.alg._episode_returns) == list(runner.alg._episode_returns)
    assert "src.tasks" not in sys.modules
    print("SMOKE_OK: 225/238 observations; finite PPO/CENet; reset; checkpoint; inference")
  finally:
    env.close()


if __name__ == "__main__":
  main()
