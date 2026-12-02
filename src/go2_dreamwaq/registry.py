"""Registration and loaders for the one supported project task."""
from mjlab.tasks import registry as _registry
from .env_cfg import make_env_cfg
from .rl_cfg import unitree_go2_dreamwaq_ppo_runner_cfg
from .rl.runner import DreamWaQOnPolicyRunner

TASK_ID = "Unitree-Go2-DreamWaQ-Rough-AdaBoot"

def _validate(task_id):
  if task_id != TASK_ID:
    raise ValueError(f"Only {TASK_ID} is supported; got {task_id!r}")

def register_tasks():
  if TASK_ID not in _registry.list_tasks():
    _registry.register_mjlab_task(task_id=TASK_ID, env_cfg=make_env_cfg(),
      play_env_cfg=make_env_cfg(play=True), rl_cfg=unitree_go2_dreamwaq_ppo_runner_cfg(),
      runner_cls=DreamWaQOnPolicyRunner)

def list_tasks():
  return [TASK_ID]

def load_env_cfg(task_id=TASK_ID, play=False):
  _validate(task_id)
  register_tasks()
  return _registry.load_env_cfg(task_id, play=play)

def load_rl_cfg(task_id=TASK_ID):
  _validate(task_id)
  register_tasks()
  return _registry.load_rl_cfg(task_id)

def load_runner_cls(task_id=TASK_ID):
  _validate(task_id)
  return DreamWaQOnPolicyRunner
