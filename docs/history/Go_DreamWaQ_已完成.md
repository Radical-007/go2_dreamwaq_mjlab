> 历史资料：路径、配置和阶段安排可能已失效；当前指导见 ../project_guide.md，运行方式见 ../../README.md。

# Go2 DreamWaQ 已完成内容

> 2026-11-29 更新：当前课程、增强 paper 奖励、六类地形和训练启动参数见
> [DreamWaQ_课程与重新训练_2026-11-29.md](DreamWaQ_课程与重新训练_2026-11-29.md)。
> 本文件下面的旧阶段记录保留为历史，涉及 Flat 无课程、旧距离课程和奖励关闭项的描述不代表最新配置。

本文件只记录已经生成、验证或决定完成的内容；后续目标和未实现任务保留在 [Go2_DreamWaQ_mjlab修改设计.md](Go2_DreamWaQ_mjlab修改设计.md)。

## 1. 任务 1 执行记录与无训练地形查看

任务 1 已完成，新增文件：

```text
src/tasks/velocity/config/go2/dreamwaq_env_cfg.py
```

当前配置只做三件事：

- 生成 10 行、6 列的 curriculum terrain；
- 保留 flat、random rough、上/下楼梯、上/下缓坡六类地形；
- 提供 `unitree_go2_dreamwaq_rough_env_cfg()`，但暂不注册任务，也没有改变 actor/critic 观测、奖励或网络。

已验证：terrain generator 可以在 `unitree_rl_mjlab` 中导入并用 MuJoCo 编译，生成 origins shape 为 `(10, 6, 3)`；全局 `ROUGH_TERRAINS_CFG` 没有被修改。

### 1.1 只编译检查地形，不启动训练

在仓库根目录执行：

```bash
conda activate unitree_rl_mjlab
python - <<'PY'
import mujoco
from mjlab.terrains.terrain_generator import TerrainGenerator
from src.tasks.velocity.config.go2.dreamwaq_env_cfg import (
    make_dreamwaq_terrain_generator_cfg,
)

cfg = make_dreamwaq_terrain_generator_cfg()
generator = TerrainGenerator(cfg)
spec = mujoco.MjSpec()
generator.compile(spec)
model = spec.compile()

print("terrain types:", list(cfg.sub_terrains))
print("terrain origins:", generator.terrain_origins.shape)
print("compiled geoms:", model.ngeom)
PY
```

这条命令只生成 MuJoCo 地形 spec 并编译模型，不创建 RL 环境、不执行 `scripts/train.py`，也不会更新 checkpoint。

### 1.2 用现有 Viser 工具查看本次 DreamWaQ 地形

仓库已有 `scripts/visualize_terrain.py`，但它默认读取 `ALL_TERRAINS_CFG`。下面的临时 Python 入口只在内存中把它替换成 DreamWaQ 配置，不修改这个脚本：

```bash
conda activate unitree_rl_mjlab
python - <<'PY'
from scripts import visualize_terrain
from src.tasks.velocity.config.go2.dreamwaq_env_cfg import (
    make_dreamwaq_terrain_generator_cfg,
)

visualize_terrain.ALL_TERRAINS_CFG = make_dreamwaq_terrain_generator_cfg()
visualize_terrain.main()
PY
```

启动后终端会显示 Viser 地址；在浏览器打开该地址即可旋转、缩放和查看 10×6 地形网格。选择 `All Terrains` 可以同时看到六类地形，选择单类 terrain 可以用 GUI 参数查看该类的难度变化。这个查看方式不需要训练策略，也不要求 DreamWaQ runner 已经完成。

当前可视化脚本的机器人列表没有 Go2，因此此阶段建议只查看地形网格。Go2 放入场景并运行策略要等任务 2 之后的环境接口、任务注册和后续网络任务完成。

## 2. ArenaX 与本项目的关系

ArenaX 是独立的 MuJoCo 程序化地形/障碍场景构建和机器人策略验证工具，不是本仓库的 mjlab 训练后端。它适合生成或编辑固定 XML 场景、PNG 高度图和 JSON 元数据，并在 MuJoCo 页面中验证机器人策略；本项目的 `TerrainGeneratorCfg` 适合训练时生成 curriculum terrain、随机地形和并行环境。

因此当前 Go2 DreamWaQ 的分工是：

- 训练地形和 terrain curriculum：使用本仓库的 `dreamwaq_env_cfg.py`；
- 无训练查看 mjlab terrain：使用 `scripts/visualize_terrain.py` 的临时配置替换入口；
- 交互式摆放高台、鸿沟、轮胎、绕杆等固定障碍并导出 XML：可以使用 ArenaX；
- 不应直接把 ArenaX 的 Go2 ONNX 接到本项目，因为 ArenaX README 中的示例策略接口是 57 维观测、5 帧历史、342 维策略输入和 16 维动作，而本计划的 Go2 DreamWaQ 是 45/225/64/12 接口。

如果之后要让 ArenaX 查看本项目生成的 terrain，需要增加一个明确的 XML 导出适配步骤；在此之前不要把 ArenaX 的 XML 当作 mjlab terrain config 的替代品。


## 3. 任务 3：域随机化与外力和 `d_t` 同步

修改文件：

```text
src/tasks/velocity/config/go2/dreamwaq_env_cfg.py
src/tasks/velocity/mdp/dreamwaq.py
```

实现内容：

- 足端摩擦覆写为 `[0.6, 1.2]`（原地覆盖 `foot_friction`，仍按 Go2 的 4 个足端 geom 生效）；
- `base_payload`：`dr.body_mass` 对 `base_link` 按 `add` 操作加 `[-0.5, 1.0] kg`，`mode="startup"`；
- `actuator_gains`：`dr.pd_gains` 对全部执行器按 `scale` 施加 `[0.95, 1.05]` 的 Kp/Kd 随机化；
- `external_force`：新增 `apply_external_force_torque_window`（`mode="step"`），内部调用 mjlab 的
  `apply_external_force_torque` 只对 `base_link` 写三轴力（`torque_range=(0,0)`），并维护
  “冷却 → 施力窗口 → 清零”的时序，窗口结束时和 episode reset 时都会把 `xfrc_applied` 清零；
- `external_disturbance` 观测读取的正是这个 `xfrc_applied` 张量（转到机身系），因此 `d_t` 只在
  施力窗口内非零；
- actor 观测噪声缩到原 mjlab 配置的 1/2（角速度 ±0.1、重力 ±0.025、关节位置 ±0.005、关节速度 ±0.75），critic 特权项仍无噪声；
- `unitree_go2_dreamwaq_rough_env_cfg(play=False, randomize=None)` 增加总开关：`randomize=False`
  会移除 `push_robot`、`foot_friction`、`encoder_bias`、`base_com`、`base_payload`、
  `actuator_gains`、`external_force` 并关闭 actor 噪声，只保留 `reset_base` / `reset_robot_joints`。

首版参数是工程取值（设计文档未给数值）：力 `(-40, 40) N`、持续 `0.5–1.5 s`、冷却 `4–6 s`。
reset 后的冷却在 `[0, 6] s` 内重新采样，而不是采样满区间——早期 episode 常只有 1–2 s，
若每次 reset 都重新抽 4–6 s，外力永远不会发生（实测重置后 400 步零触发）。

验收结果（`num_envs=4`，真实 `ManagerBasedRlEnv`，临时脚本置于 `/tmp`，不写入仓库）：

- `env.reset()` 后 `base_link` 的 `xfrc_applied` 全零；
- 400 步内 105 步处于施力窗口、295 步为零；每步都断言
  `critic[:, 48:51] == quat_apply_inverse(root_quat, xfrc_applied[:3])` 且误差 `< 1e-5`；
- `randomize=False` 时 200 步内 `|wrench|` 恒为 0，事件表只剩 reset 项，观测与奖励全程无 NaN。

## 4. 任务 4：二阶动作平滑和功率分布奖励

修改文件：`src/tasks/velocity/mdp/dreamwaq.py`、`src/tasks/velocity/config/go2/dreamwaq_env_cfg.py`。

- `action_smoothness_second_order`：`sum((a_t - 2 a_{t-1} + a_{t-2})²)`，直接读
  `env.action_manager.action / prev_action / prev_prev_action`（raw action，未乘 scale），
  权重 `-0.01`；
- `power_distribution`：`var(actuator_force * joint_vel, dim=1, unbiased=False)²`，权重 `-1e-5`；
  使用 `asset.data.actuator_force`（`joint_torques` 在 mjlab 中未实现），并对两者 shape 做一致性检查；
- 两项作为独立 `RewardTermCfg` 追加到既有 Go2 奖励表，RewardManager 默认按环境 `dt` 缩放；
  做 baseline 对照时把对应 `weight` 置 0 即可单独关闭。

验收结果：

- reset 后 `action_smoothness_second_order` 严格为 0（raw action 历史在 `ActionManager.reset` 中清零）；
- `actuator_force` 与 `joint_vel` 均为 `(num_envs, 12)`，奖励输出 `(num_envs,)`；
- 200–400 步内两项奖励逐项为有限值。

## 5. 任务 5：CENet

新增文件：`src/tasks/velocity/rl/dreamwaq_model.py`（只含 CENet，尚无 actor/critic/PPO/AdaBoot）。

接口与设计一致：

```text
o_t^H (225) -> 128 -> 64
               ├─ velocity_head -> v_hat_t (3)
               ├─ mu_head       -> mu (16)
               └─ logvar_head   -> log prob clamp 到 [-8, 8] (16)
z_t = mu + eps * exp(0.5 * logvar)        # eps ~ N(0, I)
[v_hat_t, z_t] (19) -> 64 -> 128 -> next_obs_hat (45)
```

- `CENetCfg` 暴露 `obs_dim/history_length/latent_dim/logvar_clip/beta/velocity_weight/recon_weight`；
- `forward(obs_history, deterministic=False, eps=None)`：`deterministic=True` 时 `z=mu`，
  推理路径不消耗随机数，两次调用结果一致；
- `compute_loss(..., next_obs, done=None)`：重构目标参数就命名为 `next_obs`，终止 transition 用
  `1-done` 屏蔽 `L_recon`；loss 字典返回 `loss / velocity_mse / recon_mse / kl`；
- KL 与重参数化使用同一个 clamp 后的 `logvar`。

验收结果（synthetic tensor，`B=4`）：

- 输出 `velocity [4,3]`、`mu/logvar/z [4,16]`、`next_obs_hat [4,45]`；
- 反向传播后 16 个参数组全部有有限梯度；
- 把 logvar 头权重放大到 `1e4`、输入放大到 `1e6` 时，`logvar` 被夹到 `[-8, 8]`，无 Inf/NaN；
- `done` 全为 1 时 `recon_mse == 0` 且总损失有限；
- decoder 首层输入维度断言为 19。

## 6. 下一任务入口

任务 6 只读 `src/tasks/velocity/rl/dreamwaq_model.py` 与 `Go2_DreamWaQ_mjlab修改设计.md` 的任务 6 段，
新增 `dreamwaq_rl_cfg.py` 并扩展 model 文件中的 actor/critic；环境侧继续使用
`unitree_go2_dreamwaq_rough_env_cfg(randomize=True)`，仍不注册任务。

## 7. 任务 6：Actor、Critic 与策略输入

修改/新增：

```text
src/tasks/velocity/rl/dreamwaq_model.py      # 追加 actor / critic / 分布 / 推理策略
src/tasks/velocity/config/go2/dreamwaq_rl_cfg.py   # 新增
```

- `DreamWaQActor`：输入 `[o_t(45), v_input(3), z(16)] = 64`，MLP `512/256/128/12`，
  对角高斯，`log_std` 命名为 `log_std_param`（避免 mjlab checkpoint 迁移把 `std/log_std` 改名为分布键）；
- `DreamWaQCritic`：输入 238，MLP `512/256/128/1`；
- `DreamWaQDistribution`：`(mean, std)` 可单独保存/恢复，供 rollout 记录 old 参数；
- `DreamWaQPolicy`：推理封装，`forward` 只读 `obs["actor"]`，CENet 走 `deterministic=True`
  （`z=mu`），`v_input` 固定用 `v_hat`，不接触 `v_t/d_t/h_t`；
- `dreamwaq_rl_cfg.py`：`DreamWaQPpoAlgorithmCfg` 增加 `cenet_beta / cenet_logvar_clip /
  cenet_velocity_weight / cenet_recon_weight / adaboot_*`，`DreamWaQRunnerCfg` 固定
  `obs_groups={"actor": ("actor",), "critic": ("critic",)}`。

验收：actor 输入 64、critic 输入 238；old/new 分布参数可保存恢复；推理路径在只有
`{"actor": 225}` 的 TensorDict 上可正常输出 12 维动作且两次调用完全一致。

## 8. 任务 7：rollout storage 与 CENet-PPO 更新

新增 `src/tasks/velocity/rl/dreamwaq_ppo.py`：

- `DreamWaQRolloutStorage` 存储 `obs_history(225) / critic_obs(238) / v_true(3) / z(16) /
  boot_mask / v_input(3) / actions / log_probs / old_mu / old_std / values / next_obs(45) /
  rewards / dones / returns / advantages`；
- `DreamWaQPPO` 用单一 Adam 优化 actor + critic + CENet，更新时复用 rollout 中的
  `v_input` 与 `z`，不重新采样 boot mask；
- CENet 三项损失按 `L_vel + L_recon(1-done) + β·KL` 计算，`next_obs` 为 `o_{t+1}`；
- 自适应学习率按近似 KL 调整，与 rsl_rl 的 `adaptive` 语义一致。

两处必要的工程修正（设计文档未写，但实测必须）：

1. `z_t` 必须随 rollout 存储。若更新时用新 CENet 重算 `z`，old/new log-prob 的输入不同，
   PPO ratio 会失真；`v_input` 会保存但仍不足以复现 log-prob。
2. storage 写入和 `compute_returns` 必须在 `torch.inference_mode()` 之外执行，并且
   `add_transition` 在 `no_grad` 下拷贝。否则 buffer 会被标记为 inference tensor，
   之后 `clear()` 报 “Inplace update to inference tensor outside InferenceMode”，
   且带图写入会触发二次反向传播。

验收（synthetic rollout，B=4、T=8）：一次 update 的 PPO/CENet 损失全部有限；
重置后 storage 为 0 且 `obs_history/next_obs` 无残留；`done` 全为 1 时 `recon_mse == 0`；
用存储字段重算的 log-prob 与 stored `log_probs` 一致（`atol=1e-5`）。

## 9. 任务 8：runner、配置与任务注册

新增/修改：

```text
src/tasks/velocity/rl/dreamwaq_runner.py
src/tasks/velocity/rl/__init__.py
src/tasks/velocity/config/go2/__init__.py
src/tasks/velocity/config/go2/dreamwaq_env_cfg.py   # 追加 Flat 配置
```

- `DreamWaQOnPolicyRunner` 负责 rollout 时序、Logger、checkpoint、推理策略；
  不自带 rsl_rl 的 MLPModel/PPO；
- 注册 `Unitree-Go2-DreamWaQ-Flat` 与 `Unitree-Go2-DreamWaQ-Rough`；
- Flat 用“全 flat 的生成地形”而不是 `terrain_type="plane"`，目的是保留 `terrain_scan`，
  让 Flat/Rough 共用同一套 225/238 接口；
- checkpoint 保存 actor、critic、CENet、optimizer、AdaBoot episode 历史、iteration 和
  `common_step_counter`；`load_cfg={"actor": True}` 只恢复 actor + CENet，critic 保持随机初始化；
- TensorBoard 记录：`CENet/vel_mse|recon_mse|kl_loss|logvar_abs_max`、`AdaBoot/*`、
  `Policy/action_std`、`Loss/surrogate|value|entropy|cenet`、`Config/*`、`Curriculum/mean_terrain_level`。

验收：

- `scripts/list_envs.py --keyword DreamWaQ` 列出 4 个任务；
- Flat（2 envs、8 steps）1 iteration 完成，所有 loss 有限；
- `model_0.pt` 可复载，actor 与 CENet 权重逐张量相等，critic 未被 `load_cfg={"actor": True}` 覆盖；
- 推理策略只接收 actor history。

## 10. 任务 9：AdaBoot

- `DreamWaQPPO` 维护已完成 episode 的 return 窗口（默认 50），
  `CV = std / max(abs(mean), 1e-6)`，`p_boot = clamp(1 - tanh(CV), 0, 1)`；
- 已完成 episode 少于 `adaboot_min_episodes`（默认 5）时 `p_boot = 0`，避免早期 NaN；
- 三种模式 `fixed_0 / fixed_1 / adaptive`，可在 `dreamwaq_rl_cfg.py` 或
  `--agent.algorithm.adaboot-mode=...` 切换；
- `boot_mask` 每步按 `p_boot` 采样并写入 storage，`v_input = where(mask, v_hat, v_true)`；
  推理固定 `v_hat`；
- 记录 `AdaBoot/p_boot`、`AdaBoot/cv_reward`、`AdaBoot/boot_fraction`、`Config/adaboot_mode`。

验收：正/负/近零 reward 的 CV 下 `p_boot` 均在 `[0,1]` 且有限；无 completed episode 时为 0；
`Unitree-Go2-DreamWaQ-Rough-AdaBoot` 真实 rollout 1 iteration 无 NaN，日志显示 `adaptive`。

## 11. 任务 10：Rough curriculum 与分级随机化

`dreamwaq_env_cfg.py` 增加 `stage`（0–3）和 `curriculum` 两个参数：

| stage | 事件 |
| :--- | :--- |
| 0 | 无随机化、无观测噪声 |
| 1 | 摩擦、payload、base COM |
| 2 | + 外力窗口、actor 观测噪声 |
| 3 | + PD 增益、编码器偏置、`push_by_setting_velocity` |

- `curriculum=False` 移除 `terrain_levels` 与 `command_vel`；Flat 固定无课程；
- TensorBoard 用 `Config/randomization_stage`、`Config/curriculum_enabled` 区分实验；
  阶段由实际注册事件反推（tyro 会用 dataclass 字段重建 env 配置，动态属性不会传递）；
- 按设计要求的四组对照注册了可直接训练的变体：
  `Unitree-Go2-DreamWaQ-Flat`、`-Rough-NoDR`（stage 0）、`-Rough`（stage 3）、
  `-Rough-AdaBoot`（stage 3 + adaptive）；中间 stage 1/2 用 builder 参数一次性实验。

验收：stage 0–3 的事件集合与设计一致；关闭课程后 `curriculum == {}`；Rough-NoDR 与
Rough-AdaBoot 各跑通 1 iteration，日志分别为 `stage=0/fixed_0` 与 `stage=3/adaptive`。

## 12. 下一任务入口

任务 11（推理导出与四组对照）只读 `dreamwaq_runner.py` 与 `dreamwaq_model.py`：
给 `DreamWaQPolicy` 增加 ONNX 导出（输入 225，输出 12），并复用现有
`get_inference_policy()`；训练入口、环境与 PPO 不再改动。四组对照直接用已注册任务运行。

## 13. 修正：观测历史是 term-major，`[-45:]` 不是当前帧

在写手柄验证脚本时发现的实现缺陷，影响任务 5–9 的输入语义：

mjlab 的 `ObservationManager` 对每个 observation term 单独维护 history，展平后 225 维的布局是

```text
[ang_vel ×5][gravity ×5][command ×5][joint_pos ×5][joint_vel ×5][actions ×5]
```

而不是 `[frame_0 … frame_4]`（每帧 45）。因此 `obs_history[..., -45:]` 取到的是 `actions`
term 历史的尾部，不是当前帧 `o_t`。

实测证据（`num_envs=2`，真实环境）：

- `obs_history[..., -45:]` 与 `obs["critic"][:, :45]` 不相等；
- 按 term 取每块最后 `d` 维再拼接，与 `obs["critic"][:, :45]` 逐元素一致（`atol=1e-5`）。

修正：`dreamwaq_model.py` 新增 `current_frame_from_history()`，并在以下位置替换旧切片：

- `DreamWaQPolicy.forward`（推理）；
- `DreamWaQPPO.act`（actor 当前帧）；
- `DreamWaQPPO.process_env_step`（reconstruction 目标 `next_obs`）；
- `DreamWaQPPO.update`（mini-batch 内重算分布）。

影响：旧 checkpoint 是在错误切片下训练的（actor 看不到真实当前帧），与新代码的输入语义不兼容，
需要重新训练。已注册任务、奖励、随机化和 AdaBoot 逻辑本身不受影响。

## 14. 手柄验证脚本

新增 `scripts/play_gamepad.py`：只接受手柄，无手柄直接退出，没有键盘回退。

- 通过 `command_manager.get_term("twist")` 直接写 `vel_command_b`，冻结重采样、
  清除 heading/standing 掩码，并把 `_resample_command` 替换成“保持当前手柄指令”，
  因此 episode 重置后不会跳回随机指令；
- 速度上限取部署配置：`vx[-0.5,1.0]`、`vy[-0.5,0.5]`、`wz[-1.0,1.0]`，带死区和平滑；
- 每 1 秒打印指令与实测速度，用于判断前进/转弯是否真的被跟踪；
- `--list-axes` 用来确认手柄轴号；`--headless --max-steps` 用于无界面自检。
```python
--checkpoint-file logs/rsl_rl/go2_dreamwaq/<run>/model_XXXX.pt   # 默认取最新
--num-envs 1
--max-forward 1.0 --max-backward 0.5 --max-strafe 0.5 --max-yaw 1.0
--deadzone 0.15 --smoothing 0.35
--axis-forward 1 --axis-turn 2      # 先跑 --list-axes 确认轴号
--no-terminations  
```

## 15. 奖励表外置到 YAML，并与 DreamWaQ 论文表格对齐

### 15.1 奖励参数原来分散在四处

| 位置 | 内容 |
| :--- | :--- |
| `src/tasks/velocity/velocity_env_cfg.py`（`rewards` 字典） | 基础奖励表，所有机器人继承 |
| `src/tasks/velocity/config/go2/env_cfgs.py` | Go2 覆盖：pose 的 std、foot_gait offset、base_link 绑定 |
| `src/tasks/velocity/config/go2/dreamwaq_env_cfg.py` | DreamWaQ 追加项（平滑度、功率分配） |
| `src/tasks/velocity/mdp/rewards.py`、`mdp/dreamwaq.py` | 奖励函数实现 |

### 15.2 改动

新增/修改：

```text
src/tasks/velocity/config/go2/dreamwaq_rewards.yaml   # 新增：奖励表本身
src/tasks/velocity/config/go2/reward_table.py         # 新增：读表并套到 cfg.rewards
src/tasks/velocity/config/go2/dreamwaq_env_cfg.py     # 删除硬编码权重，改为 apply_reward_table()
src/tasks/velocity/mdp/rewards.py                     # 新增三项奖励 + 三个可选参数
```

- YAML 里有两套 profile：`paper`（论文表格，`active: paper` 默认生效）和 `stock`
  （项目自带原值，逐项原样保留，用于对照或回退）；
- `reward_profile` 参数同时加到 `unitree_go2_dreamwaq_rough_env_cfg` 与 `..._flat_env_cfg`，
  `reward_profile="stock"` 可临时切回旧表，不必改文件；
- profile 是奖励的完整描述：任务上存在但 profile 未列出的奖励项一律置 `weight=0`，
  不会静默沿用旧值；被关掉的项名记在 `cfg.dreamwaq_disabled_rewards`，
  生效的 profile 名记在 `cfg.dreamwaq_reward_profile`；
- YAML 的 `params` 只做合并（`update`），因此 Go2 自己设置的足端 site、关节名 std、
  步态 offset 不会被覆盖。

### 15.3 论文表格到代码 term 的映射

| 论文项 | 代码 term | 变化 |
| :--- | :--- | :--- |
| 线速度跟踪 1.0 | `track_linear_velocity` | 新增 `z_error_weight=0`，只算 xy |
| 角速度跟踪 0.5 | `track_angular_velocity` | 权重 1.0 → 0.5；新增 `xy_error_weight=0` |
| 线速度（z）-2.0 | `base_lin_vel_z_l2` | **新增函数**（原先塞在跟踪项的 exp 里） |
| 角速度（xy）-0.05 | `body_ang_vel` | 已是此值 |
| 姿态 -0.2 | `body_orientation_l2` | -1.0 → -0.2 |
| 关节加速度 -2.5e-7 | `joint_acc_l2` | 已是此值 |
| 关节功率 -2e-5 | `joint_power` | **新增函数**（原先不存在） |
| 机体高度 -1.0 | `base_height` | **新增函数**，h_des=0.32（Go2 `INIT_STATE`） |
| 抬脚高度 -0.01 | `foot_clearance` | -1.0 → -0.01；新增 `square_error=True`（一次方改平方） |
| 动作变化率 -0.01 | `action_rate_l2` | -0.05 → -0.01 |
| 平滑度 -0.01 | `action_smoothness_second_order` | 已是此值 |
| 功率分配 -1e-5 | `power_distribution` | 已是此值 |

`exp{-4e²}` 用 `std=0.5` 实现（`1/0.5²=4`）。

`paper` profile 下被置零的项目自带奖励：`pose`、`foot_gait`、`foot_slip`、`soft_landing`、
`stand_still`、`angular_momentum`。`is_terminated`(-200) 与 `joint_pos_limits`(-10) 保留在
YAML 的 `safety:` 段——它们约束 MDP 而非塑造步态；要跑纯表格就在该段写 `0.0`。

与公式的两处已知偏差：

- 姿态项用 `g_x² + g_y²` 而非完整 `|g|²`：直立时 `g_z ≈ -1`，完整范数相当于给每个 episode
  加一个常数偏移；
- 抬脚高度保留 `command_threshold` 门控（静止时不罚），论文公式没有这个门控。

### 15.4 验证结果

临时脚本置于 `/tmp`，未写入仓库：

- 配置断言：`paper` profile 的 12 项权重与参数逐项匹配；`stock` profile 与改动前的数值
  逐项相等（含 `std=sqrt(0.5)`、`z_error_weight=2.0`、`square_error=False`）；足端
  `site_names` 未被覆盖；禁用项权重确为 0；
- 参数绑定静态检查：三种配置下，YAML 给出的参数都是函数签名接受的键，必填参数无缺失；
- 真实 `ManagerBasedRlEnv` 构建成功，奖励管理器注册 20 项（14 项生效）；三帧 `step` 在
  CPU warp 后端被 OOM 杀掉（exit 137），属于本机 CPU 后端限制，不是配置问题——
  上 GPU 前建议先用 `--max-steps` 小跑确认。

注意：权重整体变化（姿态、动作变化率、抬脚高度差一个量级以上），**旧 checkpoint 不能
直接对比**，需要重新训练。

## 16. Flat 任务的课程与指令范围（澄清项）

- `Unitree-Go2-DreamWaQ-Flat` **没有课程**：`unitree_go2_dreamwaq_flat_env_cfg` 直接
  `cfg.curriculum = {}`，地形 generator 也是 `curriculum=False`；
- 训练指令范围因此是静态的，来自 `velocity_env_cfg.py` 的 `twist` 命令：
  **vx ∈ [-1.0, 2.0]、vy ∈ [-1.0, 1.0]、wz ∈ [-1.0, 1.0]**，每 3–8 s 重采样，
  `rel_standing_envs=0.05`，heading 控制开启；Flat 从第一步起就是这个全范围；
- 对照 `Unitree-Go2-DreamWaQ-Rough`：`command_vel` 课程自 step 0 起给
  `vx(-0.5,1.0) / vy(-0.5,0.5) / wz(-1,1)`，到 120000 个 common step 才放宽到全范围，
  另有 `terrain_levels` 地形课程；
- 发现的不一致（未修改）：`DreamWaQ-Flat` 的 play 模式没有走到
  `unitree_go2_flat_env_cfg` 里那段 `(-0.5,1.0)` 的收窄覆盖（flat builder 调的是 rough
  builder），所以 play 也是全范围。手柄脚本会直接覆写 `vel_command_b`，不影响使用。

## 17. `play_gamepad.py` 启动报错的说明

报错 ``Unrecognized options:  ,  ,`` 来自命令行解析，不是脚本问题：续行符 `\` 只有紧贴
行尾时才表示续行。`\` 后面若跟着空格，zsh 会把这个空格转义成一个字面空格字符，于是多出
若干"内容为单个空格"的参数，tyro 把它们当作未知选项打印出来（看起来是三个空项）。

修法：`\` 必须是该行最后一个字符，后面不能有空格；或者整条命令写成一行。
用 `cat -A` 可以检查是否有尾随空格。
