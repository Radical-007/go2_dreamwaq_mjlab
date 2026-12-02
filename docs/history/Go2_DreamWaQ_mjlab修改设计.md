> 历史资料：路径、配置和阶段安排可能已失效；当前指导见 ../project_guide.md，运行方式见 ../../README.md。

# Go2 DreamWaQ（mjlab）修改设计

状态：设计阶段；本文件只确定接口、文件边界、训练时序和后续代码任务，不修改现有训练实现。

运行环境：`unitree_rl_mjlab` conda 环境。

代码基线提交：`74a8227`（已提交当前仓库已有改动）。本次任务拆分写入后不自动生成代码，也不自动创建第二个提交。

参考：

- 论文：[DreamWaQ: Learning Robust Quadrupedal Locomotion With Implicit Terrain Imagination via Deep Reinforcement Learning](https://arxiv.org/html/2301.10602v2)
- 本仓库的 `src/tasks/velocity/`、`src/assets/robots/unitree_go2/`
- `Go2_DreamWaQ/` 中的 Isaac Gym/legged_gym 版本，仅作为网络和 rollout 时序参考

## 1. 先确定的结论

`Go2_DreamWaQ/` 不是 mjlab 任务的可直接移植实现。它依赖 `isaacgym`、`legged_gym` 和旧版 `rsl_rl` API，而本仓库使用 `ManagerBasedRlEnv`、Observation/Reward/Event Manager 和当前环境中的新版 `rsl_rl`。因此不复制 `Go2_DreamWaQ.py` 的环境类，也不修改 conda 环境的 `site-packages`；只移植论文语义、网络结构和 rollout 监督信号。

DreamWaQ 的两个观测公式必须按论文语义实现：

```text
o_t = [ω_t(3), g_t(3), c_t(3), θ_t(12), θ̇_t(12), a_{t-1}(12)]  # 45
s_t = [o_t, v_t(3), d_t(3), h_t(187)]                           # 238
```

这里 `d_t` 是施加在机身上的三轴外力，`h_t` 是现有 Go2 terrain scan 的 17×11=187 个高度值。论文明确要求 actor 不接收真实线速度、扰动力或高度图；critic 才接收这些特权量。

当前 `Go2_DreamWaQ/Go2_DreamWaQ.py` 有三处不能原样保留的地方：

1. 它把观测排列为 `[c, ω, g, ...]`，论文排列是 `[ω, g, c, ...]`；45 维相同不代表输入语义相同。
2. 它把大量接触力展平塞入 critic；论文的特权项是 3 维 `d_t` 外力和高度图，不是接触力历史。
3. 它的 CENet 重构目标实际使用当前 `obs`，而 DreamWaQ 式 VAE 应使用下一帧 `o_{t+1}`；终止步必须屏蔽重构损失。

## 2. Actor、CENet 和 Critic 的接口

### 2.1 Actor 的逻辑输入

Actor MLP 的输入固定为 64 维：

```text
[o_t(45), v_input_t(3), z_t(16)] -> 512 -> 256 -> 128 -> 12
```

其中：

- `o_t` 是当前帧的 45 维本体观测；不含真实 `base_lin_vel`，不含 `phase`，不含 `height_scan`。
- `z_t` 是 CENet 的 16 维重参数化 latent。
- `v_input_t` 是 AdaBoot 选择后的速度输入：训练时按 `p_boot` 在 `v_hat_t` 和仿真真值 `v_t` 之间选择；推理时固定使用 `v_hat_t`。
- 默认在送入 actor 前对 `v_hat_t` 和 `z_t` 使用 `detach()`。这样 CENet 只由显式估计、重构和 KL 损失更新，不让 PPO 梯度改变表征。该选择需要保留为可配置开关，后续可做“不 detach”消融。

### 2.2 CENet 输入和网络

历史采用 5 帧，即当前帧加 4 个过去帧；这样 `o_t^H` 为 `5×45=225` 维。论文文字使用 `H=5`，但为了与已有 Isaac Gym 配置的 `num_obs_hist=5` 和 225 维接口一致，这里明确采用“5 帧总长度”，不实现成 6 帧。

建议的 CENet 是共享 trunk、三头输出：

```text
o_t^H (225) -> Linear(128) + ELU -> Linear(64) + ELU
                                      ├─ vel_head: 64 -> v_hat_t (3)
                                      ├─ mu_head : 64 -> μ_z (16)
                                      └─ logvar_head: 64 -> log σ²_z (16)

z_t = μ_z + ε * exp(0.5 * clamp(log σ²_z, -8, 8)), ε~N(0,I)
[v_hat_t, z_t] (19) -> 64 -> 128 -> o_hat_{t+1} (45)
```

因此“19”是解码器输入的采样 code，不是同时包含 `μ` 和 `logvar` 的全部 encoder 输出。若把 encoder 最后一层简单写成 19 维，就无法得到完整的 16+16 维 VAE 分布参数，这是原计划中需要修正的地方。

CENet 损失为：

```text
L_vel   = MSE(v_hat_t, v_t)
L_recon = MSE(o_hat_{t+1}, o_{t+1})       # 只对非终止 transition 计算
L_KL    = β * mean[-0.5 * Σ(1 + logvar - μ² - exp(logvar))]
L_CE    = L_vel + L_recon + L_KL
```

`β`、重构权重和 `logvar` 截断必须放到配置中。论文正文没有给出唯一的 β 数值；第一版建议 `β=1e-3`、`logvar_clip=(-8,8)`，并保留 `1e-2/1e-1/1.0` 的小范围消融，不把这个临时初值误称为论文原值。

### 2.3 Critic 的特权输入

Critic MLP 输入为 238 维：

```text
s_t = [o_t(45), v_t(3), d_t(3), h_t(187)]
s_t -> 512 -> 256 -> 128 -> 1
```

具体约定：

- `v_t`：仿真得到的机身坐标系 base linear velocity，保留无噪声真值，作为 CENet 监督目标。
- `d_t`：当前外力事件施加到 `base_link` 的三轴力；不再用接触力代替。没有外力时为零。
- `h_t`：现有 `terrain_scan`，保持 1.6m×1.0m、0.1m 分辨率，得到 17×11=187 维；只给 critic。
- `o_t`：critic 中的本体部分与 actor 的语义、顺序一致，但不加 actor 的观测噪声。

## 3. 环境观测组的实现方式

为避免 actor 当前帧与 CENet 历史帧使用两套独立噪声，环境只维护一个 5 帧历史组：

- `actor` group：6 个 45 维项，`history_length=5`、`flatten_history_dim=True`，对外形状为 `[num_envs, 225]`。
- 自定义 DreamWaQ actor 在内部取最后一帧 `[..., -45:]` 作为 `o_t`，同时把完整 225 维交给 CENet。
- `critic` group：当前 45 维本体项（`history_length=0`）加 `base_lin_vel(3)`、`external_disturbance(3)`、无噪声 `height_scan(187)`，对外形状为 `[num_envs, 238]`。

这样逻辑上 actor 仍然只使用 45 维当前本体观测和 CENet 输出，225 维只存在于 CENet 的时间上下文，不会把 225 维直接喂给 actor MLP。

actor 6 个项的顺序必须固定为：

1. `base_ang_vel`（3）
2. `projected_gravity`（3）
3. `command`（3）
4. `joint_pos`（12）
5. `joint_vel`（12）
6. `actions`/上一时刻原始动作（12）

删除 `phase` 和 actor `height_scan`。保留轻度噪声在角速度、重力、关节位置和关节速度上；command 和上一动作不加噪声。所有缩放和关节顺序沿用现有 Go2 velocity 配置，避免重新定义机器人接口。

## 4. 地形、随机化和奖励

### 4.1 DreamWaQ Rough 地形

从 `unitree_go2_rough_env_cfg()` 复制配置对象后覆写 `terrain_generator.sub_terrains`，不修改全局 `ROUGH_TERRAINS_CFG`：

- `flat`：平地；
- `random_rough`：轻度随机起伏，建议高度范围 0.01–0.04m；
- `pyramid_stairs`：上楼梯，步高从 0.03m 逐步到 0.10m；
- `pyramid_stairs_inv`：下楼梯，同样的步高范围；
- `hf_pyramid_slope` / `hf_pyramid_slope_inv`：缓坡，最大坡度 12°，即高度斜率上限 `tan(12°)`。

删除 wave terrain、深坑和高坡配置，保留 `terrain_levels` 课程；保留现有速度课程，但初始速度范围先使用 Go2 现有范围，待平地 smoke test 通过后再扩大。

### 4.2 域随机化

第一版只启用可解释且较温和的随机化：

- 足端/地面摩擦：建议 `[0.6, 1.2]`；
- base payload：建议以 `dr.body_mass` 对 base_link 做小范围加质量，初始 `[-0.5, 1.0] kg`；如果之后需要物理上严格保持惯量，再换成 `dr.pseudo_inertia`；
- base COM：沿用现有小范围偏移；
- PD 增益和电机 strength：`[0.95, 1.05]`，确认稳定后再扩大到论文的 `[0.9, 1.1]`；
- actor 观测噪声：先使用现有 mjlab 项的约 1/2；不对 critic 特权输入加噪声；
- 外力事件：使用 mjlab 的 `apply_external_force_torque`，只对 base_link 施加三轴力，并让 `external_disturbance` 读取同一外力张量；必须在 reset 和非施力窗口清零外力张量，避免 critic 读到上一次事件的陈旧 `d_t`。

原计划中 Isaac Gym 的 `push_by_setting_velocity` 不是论文定义的外力 `d_t`。它可以作为额外鲁棒性测试保留，但不能再冒充 critic 的 `d_t`。

### 4.3 奖励

直接复用当前 Go2 velocity 的全部奖励和终止条件，只新增两个 `RewardTermCfg`：

```text
r_smooth = sum((a_t - 2*a_{t-1} + a_{t-2})²)
r_power_distribution = var(tau * joint_vel, dim=joint)²
```

初始权重沿用论文量级：二阶平滑 `-0.01`、功率均衡 `-1e-5`，并让 RewardManager 按环境 dt 统一缩放。`tau` 使用 `asset.data.actuator_force`，不要使用尚未实现的 `joint_torques` 属性；`a_t` 使用 ActionManager 的 raw `action/prev_action/prev_prev_action`。

## 5. Rollout 和训练时序

每个 control step 的时序固定为：

1. 取当前 `obs_history_t`（225）和 critic `s_t`（238）。
2. CENet 输出 `v_hat_t,z_t`；训练时根据当前 `p_boot` 采样 `boot_mask`，构造 `v_input_t = where(boot_mask, v_hat_t, v_t)`。
3. Actor 用 `[o_t, v_input_t.detach(), z_t.detach()]` 采样 action；Critic 用 `s_t` 估计 value。
4. 环境执行 action，得到 reward、done 和返回观测 `obs_{t+1}`。
5. 在 rollout 中存储：
   - `obs_history_t`；
   - 当前仿真真值 `v_t`；
   - `critic_obs_t`；
   - `next_obs_t`（只取下一帧 45 维本体观测）；
   - `boot_mask` 和实际送给 actor 的 `v_input_t`；
   - action、old log-prob、old distribution 参数、value、reward、done。

终止 transition 的 `next_obs_t` 通常已经是 reset 后观测，因此 `L_recon` 必须乘以 `1-done`。`L_vel` 仍可使用终止前的 `v_t`。PPO 更新时必须复用 rollout 中的 `v_input_t`/`boot_mask`，不能重新随机采样，否则 old/new log-prob 的输入不一致，PPO ratio 会失真。

AdaBoot 使用已完成 episode 的 reward：

```text
CV = std(R) / max(abs(mean(R)), ε)
p_boot = clamp(1 - tanh(CV), 0, 1)
```

论文公式默认平均 reward 为正；当前 Go2 奖励在训练早期可能为负或接近零，所以这里用 `abs(mean)`、ε 和 clamp 防止 `p_boot>1` 或数值爆炸。这是针对当前 reward 定义的必要工程修正。没有足够的完整 episode 时令 `p_boot=0`，先用仿真真值训练；推理模式固定 `p_boot=1`。

## 6. 要生成和修改的文件

### 必须新增

| 文件 | 作用 |
|---|---|
| `src/tasks/velocity/mdp/dreamwaq.py` | `external_disturbance` 观测、二阶动作平滑奖励、功率分布奖励；只依赖现有 Entity/ActionManager API |
| `src/tasks/velocity/rl/dreamwaq_model.py` | CENet、DreamWaQ actor、critic、Gaussian action distribution 和推理时的 deterministic CENet 路径 |
| `src/tasks/velocity/rl/dreamwaq_ppo.py` | DreamWaQ rollout storage、PPO 更新、CENet 三项损失、AdaBoot、terminal mask；不复制 Isaac Gym 的旧 storage API |
| `src/tasks/velocity/rl/dreamwaq_runner.py` | 训练循环、TensorBoard 记录、checkpoint 保存/加载、`get_inference_policy()`；继承或复用 mjlab runner 的日志/保存接口 |
| `src/tasks/velocity/config/go2/dreamwaq_env_cfg.py` | 基于现有 Go2 rough/flat 工厂的独立 DreamWaQ 环境配置，包含观测、critic 特权量、地形、随机化和奖励覆写 |
| `src/tasks/velocity/config/go2/dreamwaq_rl_cfg.py` | 64/238 输入维度、网络层、CENet β、logvar clip、AdaBoot 和 PPO 超参数 |

### 必须修改

| 文件 | 修改 |
|---|---|
| `src/tasks/velocity/mdp/__init__.py` | 导出 `dreamwaq.py` 中的函数 |
| `src/tasks/velocity/rl/__init__.py` | 导出 `DreamWaQOnPolicyRunner` |
| `src/tasks/velocity/config/go2/__init__.py` | 注册 `Unitree-Go2-DreamWaQ-Rough`；另注册 `Unitree-Go2-DreamWaQ-Flat` 作为网络/损失 smoke test |

### 暂不修改

- `src/tasks/velocity/velocity_env_cfg.py`：不改变所有现有机型共享的默认任务。
- 原有 `Unitree-Go2-Flat` 和 `Unitree-Go2-Rough` 的注册与配置。
- `Go2_DreamWaQ/` 中的旧 Isaac Gym 文件：保留作参考，避免两个框架的 import 混在一起。
- `deploy/`、`simulate/mujoco/simulate/`：本阶段明确不扫描、不修改。
- `README.md`：等 smoke test 和训练曲线确认后再补使用说明。

## 7. 日志、导出和验证标准

TensorBoard 至少记录：

```text
CENet/vel_mse
CENet/recon_mse
CENet/kl_loss
CENet/logvar_abs_max
AdaBoot/p_boot
AdaBoot/cv_reward
AdaBoot/boot_fraction
Loss/value
Loss/surrogate
Policy/action_std
```

验证顺序：

1. 只导入配置，断言 actor history 为 225、当前 `o_t` 为 45、critic 为 238、action 为 12。
2. 在 `unitree_rl_mjlab` 环境中用少量环境跑 1–2 个 iteration，检查无 NaN、CENet 三个 loss 均为有限值、terminal recon mask 生效。
3. 在 Flat 上确认 actor/CENet/PPO 时序，再切换 Rough；不要一开始同时调高 terrain curriculum、随机化和 AdaBoot。
4. 检查 `p_boot` 在奖励均值为负、均值接近零、没有 completed episode 三种情况下都落在 `[0,1]`。
5. 只有训练 checkpoint 能加载、推理时使用 `v_hat` 且不读取 critic 特权项后，才生成/验证 ONNX。

## 8. 需要保留的实验对照

为了判断失败来自环境、CENet 还是 AdaBoot，至少保留四个可配置开关：

1. Go2 baseline（不接 CENet）；
2. CENet、但 `p_boot=0`（始终使用真值速度）；
3. CENet、固定 `p_boot=1`；
4. 完整 AdaBoot。

如果只实现最后一种，出现不稳定时无法判断是观测顺序、下一帧重构、KL 权重、速度估计还是 bootstrapping 导致。这个分阶段对照比直接复制 `Go2_DreamWaQ/` 全部文件更有诊断价值。

## 9. 后续代码生成任务拆分

下面的任务按“地形 → 环境/观测 → 随机化 → 奖励 → 网络 → rollout/PPO → AdaBoot → 注册与验证”执行。每个任务都应在独立上下文中完成，严格限制修改文件；任务完成后先做本任务验收，再进入下一任务。不要为了省上下文把后续任务提前实现。

### 任务 1：只生成 DreamWaQ 地形配置

**目标**：在不改变原有 Go2 任务的前提下，生成独立的 DreamWaQ rough terrain 配置。

**允许新增/修改**：

- 新增 `src/tasks/velocity/config/go2/dreamwaq_env_cfg.py`；
- 暂不修改网络、PPO、runner、任务注册和奖励文件。

**实现范围**：

- 从 `unitree_go2_rough_env_cfg()` 得到独立配置对象；
- 只保留 flat、轻度 random rough、上楼梯、下楼梯、12°以内上/下缓坡；
- 设置楼梯高度和地形课程；
- 保留 terrain scan 传感器，因为后续 critic 需要高度图；
- 不能修改全局 `ROUGH_TERRAINS_CFG`，不能影响 `Unitree-Go2-Rough`。

**验收**：

- 配置可以在 `unitree_rl_mjlab` 环境中导入；
- `sub_terrains` 中没有 wave、深坑或高坡；
- `terrain_generator.curriculum` 为 `True`；
- 原有 `Unitree-Go2-Flat/Rough` 配置的对象内容没有被改变。

**恢复入口**：若中断，从本任务唯一文件 `dreamwaq_env_cfg.py` 和 `unitree_go2_rough_env_cfg()` 继续，不读取网络目录。

### 任务 2：生成环境观测接口和特权数据

**目标**：只实现 45/225/238 维观测接口，使环境能独立计算观测，不接入 DreamWaQ 网络。

**允许新增/修改**：

- 修改 `src/tasks/velocity/config/go2/dreamwaq_env_cfg.py`；
- 新增或修改 `src/tasks/velocity/mdp/dreamwaq.py`，只加入 `external_disturbance` 观测项所需函数；
- 暂不加入奖励函数、CENet、PPO 和 AdaBoot。

**实现范围**：

- actor 的 6 个项按 `[ω,g,c,θ,θ̇,a_prev]` 排列；
- actor group 使用 `history_length=5`，输出 225 维；
- critic 使用当前 45 维本体项、真实 `base_lin_vel(3)`、外力 `d_t(3)`、height scan(187)；
- 删除 actor 的 phase 和 height scan；
- critic 不使用接触力展平项；
- history 必须使用 mjlab 的 history buffer，不另写一套并行历史缓存。

**验收**：

- 配置计算出的 actor shape 为 225、critic shape 为 238；
- 取 actor 最后一帧得到 45 维，顺序与 critic 的本体部分一致；
- history reset 后不会串用上一个 episode 的帧；
- 用少量环境 reset/step 时观测无 NaN；
- 暂不注册正式 DreamWaQ 任务，避免普通 MLP runner 误接收 225 维 actor 输入。

**恢复入口**：优先检查 observation manager 的 group shape、term 顺序和 history reset，不要先排查网络。

### 任务 3：在环境稳定后加入外力、摩擦和负载随机化

**目标**：把文档中的域随机化接入环境，但仍不接入 CENet。

**允许修改**：

- `src/tasks/velocity/config/go2/dreamwaq_env_cfg.py`；
- `src/tasks/velocity/mdp/dreamwaq.py`；
- 如确有必要，只新增一个与 DreamWaQ 外力状态同步的局部辅助类，不改 `mjlab/site-packages`。

**实现范围**：

- 摩擦、轻度 base payload、base COM、轻度 PD/motor strength；
- 使用 `apply_external_force_torque` 对 base_link 施加三轴外力；
- `external_disturbance` 必须读取同一个外力张量；
- reset 和非施力窗口清零外力，不能留下 stale `d_t`；
- 保留配置开关，使 smoke test 可以关闭全部随机化。

**验收**：

- 随机化范围与设计文档一致；
- reset 后外力为零；
- 发生外力事件时 critic 的 `d_t` 与事件张量一致；
- 关闭随机化后环境行为与原 Go2 配置基本一致；
- 不把 `push_by_setting_velocity` 当作论文中的 `d_t`。

**恢复入口**：若失败，先关闭 payload/PD 随机化，只保留摩擦和外力，逐项恢复；不要同时修改 terrain。

### 任务 4：加入两项 DreamWaQ 奖励

**目标**：复用现有 Go2 奖励，只增加二阶动作平滑和功率分布惩罚。

**允许修改**：

- `src/tasks/velocity/mdp/dreamwaq.py`；
- `src/tasks/velocity/config/go2/dreamwaq_env_cfg.py`。

**实现范围**：

- `a_t - 2a_{t-1} + a_{t-2}` 使用 ActionManager 的 raw action history；
- `tau * joint_vel` 使用 `asset.data.actuator_force` 和关节速度；
- 功率方差使用明确的 `unbiased=False`，避免单样本维度产生 NaN；
- 初始权重使用设计文档中的 `-0.01` 和 `-1e-5`；
- 不重写原有 Go2 reward 表，不调整所有旧奖励权重。

**验收**：

- action history reset 后三项均为零；
- 12 个执行器功率维度正确；
- reward manager 单步计算有限值；
- 能分别关闭新增两项做 baseline 对照。

**恢复入口**：只检查 reward 函数和 action/actuator tensor shape，不在此任务调 PPO 超参数。

### 任务 5：单独生成并验证 CENet

**目标**：先让 CENet 在没有环境和 PPO 的情况下通过形状、梯度和数值测试。

**允许新增**：

- `src/tasks/velocity/rl/dreamwaq_model.py`，先只实现 CENet。

**实现范围**：

- 225 → 128 → 64 shared trunk；
- velocity head 3、mu head 16、logvar head 16；
- reparameterization 和 `logvar` clamp；
- decoder 输入 19，输出下一帧 45；
- 提供 deterministic inference 路径，推理时使用 `mu` 而不是随机 ε；
- 暂不实现 actor、critic、PPO、AdaBoot。

**验收**：

- batch 输入 `[B,225]` 时输出速度 `[B,3]`、latent `[B,16]`、重构 `[B,45]`；
- 反向传播后所有 CENet 参数都有有限梯度；
- 极端 logvar 不产生 Inf/NaN；
- 重构目标明确命名为 `next_obs`，防止后续误接当前帧。

**恢复入口**：只读取 model 文件和一个最小 synthetic tensor 测试，不读取环境 manager 或 runner。

### 任务 6：接入 Actor、Critic 和 AdaBoot 前的策略输入

**目标**：在 CENet 稳定后，生成策略和价值网络，但先固定使用仿真真值速度，隔离 AdaBoot 风险。

**允许修改**：

- `src/tasks/velocity/rl/dreamwaq_model.py`；
- `src/tasks/velocity/config/go2/dreamwaq_rl_cfg.py`。

**实现范围**：

- actor 输入 `[o_t(45), v_input(3), z(16)]`，MLP 为 512/256/128/12；
- critic 输入 238，MLP 为 512/256/128/1；
- actor 端默认 detach CENet code；
- play/inference 时不得读取 critic 的特权项；
- 此任务把 `v_input=v_t` 固定为真值，等 PPO 完成后再加入 AdaBoot。

**验收**：

- dummy TensorDict 可完成 actor action、log-prob、critic value；
- actor 输入严格为 64，critic 输入严格为 238；
- deterministic inference 只需要 actor history，不需要 `v_t/d_t/h_t`；
- action distribution 的 old/new 参数可以保存和恢复。

**恢复入口**：先用随机 TensorDict 验证网络，不启动 MuJoCo 训练。

### 任务 7：生成 rollout storage 和 CENet-PPO 更新

**目标**：把 CENet 监督信号接入 PPO，但暂时固定 `p_boot=0`。

**允许新增**：

- `src/tasks/velocity/rl/dreamwaq_ppo.py`，包含 rollout storage 和自定义 PPO 更新。

**必须存储**：

- `obs_history_t`、`critic_obs_t`、`v_t`、`next_obs_t`；
- `boot_mask`、实际 `v_input_t`；
- action、old log-prob、old distribution params、value、return、advantage、reward、done。

**实现范围**：

- CENet velocity/reconstruction/KL 三项损失；
- `next_obs_t` 作为重构目标；
- `done` 只屏蔽 reconstruction loss，保留终止前的 velocity target；
- PPO 更新复用 rollout 中的 `v_input_t`，不能重新抽 boot mask；
- 暂不计算 AdaBoot 的 CV，不改变 `p_boot=0`。

**验收**：

- synthetic rollout 可完成一次 update；
- 三项 CENet loss、PPO loss、梯度裁剪结果均有限；
- 将一条 transition 标为 done 后，reconstruction loss 对该条样本无梯度贡献；
- old/new log-prob 输入一致；
- storage clear 后不会残留上一轮 history 或 next_obs。

**恢复入口**：先用 synthetic storage 重现，再接环境；若 ratio 异常，优先检查 `v_input_t` 是否被重新采样。

### 任务 8：生成 runner、配置和正式任务注册

**目标**：把前面已验证的环境、模型、PPO 接入 mjlab 任务入口，仍然关闭 AdaBoot。

**允许新增/修改**：

- `src/tasks/velocity/rl/dreamwaq_runner.py`；
- `src/tasks/velocity/config/go2/dreamwaq_rl_cfg.py`；
- `src/tasks/velocity/rl/__init__.py`；
- `src/tasks/velocity/config/go2/__init__.py`。

**实现范围**：

- runner 只处理 DreamWaQ task 的 observation timing；
- 注册 `Unitree-Go2-DreamWaQ-Flat` 和 `Unitree-Go2-DreamWaQ-Rough`；
- Flat 先用于 1–2 iteration smoke test；
- checkpoint 保存 actor、critic、CENet、optimizer 和 iteration 状态；
- TensorBoard 先记录 CENet 三项 loss、PPO loss 和 action std；
- 不修改普通 Go2 runner。

**验收**：

- `scripts/list_envs.py --keyword DreamWaQ` 能列出任务；
- Flat 少量环境能完成 1–2 iteration；
- checkpoint 能加载并恢复 CENet；
- play/inference 不读取 critic 特权观测；
- 任务注册链仍符合 `import src.tasks → register_mjlab_task`。

**恢复入口**：先检查 registry、runner class 和 observation key，再检查算法；不要直接改 `scripts/train.py`。

### 任务 9：在 PPO 稳定后加入 AdaBoot

**目标**：只在 CENet-PPO 已经稳定后加入自适应自举。

**允许修改**：

- `src/tasks/velocity/rl/dreamwaq_ppo.py`；
- `src/tasks/velocity/rl/dreamwaq_runner.py`；
- `src/tasks/velocity/config/go2/dreamwaq_rl_cfg.py`。

**实现范围**：

- 使用已完成 episode reward 计算 CV；
- 对负均值、接近零均值和无 completed episode 做 ε、abs 和 clamp 保护；
- 每个 rollout step 生成并保存 `boot_mask`；
- 训练时按 `v_input=where(mask,v_hat,v_true)`，推理时固定 `v_hat`；
- 记录 `AdaBoot/p_boot`、`cv_reward`、`boot_fraction`；
- 提供 `p_boot=0`、`p_boot=1` 和 adaptive 三种模式。

**验收**：

- 任意 reward 符号下 `p_boot∈[0,1]`；
- 没有 completed episode 时不会产生 NaN；
- PPO old/new 输入仍保持一致；
- 训练早期可固定 `p_boot=0`，后续再切换 adaptive；
- 推理路径完全不使用真值速度。

**恢复入口**：若加入 AdaBoot 后 reward 下降，先切回固定 `p_boot=0`，不要回滚 CENet 或 terrain。

### 任务 10：启用 Rough curriculum 和完整温和随机化

**目标**：从 Flat smoke test 进入目标 Rough 任务，逐步打开地形课程和随机化。

**允许修改**：

- `src/tasks/velocity/config/go2/dreamwaq_env_cfg.py`；
- `src/tasks/velocity/config/go2/dreamwaq_rl_cfg.py`，仅调整开关和课程参数。

**执行顺序**：

1. Rough、无随机化、`p_boot=0`；
2. Rough、摩擦和轻度 payload；
3. Rough、外力和轻度观测噪声；
4. adaptive AdaBoot；
5. 完整 terrain/velocity curriculum。

**验收**：

- 每一步都能单独回退；
- TensorBoard 能区分 terrain level、randomization 开关和 p_boot；
- 不出现 stale disturbance、NaN KL 或 decoder 崩溃；
- 保留 Flat、Rough-no-DR、Rough-with-DR、Rough-with-AdaBoot 四组日志。

**恢复入口**：按上面的五步逐项二分，不在一次提交里同时改变 terrain、noise、β 和 AdaBoot。

### 任务 11：推理导出、对照实验和最终验证

**目标**：在训练 checkpoint 可稳定恢复后，才处理导出和最终对照。

**允许修改**：

- `src/tasks/velocity/rl/dreamwaq_runner.py`；
- 必要时只新增网络导出 wrapper；
- 不修改 `deploy/`、`simulate/mujoco/simulate/`。

**实现范围**：

- deterministic CENet 推理；
- policy 输入只包含当前/历史本体观测；
- 保存和加载 `actor + CENet` 推理状态；
- 如需要，生成只面向训练验证的 ONNX，不修改部署控制器；
- 完成 baseline、CENet-only、fixed bootstrap、adaptive bootstrap 四组对照。

**验收**：

- checkpoint reload 后 action 输出在容差内一致；
- 推理路径无法访问 `v_t/d_t/h_t`；
- ONNX 输入输出维度与实际 policy 一致；
- 四组实验的 terrain、seed、command 和评估方式可比较。

## 10. 每个代码任务的中断恢复规则

每个任务完成后，下一次上下文只需要读取本文件对应任务、该任务允许修改的文件和上一任务的验收记录。建议每个任务形成一个独立 Git 提交，提交信息使用 `dreamwaq(task-N): ...`；如果任务失败，不要把半成品扩散到后续任务。

每次任务结束必须报告四项：

1. 实际修改的文件；
2. 已通过的验收命令；
3. 尚未验证的假设；
4. 下一任务的明确入口。

本设计文档只记录目标、接口、文件边界、代码任务和恢复规则。任务执行结果、验证命令和已完成内容统一写入 [Go_DreamWaQ_已完成.md](Go_DreamWaQ_已完成.md)，避免计划和事实混在一起。

