> 历史资料：路径、配置和阶段安排可能已失效；当前指导见 ../project_guide.md，运行方式见 ../../README.md。

# unitree_rl_mjlab 项目结构导航（AI 省 Token 指南）

> **用途**：供 AI 编程助手（Cursor / Claude Code / Codex / Gemini 等）在接手任务前直接读取，快速定位入口、配置、MDP 组件与部署路径，**避免全仓递归扫描**。  
> **上游仓库**：[unitreerobotics/unitree_rl_mjlab](https://github.com/unitreerobotics/unitree_rl_mjlab)（基于 [mjlab](https://github.com/mujocolab/mjlab) + MuJoCo Warp + [rsl_rl](https://github.com/leggedrobotics/rsl_rl)）。

---

## 1. 项目定位与技术栈速览

| 维度 | 说明 |
| :--- | :--- |
| **仓库角色** | Unitree 机器人的强化学习任务层与真机部署层；底层仿真循环、Manager 基类、PPO 训练器分别由外部 Python 包 `mjlab` 与 `rsl_rl` 提供 |
| **支持机型** | 四足：`Go2`、`A2`、`As2`；人形/双足：`G1`（29DoF）、`G1-23Dof`、`R1`、`H1_2`、`H2` |
| **核心任务** | 速度跟踪（`velocity`，含 `Flat` / `Rough`）与动作模仿（`tracking`，BeyondMimic 风格） |
| **标准工作流** | `Train`（`scripts/train.py`）→ `Play`（`scripts/play.py`）→ `Sim2Sim`（`simulate/` + `--network=lo`）→ `Sim2Real`（`deploy/robots/<robot>/`） |
| **已知依赖坑** | 本仓库 `setup.py` 锁定旧版 `mjlab==1.2.0` 与 `mujoco-warp==3.5.0`，但未限制底层上限；若遇 `wp.context` 或 `mjENBL_MULTICCD` 报错，需固定 `warp-lang==1.12.0`、`mujoco==3.5.0`（见 [Issue #46](https://github.com/unitreerobotics/unitree_rl_mjlab/issues/46)、[Issue #47](https://github.com/unitreerobotics/unitree_rl_mjlab/issues/47)）；若最新版 `wandb` 报 `start_method` 校验错，训练时加 `--agent.logger tensorboard` |

---

## 2. 顶层目录树与 AI 扫描策略

```text
unitree_rl_mjlab/
├── scripts/                  # [必读] 训练、回放、任务枚举、动作数据转换入口
├── src/                      # [核心] 全部 Python 源码（任务配置、MDP、机器人资产）
│   ├── tasks/
│   │   ├── velocity/         # [高频] 速度跟踪任务（共享基类 + MDP + 各机型配置）
│   │   └── tracking/         # [按需] 动作模仿任务（仅做 mimic 时读取）
│   └── assets/
│       ├── robots/           # [按需] 各机型 MJCF XML 与关节/PD 常量
│       └── motions/          # [跳过] 原始 CSV/NPZ 动作数据文件
├── deploy/                   # [部署才读] C++ 真机控制器（FSM + ONNX Runtime + CMake）
├── simulate/                 # [部署才读] unitree_mujoco 硬件接口仿真器
├── doc/                      # [按需] 安装文档（setup_zh.md / setup_en.md）
├── logs/                     # [严禁扫描] 运行时生成的权重、TensorBoard 日志与 ONNX
├── setup.py                  # [按需] 包安装与依赖声明
├── README.md / README_zh.md  # [按需] 官方命令示例与任务列表
```

**AI 省 Token 规则**：
1. 仅做 RL 算法/环境开发时，**直接忽略 `deploy/`、`simulate/`、`logs/`、`src/assets/motions/`**。
2. 修改某一机型（如 `go2` 或 `g1`）时，**只读 `src/tasks/velocity/velocity_env_cfg.py` + `src/tasks/velocity/config/<目标机型>/`**，不要遍历其余 7 个机型目录。
3. 找不到 `ManagerBasedRlEnv`、`RewardManager`、`OnPolicyRunner`、`PPO`、`RolloutStorage` 源码时，**不要在本仓库里盲搜**——它们位于 conda 环境的 `site-packages/mjlab/` 与 `site-packages/rsl_rl/` 中。

---

## 3. 重要文件夹与关键文件职责

### 3.1 `scripts/`（命令行入口）

| 文件 | 作用 |
| :--- | :--- |
| `scripts/train.py` | 训练主入口；解析任务 ID、CLI 参数覆盖（`--env.*` / `--agent.*`）、单卡/多卡（`--gpu-ids` + `torchrunx`），调用 `rsl_rl` 的 `OnPolicyRunner` 并同步导出 `policy.onnx` |
| `scripts/play.py` | 仿真验证与回放入口；加载 `--checkpoint_file`（或 `--checkpoint-file`），支持 `--viewer native/viser`、`--num-envs`、`--agent zero/random`、`--video`、`--no-terminations` |
| `scripts/list_envs.py` | 列出所有已注册的 Gym/MJLab 任务 ID，支持 `--keyword go2` 过滤 |
| `scripts/csv_to_npz.py` | 将 `src/assets/motions/` 下的 CSV 参考动作插值并经正运动学转换为训练用 NPZ（仅动作模仿任务需要） |

### 3.2 `src/tasks/velocity/`（速度跟踪任务核心）

| 路径 | 作用 |
| :--- | :--- |
| `src/tasks/velocity/velocity_env_cfg.py` | **最核心工厂文件**（`make_velocity_env_cfg()`）：统一定义基础场景、地形、观测（`actor` / `critic`）、动作、指令（`twist`）、15 项基础奖励、终止条件（`time_out` / `fell_over`）、事件/域随机化与速度课程 |
| `src/tasks/velocity/mdp/rewards.py` | 速度跟踪、姿态（`variable_posture`）、站定、步态（`foot_gait`、`foot_clearance`、`foot_slip`、`soft_landing`）等自定义奖励函数实现（[奖励拆解参考](https://blog.csdn.net/gitblog_00044/article/details/170148182)） |
| `src/tasks/velocity/mdp/`（其余模块） | 观测项、终止条件、课程函数、指令生成器等 MDP 原子函数 |
| `src/tasks/velocity/config/<robot>/env_cfgs.py` | 单个机型（如 `go2`、`g1`）的 `Flat` / `Rough` 环境覆写配置：关节姿态 `std`、步态相位偏移（如 Go2 为 `[0.0, 0.5, 0.5, 0.0]`）、地形/高度扫描开关、特定惩罚项（如双足追加 `self_collisions`） |
| `src/tasks/velocity/config/<robot>/rl_cfg.py` | 单个机型的 PPO / Runner 配置（网络隐藏层 `(512, 256, 128)` + `ELU`、学习率 `1e-3` + `adaptive` 调度、`max_iterations`、`save_interval` 等） |
| `src/tasks/velocity/config/<robot>/__init__.py` | 任务注册入口，将 `Unitree-Go2-Flat`、`Unitree-Go2-Rough`、`Unitree-G1-Flat` 等 ID 绑定到对应的 `env_cfg` 与 `rl_cfg` |

### 3.3 `src/tasks/tracking/`（动作模仿任务）

| 路径 | 作用 |
| :--- | :--- |
| `src/tasks/tracking/mdp/rewards.py` | 全身动作跟踪奖励函数（BeyondMimic 风格） |
| `src/tasks/tracking/mdp/commands.py` | NPZ 参考动作采样与跟踪指令生成 |
| `src/tasks/tracking/config/<robot>/` | 对应机型（如 `g1`、`g1_23dof`）的模仿任务注册与配置 |

### 3.4 `src/assets/`（机器人模型与物理参数）

| 路径 | 作用 |
| :--- | :--- |
| `src/assets/robots/unitree_<robot>/<robot>_constants.py` | 机器人物理常量、MJCF 路径、初始站姿关节角、执行器 PD 增益（`Kp` / `Kd`）与电机规格（例：[g1_constants.py](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/main/src/assets/robots/unitree_g1/g1_constants.py)） |
| `src/assets/robots/unitree_<robot>/` 下的 XML/Mesh | MuJoCo 刚体模型与网格资产 |
| `src/assets/motions/<robot>/` | 动作模仿用的 CSV / NPZ 参考轨迹文件 |

### 3.5 `deploy/` 与 `simulate/`（Sim2Sim / Sim2Real 部署层）

| 路径 | 作用 |
| :--- | :--- |
| `deploy/robots/<robot>/main.cpp` | C++ 控制器入口与有限状态机（FSM：阻尼 / FixStand / RL 控制） |
| `deploy/robots/<robot>/config/config.yaml` | 遥控器按键映射与状态机切换配置 |
| `deploy/robots/<robot>/config/policy/.../exported/policy.onnx` | 训练导出的 ONNX 策略放置目录 |
| `deploy/robots/<robot>/config/policy/.../params/deploy.yaml` | 部署时的观测顺序、缩放、默认关节角、`joint_ids_map`、PD 增益配置（注意部分四足机型存在 `joint_ids_map` 映射问题，见 [Issue #57](https://github.com/unitreerobotics/unitree_rl_mjlab/issues/57)） |
| `simulate/` | 集成的 `unitree_mujoco` 仿真器；编译后配合 `./<robot>_ctrl --network=lo` 先做零风险 Sim2Sim 联调 |

---

## 4. “改什么去哪找”快速路由表

| 开发需求 | 直接定位的文件 |
| :--- | :--- |
| 修改观测项（如对齐 DreamWaQ 45 维本体 + 特权观测） | `src/tasks/velocity/velocity_env_cfg.py` + `src/tasks/velocity/config/<robot>/env_cfgs.py` |
| 修改/新增奖励函数或调整权重 | `src/tasks/velocity/mdp/rewards.py` + `velocity_env_cfg.py` / `config/<robot>/env_cfgs.py` |
| 裁剪 Rough 地形（如只留楼梯、去掉深坑/高坡）或关闭高度扫描可视化 | `src/tasks/velocity/velocity_env_cfg.py` + `config/<robot>/env_cfgs.py`（`TerrainGenerator` 与 `RayCastSensorCfg` 的 `debug_vis`） |
| 调整速度课程、域随机化、推力扰动、终止阈值 | `src/tasks/velocity/velocity_env_cfg.py`（`CurriculumManager` / `EventManager` / `TerminationManager` 配置块） |
| 调整 PPO 超参、学习率、保存间隔、日志后端 | `src/tasks/velocity/config/<robot>/rl_cfg.py` 或命令行 `--agent.*` 覆盖 |
| 接入自定义网络/算法（如 CENet / TCN / AdaBoot） | 本仓库新建/覆写自定义 Runner/Policy 配置（`rl_cfg.py` + `scripts/train.py`），或对接外部 `site-packages/rsl_rl/` 的 `OnPolicyRunner` / `PPO` / `RolloutStorage` |
| 修改电机 PD 参数、默认站姿、关节限位 | `src/assets/robots/unitree_<robot>/<robot>_constants.py` |
| 修改真机 C++ 推理或按键状态机 | `deploy/robots/<robot>/main.cpp` 与 `config/config.yaml` |

---

## 5. 常用命令与产物路径约定

* **查询已注册任务**：`python scripts/list_envs.py --keyword go2`
* **启动训练（推荐本地加 TensorBoard）**：
  `python scripts/train.py Unitree-Go2-Flat --env.scene.num-envs=1024 --agent.logger tensorboard`
* **断点续训**：在训练命令后追加 `--agent.resume=True`
* **可视化训练曲线**：`tensorboard --logdir logs/rsl_rl/go2_velocity`
* **仿真回放验证**：
  `python scripts/play.py Unitree-Go2-Flat --checkpoint_file=logs/rsl_rl/go2_velocity/<时间戳>/model_<iter>.pt --num-envs 1 --viewer native`
  *(无桌面/SSH 环境将 `--viewer native` 换为 `--viewer viser`)*
* **默认训练产物路径**：
  `logs/rsl_rl/<robot>_(velocity|tracking)/<YYYY-MM-DD_HH-MM-SS>/` 下包含 `model_<iter>.pt`、自动导出的 `policy.onnx` 以及 TensorBoard `events.out.tfevents.*`（[完整指南参考](https://blog.csdn.net/gitblog_00960/article/details/170131855)）。
