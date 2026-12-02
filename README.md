# Go2 DreamWaQ · mjlab

只支持 `Unitree-Go2-DreamWaQ-Rough-AdaBoot`。本目录可以整个剪切到其他位置独立使用，不依赖父项目的 Python 包、资源或 Git 元数据。旧训练日志、模型不迁入。

这个项目是根据宇树的http://github.com/unitreerobotics/unitree_rl_mjlab
改写的，我的目的是在go2上复现dreamwaq
原来项目是在官网项目下改的，现在独立出来为了方便debug
history 是之前的项目文档，之后可能会有很多大改，所以这些的参考意义不大

## 安装

建议使用 Python 3.11 和独立 conda/venv 环境。已有 `unitree_rl_mjlab` 环境也可继续用于本项目。

```bash
conda activate unitree_rl_mjlab
cd Go2_DreamWaq_mjlab
python -m pip install -e .
```

`pyproject.toml` 固定 mjlab 1.2.0、rsl-rl-lib 5.0.1、MuJoCo/MuJoCo Warp 3.5.0、Warp 1.12.0 和 Tyro 1.0.16。需要兼容的 NVIDIA 驱动进行 GPU 训练；CPU 可用于小规模调试。

直接运行 `scripts/*.py` 会定位本目录的 `src/`，不要求设置父项目的 `PYTHONPATH`。安装后的包名为 `go2_dreamwaq`。

## 训练、续训与查看

以下命令在本项目根目录执行。

```bash
python scripts/train.py Unitree-Go2-DreamWaQ-Rough-AdaBoot --randomization-stage 1 --env.scene.num-envs 1024

python scripts/train.py Unitree-Go2-DreamWaQ-Rough-AdaBoot --randomization-stage 1 --env.scene.num-envs 1024 --agent.resume True --agent.load-run <run目录名> --agent.load-checkpoint model_100.pt --agent.max-iterations 1000

python scripts/play.py Unitree-Go2-DreamWaQ-Rough-AdaBoot --checkpoint-file <model.pt路径> --num-envs 1 --viewer native

python scripts/play_gamepad.py Unitree-Go2-DreamWaQ-Rough-AdaBoot --checkpoint-file <model.pt路径> --num-envs 1

python scripts/visualize_terrain.py

tensorboard --logdir logs/rsl_rl/go2_dreamwaq
```

训练结果写入当前工作目录的 `logs/rsl_rl/go2_dreamwaq/<run>/`。每次训练保存最终环境/算法配置，以及实际使用的奖励 YAML。`max_iterations` 是载入之后新增的迭代次数，沿用原 Runner 语义。

`play.py` 不传 checkpoint 时选择本项目最近的本地 run/model；手柄脚本保留现有轴映射、死区和无手柄报错行为。Linux `/dev/input/js*` 可直接使用；需要 pygame 后端时安装 `python -m pip install -e '.[gamepad]'`。

仅支持 CPU/单 GPU。原 DreamWaQ Runner 没有实现跨进程梯度同步，因此多 GPU 入口明确报错。

## 修改与调试入口

| 内容 | 文件 |
|---|---|
| 环境装配、观测、事件、随机化范围、奖励绑定、终止 | `src/go2_dreamwaq/env_cfg.py` |
| 指令采样、专项模式、heading/standing、可视化控制 | `src/go2_dreamwaq/commands.py` |
| 六类地形、8列×5级、几何参数、地形识别、扫描采样 | `src/go2_dreamwaq/terrain.py` |
| 逐回合课程、升降级、统计及保存状态 | `src/go2_dreamwaq/curriculum.py` |
| 奖励公式 | `src/go2_dreamwaq/rewards.py` |
| 奖励权重、参数和启用情况 | `src/go2_dreamwaq/rewards.yaml` |
| 外力窗口、扰动力观测、本地终止函数 | `src/go2_dreamwaq/env_terms.py` |
| CENet/Actor/Critic、PPO/AdaBoot、训练循环 | `src/go2_dreamwaq/rl/` |
| 网络与算法超参 | `src/go2_dreamwaq/rl_cfg.py` |
| PD、关节初始姿态、碰撞和机器人资源 | `src/go2_dreamwaq/assets/go2/` |

默认 Actor 接收 5×45=225 维本体历史，Critic 为 238 维；动作 12 维、50 Hz。训练启用 AdaBoot adaptive、地形课程，默认随机化 stage 3；回放默认 stage 0、关闭课程与旋转/楼梯专项采样。

域随机化仍由 `--randomization-stage {0,1,2,3}` 控制：0 关闭域随机化/观测噪声；1 摩擦/负载/质心；2 增加外力/噪声；3 增加 PD/编码器偏置/速度推扰。stage 0 仍有随机出生姿态和随机指令。

地形查看工具默认使用训练的地形工厂与列比例，GUI 修改只影响预览，不写回训练代码。楼梯每方向占两列，其余类型各一列。所有生成块统一为 8m×8m。

当前 `paper` 是工程增强奖励配置，不宣称逐项等同论文。`foot_gait` 和 `angular_momentum` 当前权重为 0；保留函数和 `stock` 配置供调试。

## 验证

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
python tests/smoke_train.py --output /tmp/go2-dreamwaq-smoke
```

集成检查创建真实六类地形环境，执行小规模 PPO/CENet 更新，验证 reset、checkpoint、课程统计及推理。测试产物只写到指定 output 目录。可加 `--device cuda:0` 或 `--checkpoint <旧model.pt>`。

当前实现与迁移记录见 [docs/project_guide.md](docs/project_guide.md) 和 [docs/migration.md](docs/migration.md)。`docs/history/` 是历史资料，不作为当前配置或实施顺序的依据。`reference_codes/` 仅用于参考，不参与运行时导入。
