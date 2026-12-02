# 当前项目指导

目标：让 Go2 DreamWaQ 的环境、算法和训练状态容易逐项调试，并支持后续修改指令、地形、课程、奖励。

仅保留任务 `Unitree-Go2-DreamWaQ-Rough-AdaBoot`。没有多机器人、tracking、baseline 或 Flat 任务分支。调试可以关闭课程/随机化或修改生成器，但不新增 task ID。

## 配置与调用关系

`train.py → registry.py → env_cfg.make_env_cfg() / rl_cfg → ManagerBasedRlEnv → rl.runner → rl.ppo → rl.models`。

环境直接创建最终配置，不调用父项目的 velocity/Go2 配置。底层 Manager、传感器与地形基础类仍来自外部 mjlab。

- `terrain.py` 定义生成参数与几何工具，不依赖环境配置。
- `commands.py` 定义指令行为，通过 terrain 的类型识别读取环境当前地形。
- `curriculum.py` 读取实际指令、机器人状态与 terrain 工具，累计回合表现并控制升降级。
- `rewards.py` 定义公式；`rewards.yaml` 设置权重/可调参数；`env_cfg.py` 绑定 Go2 关节、足端和传感器。
- `env_terms.py` 管理外力窗口及观测，不能将速度推扰冒充三轴外力。
- `runner.py` 记录实际活动的事件和课程，保存/恢复模型与环境统计。

## 调试约定

先看最终配置、实际指令和逐回合统计，再修改相应模块。不要在新通用配置层覆盖已有值。

地形有中央平台：pyramid_stairs 出生在顶部，向外先下楼；inverted 出生在底部，向外先上楼。避免仅按类名推断实际运动方向。

观测顺序固定为角速度、重力、指令、关节位置、关节速度、上一动作。Actor 无地形/真实线速度；地形可用于训练奖励和课程。

奖励禁用项保留权重 0，不因历史文档重新打开。启用新项必须同时检查参数绑定和数值尺度。

课程在回合结束时升降级，统计属于升级之前的类型/等级；最大等级不回绕。网络和优化器恢复不代表不兼容布局的逐环境等级也恢复。

小范围验证用 `python -m unittest discover -s tests -v`（先安装项目，或设置 `PYTHONPATH=src`）；真实环境验证用 `tests/smoke_train.py`。不要为了验证迁移启动长期训练。

旧方案、旧完成记录和“先改后移”等安排保存在 history，仅供追溯。当前用户要求和当前代码优先。
