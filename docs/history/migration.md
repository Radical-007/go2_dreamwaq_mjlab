# 独立项目迁移记录

## 范围

迁移当前工作区的 Go2 DreamWaQ 实现及未提交修改；只支持 Rough AdaBoot 任务。旧训练日志与模型按用户要求保留在原位置。

| 原文件 | 新文件 |
|---|---|
| velocity_env_cfg.py + go2/env_cfgs.py + dreamwaq_env_cfg.py | env_cfg.py，直接装配最终配置 |
| dreamwaq_env_cfg.py 的地形工厂 + dreamwaq_terrain.py | terrain.py |
| velocity_command.py + dreamwaq_command.py | commands.py |
| dreamwaq_curriculum.py | curriculum.py |
| rewards.py + dreamwaq.py 的两项奖励 | rewards.py |
| reward_table.py | env_cfg.py 内的 YAML 加载及绑定 |
| dreamwaq.py 的事件/观测 + 本地 termination | env_terms.py |
| dreamwaq_model/ppo/runner.py | rl/models.py、ppo.py、runner.py |
| dreamwaq_rl_cfg.py | rl_cfg.py |
| unitree_go2 资产 | assets/go2/ |

## 保留和明确化

- 当前 225/238/12 接口、CENet/PPO/AdaBoot 时序、奖励配置、速度范围、课程条件保持。
- terrain generator 原本会将子地形的 10m 配置覆盖为实际 8m；新项目统一声明 8m，消除重复定义，实际生成尺寸保持。
- 奖励库一次绑定所有可选项，未启用项为 0；stock 配置比原配置多几个零权重项，不影响奖励数值。
- stage 开关直接补齐事件，不再构建另一个完整环境。
- 地形预览改用训练地形工厂、真实比例和 Go2，取消其他机器人选择。
- 入口明确导入 mjlab；原脚本曾隐式依赖 import mjlab.tasks 绑定 mjlab 名字。
- play 默认使用本地 checkpoint；取消原来引用不存在的 wandb 参数的分支。
- 无独立 Git 仓库时跳过 Git 日志采集；不影响训练。
- 原 Runner 不同步多 GPU 梯度，新入口明确限制 CPU/单 GPU。
- 原有测试 foot_gait=.3 的预期落后于工作区 YAML（当前已关闭），迁移后按真实配置修正为 0。

## 父项目

DreamWaQ 专属代码、注册、手柄/地形查看脚本、参考实现和测试迁入本项目。
父项目其他任务仍需的共享奖励函数、基础速度指令和 Go2 模型保留各自副本；它们不被本项目导入。共享奖励中的地面采样辅助函数保留在父项目 observations.py，以免剩余调用悬空。
旧指导文档进入 docs/history，并附历史标识，不作为新项目的实施指令。

## 本次验证结果

- 比较迁移前后的 16 组最终配置（训练/回放 × stage 0–3 × paper/stock）；统一有效地形尺寸、排除未启用的零权重项后，其余配置一致。
- 37 项行为/边界测试通过，复制到 /tmp 的项目再次通过相同测试。
- 六环境 CPU 真实仿真完成 PPO/CENet 更新、reset、checkpoint 保存恢复、课程统计和推理一致性检查。
- 从 /tmp 独立目录运行 train.py CLI，完成短回合自动 reset 和一次 PPO 更新；无本项目 Git 元数据也能训练。
- wheel 构建和隔离目标目录安装成功；从安装包编译 Go2（12 执行器），读取 YAML，确认包含全部 16 个网格。
- 父项目原有任务仍可导入，DreamWaQ 注册已移除。
- 未迁移或加载旧训练模型，未迁移旧日志。临时验证模型和日志均位于 /tmp。
- 未验证正式 GPU 长期训练、图形界面实际显示和物理手柄输入；只检查相关入口与地形预览模块导入。
