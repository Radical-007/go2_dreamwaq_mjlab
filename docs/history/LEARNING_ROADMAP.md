> 历史资料：路径、配置和阶段安排可能已失效；当前指导见 ../project_guide.md，运行方式见 ../../README.md。

# Unitree RL Mjlab 学习路线

目标：以本仓库为主线，理解机器人强化学习从任务定义、仿真训练到策略部署的完整流程。第一轮只跟踪一个具体任务，不求读完所有源码。

## 我的现状

- **深度学习与部署**：有深度学习基础，训练和部署过 YOLO，在 RK3588 上部署过 PPOCR。
- **强化学习**：了解基本概念，希望结合实际项目理解机器人强化学习的代码和训练闭环。
- **机器人建模**：有机器人基础，做过串联轮腿机器人的 Simulink 仿真，接触过关节和建模思路；该项目未最终完成。
- **MuJoCo**：会基础操作，能读懂 MJCF。

因此可以直接从本仓库的**任务配置与数据流**切入，不必重新通读深度学习或 MuJoCo 入门教程；PPO、动力学等理论遇到对应代码再补。

## 项目地图

    scripts/train.py → 注册的训练任务 → 环境与机器人配置
                     → mjlab 环境和 MuJoCo 仿真
                     → RSL-RL 的 PPO 训练 → checkpoint / policy.onnx
    scripts/play.py → 本地策略回放
    deploy/ 的 C++ 控制程序 + simulate/ 的独立仿真器 → 仿真部署验证 → 实机

本仓库主要负责**机器人模型、任务定义和部署接入**；环境运行主要依赖 mjlab，PPO 训练实现主要依赖 RSL-RL。注意 simulate/ 是给部署程序使用的独立仿真器，不是 Python 训练环境源码。

| 目录 | 作用 | 第一轮阅读建议 |
| --- | --- | --- |
| scripts/ | 训练、回放、任务列表、动作数据转换入口 | 看 train.py 与 play.py 的主流程 |
| src/assets/robots/ | 各机型 MJCF、网格、执行器、初始状态等 | 只选 Go2 阅读 |
| src/assets/motions/ | 动作跟踪的参考数据 | 学速度控制时先跳过 |
| src/tasks/velocity/ | 速度指令跟踪任务与 PPO 参数 | **核心主线** |
| src/tasks/tracking/ | 人形机器人动作跟踪任务 | 第二轮再读 |
| deploy/ | C++ 推理、观测和动作处理、状态机、机器人通信 | 训练回放后再读 |
| simulate/ | 独立 MuJoCo 仿真器，验证部署控制程序 | 部署阶段再读 |
| doc/、README_zh.md、setup.py | 文档、安装说明和依赖声明 | 按需查看 |
| deploy/thirdparty/、simulate/mujoco/ | 第三方组件和 MuJoCo 配套文件 | 第一轮跳过内部实现 |

## 第一轮：Go2 平地速度跟踪

推荐以 **Unitree-Go2-Flat** 贯穿全程，按以下顺序阅读。

1. **任务入口与注册**：README_zh.md → scripts/train.py → src/tasks/velocity/config/go2/__init__.py。搞清任务名如何对应环境配置、PPO 配置和 runner，以及环境如何交给训练入口。
2. **机器人模型**：src/assets/robots/unitree_go2/xmls/go2.xml → src/assets/robots/unitree_go2/go2_constants.py。确认关节、默认姿态、执行器刚度与阻尼、碰撞配置；理解策略输出对应的关节位置目标。
3. **任务配置**：src/tasks/velocity/velocity_env_cfg.py → src/tasks/velocity/config/go2/env_cfgs.py。先看观测、动作、命令、奖励、终止条件，再看随机化和课程学习；比较 Go2 平地配置对通用任务的修改。特别注意 actor 与 critic 的观测不完全相同。
4. **具体函数**：按配置中的函数引用查 src/tasks/velocity/mdp/ 下的 observations.py、rewards.py、velocity_command.py、terminations.py；有需要再看 curriculums.py。先掌握线速度与角速度跟踪奖励的输入、计算与权重，不必一次看完所有奖励项。
5. **PPO 与训练**：src/tasks/velocity/config/go2/rl_cfg.py → 回到 scripts/train.py → src/tasks/velocity/rl/runner.py。找网络结构、PPO 参数、runner.learn() 调用和 ONNX 导出位置；PPO 内部的采样与参数更新实现暂时不必深挖。
6. **回放和部署**：scripts/play.py → deploy/robots/go2/config/policy/velocity/v0/params/deploy.yaml → deploy/robots/go2/src/State_RLBase.cpp。核对观测顺序、关节映射、默认关节角、动作缩放、控制频率与 ONNX 输入输出。先回放和仿真部署验证，之后再考虑实机。

通用速度任务中的 MuJoCo 物理步长为 0.005 s，decimation 为 4，策略决策间隔因此为 0.02 s（50 Hz）。部署侧的 step_dt 也标为 0.02 s；频率相同只是必要条件，还必须检查观测和关节顺序等定义是否一致。

## 哪些包源码可以先不看？

- **mjlab**：先把它当作构建环境、执行配置的框架使用；想知道配置项在环境 step 中如何运行时，再追具体实现。
- **RSL-RL / rsl_rl**：先读本仓库的 PPO 配置和 runner 接口；要研究 rollout、GAE、PPO 损失函数和优化时，再看算法源码。
- **PyTorch、tyro、mujoco_warp、Unitree SDK**：暂时知道它们分别承担张量计算、命令行解析、仿真加速和通信的职责，遇到接口问题再查。
- **simulate/mujoco/ 与 deploy/thirdparty/**：大部分是上游组件、头文件或库，不是理解本仓库任务设计的起点。
- **其他机器人及 tracking/**：先完成一个 Go2 平地任务，再用 G1 或动作跟踪任务比较差异。

## 阶段性产出

1. 读完第 1～4 步：画出“速度指令 → actor 观测 → 策略动作 → 关节目标 → 仿真 → 奖励和下一观测”的闭环，并为每个箭头标注对应文件与函数。
2. 读完第 5 步：讲清本仓库、mjlab、RSL-RL 的分工，知道样本采集、策略更新和 ONNX 导出各在哪里发生。
3. 读完第 6 步：列出训练端与部署端的一致性检查表，至少包括观测、关节顺序、频率和动作处理。

阅读原则：**任务注册 → 配置中的函数引用 → 函数实现 → 必要时查看框架源码**。不要从项目树顶端逐文件顺读，也不必同时展开所有机型。

补充提醒：当前 scripts/play.py 引用了部分未在 PlayConfig 中定义的字段；第一次回放宜显式指定本地 checkpoint_file，如遇到相关报错，再定位该分支。
