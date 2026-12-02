> 历史资料：路径、配置和阶段安排可能已失效；当前指导见 ../project_guide.md，运行方式见 ../../README.md。

# 要求1 对齐观测接口 + 裁剪“楼梯 Rough”地形
1. Actor 观测 $o_t$（45 维）：按论文式 (1) 对齐为 $[\omega_t(3),\; g_t(3),\; c_t(3),\; \theta_t(12),\; \dot{\theta}_t(12),\; a_{t-1}(12)]$（不含真实线速度，也不含步态相位 phase），并维护一个长度为 $H=5$ 步的历史缓冲 $o_t^H$（50 Hz 下即 100 ms 窗口，展平为 $225$ 维）
2. Critic 特权观测 $s_t$：按论文式 (2) 设为 $[o_t,\; v_t(3),\; d_t(3),\; h_t]$。
3. 地形裁剪与课程：在 Rough 地形生成器里只保留平地 + 轻微随机起伏 + 上/下楼梯 + 缓坡（≤12°），不生成深坑和高坡；保留地形课程（台阶高度从 3~5 cm 逐步升到 7-10）和速度课程。


# 要求2 接入 CENet（$\beta$-VAE + 速度估计器）
1. 按照论文中的网络 共享编码器：225 → 128 → 64 → 19（ELU），输出 3 维估计线速度 $\tilde{v}_t$ + 16 维隐向量 $z_t$（重参数化采样，$\mu_z, \log\sigma_z^2$ 各 16 维）。
2. 解码器：19 → 64 → 128 → 45，将 $[\tilde{v}_t, z_t]$ 重构下一步本体观测 $\tilde{o}_{t+1}$（用于学习前/逆向动力学）（DreamWaQ Section II-C）。
3. Actor 输入变为 $[o_t(45),\; \tilde{v}_t(3),\; z_t(16)]$（共 64 维），网络保持 512 → 256 → 128 → 12。
4. 混合损失（论文式 5–7）：$$\mathcal{L}_{\text{CE}} = \text{MSE}(\tilde{v}_t, v_t) + \text{MSE}(\tilde{o}_{t+1}, o_{t+1}) + \beta D_{\text{KL}}\big(q(z_t \mid o_t^H)\,\Vert{}\,\mathcal{N}(0, I)\big)$$
5. 在

**注意：**
- Rollout 缓存里要额外存 obs_history、真实 base_lin_vel 和 next_obs，且回合 reset（done=True）的那一步要 mask 掉 $\tilde{o}_{t+1}$ 的重构损失，防止状态跳变把解码器训崩。- 喂给 Actor 的 $\tilde{v}_t, z_t$ 要先 .detach()，让 CENet 只由 $\mathcal{L}_{\text{CE}}$ 更新，避免 PPO 梯度干扰表征学习。
- 在 TensorBoard 新增 CENet/vel_mse、CENet/recon_mse、CENet/kl_loss 
# 要求三 加入 AdaBoot（自适应自举）
- 每轮迭代统计各并行环境回合奖励的变异系数 $CV(R) = \text{std}(R)/\text{mean}(R)$，计算自举概率（DreamWaQ Section II-C）：$$p_{\text{boot}} = 1 - \tanh(CV(R)) \in [0, 1]$$
- 前向推理给 Actor 喂速度时，以概率 $p_{\text{boot}}$ 使用 CENet 估计值 $\tilde{v}_t$，以概率 $1 - p_{\text{boot}}$ 使用仿真真值 $v_t$（$z_t$ 始终用 CENet 输出）。同时把 AdaBoot/p_boot 记进 TensorBoard，健康趋势是早期较低、随训练稳步升向 0.8~1.0。

# 要求四
- 直接复用 unitree_rl_mjlab 现有的 Go2 奖励，并叠加 DreamWaQ 论文里的两项特色惩罚：二阶动作平滑 $(a_t - 2a_{t-1} + a_{t-2})^2$ 和 功率均衡 $\text{var}(\tau \cdot \dot{\theta})^2$（DreamWaQ Table I）。
- 加入随机化但是要在尽量温和的范围
包括地面摩擦 + 轻度负载随机化、轻度观测噪声 $\beta$-VAE 的 $\beta$ 系数与 $\log\sigma$ 截断