"""实时滚动安全强化学习求解器：集中式 CVaR-SAC 与分布式拓扑感知 GNN-MAPPO。

本模块包含两类互补的实时滚动 RL 控制器，均严格在统一的日前健康包络与
两级硬安全层接口内运行（亦可通过关闭环境安全层复现无约束 Vanilla-SAC 对照）：

1. 主方法 —— 集中式风险敏感安全强化学习（CentralizedCVaRSACAgent）：
   - 采用 K=16 分位数分布式 Critic（QuantileCritic），显式优化低尾 CVaR 风险，
     同时通过环境物理账本自然耦合电费、算力违约与电池边际折寿代价；
   - 支持 GPU（CUDA）离线回放训练、观测在线标准化（评估期严格冻结）以及
     纯因果信念锚定热启动，确保跨 365 天多季节与宽 SOH 区间稳定收敛。

2. 分布式扩展 —— 拓扑感知图神经网络多智能体强化学习（DistributedGNNMAPPOAgent）：
   - 各零排放区（ZEA）共享参数的去中心化 GNN 策略网络（GNNDecentralizedActor），
     沿 IEEE 33 节点馈线区域图邻接矩阵 env.zea_graph_adj 进行两跳消息传递；
   - 训练期采用集中式图池化值函数（CTDEGraphCritic）计算 GAE 优势，执行期完全去中心化；
   - 天然支持零样本多区域规模扩展（Z ∈ {4, 6, 8, 10, 15, 20}）及云–边通信丢包鲁棒性测试。
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .annual_coupled_env import AnnualCoupledZEAEnv
from .training_progress import TrainingProgressMonitor


def _select_compute_device(prefer_cuda: bool = True) -> torch.device:
    """优先选择可用的 CUDA GPU，否则回退至 CPU。"""
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class RunningObsNormalizer:
    """在线均值/方差观测标准化器（训练期更新，评估期严格冻结以满足因果性）。"""

    def __init__(self, obs_dim: int):
        self.mean = np.zeros(obs_dim, dtype=np.float64)
        self.var = np.ones(obs_dim, dtype=np.float64)
        self.count = 1e-4

    def update(self, batch_obs: np.ndarray):
        """使用 Welford 增量公式更新观测均值与方差。"""
        arr = np.asarray(batch_obs, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        batch_mean = arr.mean(axis=0)
        batch_var = arr.var(axis=0)
        batch_count = arr.shape[0]
        delta = batch_mean - self.mean
        total_count = self.count + batch_count
        self.mean = self.mean + delta * batch_count / total_count
        m_prev = self.var * self.count
        m_batch = batch_var * batch_count
        m2 = m_prev + m_batch + (delta ** 2) * self.count * batch_count / total_count
        self.var = m2 / max(total_count, 1e-6)
        self.count = total_count

    def normalize(self, obs: np.ndarray) -> np.ndarray:
        """标准化观测并裁剪至 [-6, 6]，防止异常尖峰导致梯度爆炸。"""
        return np.clip((obs - self.mean) / np.sqrt(self.var + 1e-6), -6.0, 6.0).astype(np.float32)

    def state_dict(self) -> Dict[str, np.ndarray]:
        """导出标准化统计量（保持与已保存检查点完全兼容的键名）。"""
        return {"mean": self.mean.copy(), "var": self.var.copy(), "count": np.array([self.count])}

    def load_state_dict(self, state: Dict[str, np.ndarray]):
        """从检查点恢复标准化统计量。"""
        self.mean = state["mean"].copy()
        self.var = state["var"].copy()
        self.count = float(state["count"][0])


def compute_causal_belief_anchor_action(env: AnnualCoupledZEAEnv) -> np.ndarray:
    """计算严格因果的信念空间非线性锚定动作，形状为 (Z, 4)，范围 [-1, 1]。

    仅依赖当前时刻的因果卡尔曼信念、含噪量测、当期分时电价、电池边际折寿价 c_deg
    以及已发布的日前包络，绝不使用任何未来真实信息。用于在 RL 早期训练中提供稳定
    的行为克隆热启动（Behavioral Warm-Start），随后平滑衰减退出。
    """
    slot_idx = env.current_slot
    day_idx = env.current_day
    da_slot = env.day_ahead_env.at_slot(slot_idx)
    _, _, marginal_deg_price = env.compute_battery_flexibility_and_price(slot_idx)
    buy_price = float(env.ds.buy_price_cny_kwh[day_idx, slot_idx])
    sell_price = float(env.ds.sell_price_cny_kwh[day_idx, slot_idx])
    day_mean_buy_price = float(np.mean(env.ds.buy_price_cny_kwh[day_idx]))

    # 1. EV 充电/V2G 因果目标：跟踪信念充电需求，同时在高电价/高温时段主动克制或 V2G 套利
    ev_req_est_kw = (0.58 * env.belief_state[:, 0] + 0.42 * env.raw_telemetry_norm[:, 0]) * env.max_ev_charge_kw
    v2g_net_margin = sell_price - (marginal_deg_price * 0.85 + 0.14)
    low_ev_pressure = ev_req_est_kw < 0.72 * da_slot["p_ref_ch"]
    ev_target_kw = np.where(
        (v2g_net_margin > 0.06) & low_ev_pressure & (env.fleet_soc > 0.48) & (env.cell_temp_c < 37.5),
        np.maximum(da_slot["u_ch_lo"], da_slot["p_ref_ch"] - 0.65 * da_slot["r_down_ch"]),
        ev_req_est_kw * np.where(buy_price > 1.15 * day_mean_buy_price, 0.94, 1.03),
    )
    # 极端电芯高温保护（>38°C 时主动压低激进充电速率，减少循环+日历协同退化）
    ev_target_kw = np.where(
        env.cell_temp_c > 38.0,
        np.minimum(ev_target_kw, 0.88 * da_slot["p_ref_ch"]),
        ev_target_kw,
    )

    # 映射为日前充电残差动作 a0 ∈ [-1, 1]
    delta_ev_kw = ev_target_kw - da_slot["p_ref_ch"]
    act_ev_norm = np.where(
        delta_ev_kw >= 0.0,
        delta_ev_kw / np.maximum(da_slot["r_up_ch"], 1e-3),
        delta_ev_kw / np.maximum(da_slot["r_down_ch"], 1e-3),
    )

    # 2. 边缘算力、IDL 跨区迁移与 VFC 辅助因果目标：优先利用低价迁移吸收溢出，避免高凸电耗
    svc_arrival_est = env.raw_telemetry_norm[:, 1] * env.max_service_unit
    bdl_queue_est = env.belief_state[:, 1] * env.max_service_unit
    svc_need_unit = 0.86 * svc_arrival_est + 0.55 * bdl_queue_est
    mig_target_unit = np.clip(
        0.32 * np.maximum(svc_need_unit - da_slot["s_ref"], 0.0) + 0.12 * da_slot["b_mig_bar"],
        0.0,
        da_slot["b_mig_bar"],
    )
    svc_target_unit = np.maximum(0.0, svc_need_unit - mig_target_unit)
    vfc_target_unit = np.clip(
        0.75 * np.maximum(svc_target_unit - (da_slot["s_ref"] + da_slot["r_up_sv"]), 0.0),
        0.0,
        env.max_vfc_unit,
    )

    delta_svc_unit = svc_target_unit - da_slot["s_ref"]
    act_sv_norm = np.where(
        delta_svc_unit >= 0.0,
        delta_svc_unit / np.maximum(da_slot["r_up_sv"], 1e-3),
        delta_svc_unit / np.maximum(da_slot["r_down_sv"], 1e-3),
    )
    act_mig_norm = 2.0 * (mig_target_unit / np.maximum(da_slot["b_mig_bar"], 1e-3)) - 1.0
    act_vfc_norm = 2.0 * (vfc_target_unit / np.maximum(env.max_vfc_unit, 1e-3)) - 1.0
    return np.clip(
        np.stack([act_ev_norm, act_sv_norm, act_mig_norm, act_vfc_norm], axis=1), -1.0, 1.0
    ).astype(np.float32)


# ==============================================================================
# 1. 主方法：集中式分位数分布 CVaR-SAC 安全强化学习控制器
# ==============================================================================


class GaussianActor(nn.Module):
    """集中式压缩高斯策略网络（tanh-Squashed Gaussian Actor）。"""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.mu = nn.Linear(hidden_dim, act_dim)
        self.log_std = nn.Linear(hidden_dim, act_dim)

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        hidden = self.net(obs)
        mu = self.mu(hidden)
        log_std = torch.clamp(self.log_std(hidden), -4.5, 0.5)
        return mu, log_std

    def sample(self, obs: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        """重参数化采样动作并计算雅可比修正后的对数概率密度。"""
        mu, log_std = self.forward(obs)
        if deterministic:
            return torch.tanh(mu), torch.zeros(obs.shape[0], 1, device=obs.device)
        std = log_std.exp()
        dist = torch.distributions.Normal(mu, std)
        pre_tanh = dist.rsample()
        action = torch.tanh(pre_tanh)
        log_prob = (dist.log_prob(pre_tanh) - torch.log(1.0 - action.pow(2) + 1e-6)).sum(dim=-1, keepdim=True)
        return action, log_prob


class QuantileCritic(nn.Module):
    """分布式分位数价值网络，输出 K 个回报分位数用于低尾 CVaR 风险敏感优化。"""

    def __init__(self, obs_dim: int, act_dim: int, n_quantiles: int = 16, hidden_dim: int = 256):
        super().__init__()
        self.n_q = n_quantiles
        self.net = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, n_quantiles),
        )

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([obs, act], dim=-1))


@dataclass
class CVaRSACTrainConfig:
    """集中式 CVaR-SAC 训练超参数配置。"""

    n_episodes: int = 240          # 在线强化学习训练总天数（每回合 24 小时）
    batch_size: int = 128          # 经验回放单次梯度更新批量大小
    gamma: float = 0.96            # 折扣因子
    tau: float = 0.008             # 目标网络软更新系数
    lr_actor: float = 3e-4         # 策略网络学习率
    lr_critic: float = 5e-4        # 双分位数 Critic 学习率
    alpha_ent: float = 0.04        # 熵正则温度系数
    cvar_tail_frac: float = 0.25   # 低尾风险截断比例（优化最差 25% 回报分位数）
    risk_weight: float = 0.35      # CVaR 风险项相对期望回报的权重
    bc_warm_steps: int = 180       # 因果信念热启动监督步数
    bc_decay_episodes: int = 80    # 软锚定正则线性衰减回合数
    reward_scale: float = 1e-3     # 奖励缩放因子（将 ~500 CNY/slot 缩放至 ~0.5）
    seed: int = 0
    use_cuda: bool = True
    use_warm_start: bool = True    # False 时退化为纯从零探索的 Vanilla-SAC 对照
    show_progress: bool = True     # 是否实时打印训练进度条、预估剩余时间与 loss 变化


class CentralizedCVaRSACAgent:
    """已训练的集中式 CVaR-SAC 安全强化学习滚动控制器（论文主方法）。"""

    def __init__(self, obs_dim: int, n_zones: int, device: torch.device, name: str = "Safe-RL"):
        self.obs_dim = obs_dim
        self.n_zones = n_zones
        self.act_dim = n_zones * 4
        self.device = device
        self.name = name
        self.actor = GaussianActor(obs_dim, self.act_dim).to(device)
        self.norm = RunningObsNormalizer(obs_dim)
        self.train_history: List[Dict[str, float]] = []
        self.train_time_s: float = 0.0

    @torch.no_grad()
    def select_rl_action(
        self, global_obs: np.ndarray, _zone_obs: np.ndarray, _env: AnnualCoupledZEAEnv
    ) -> np.ndarray:
        """评估期确定性推理：输出归一化残差动作 (Z, 4)。"""
        self.actor.eval()
        obs_tensor = torch.as_tensor(
            self.norm.normalize(global_obs), dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        act_tensor, _ = self.actor.sample(obs_tensor, deterministic=True)
        return act_tensor.squeeze(0).cpu().numpy().reshape(self.n_zones, 4)

    def save(self, checkpoint_path: str):
        """保存策略权重、冻结标准化器与训练日志至 .pt 检查点。"""
        torch.save(
            {
                "obs_dim": self.obs_dim,
                "n_zones": self.n_zones,
                "actor": self.actor.state_dict(),
                "norm": self.norm.state_dict(),
                "train_history": self.train_history,
                "train_time_s": self.train_time_s,
            },
            checkpoint_path,
        )

    @classmethod
    def load(cls, checkpoint_path: str, prefer_cuda: bool = True, name: str = "Safe-RL") -> "CentralizedCVaRSACAgent":
        """从 .pt 检查点恢复集中式 CVaR-SAC 控制器。"""
        device = _select_compute_device(prefer_cuda)
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        agent = cls(ckpt["obs_dim"], ckpt["n_zones"], device, name=name)
        agent.actor.load_state_dict(ckpt["actor"])
        agent.norm.load_state_dict(ckpt["norm"])
        agent.train_history = ckpt.get("train_history", [])
        agent.train_time_s = float(ckpt.get("train_time_s", 0.0))
        return agent


def _compute_quantile_huber_loss(
    pred_quantiles: torch.Tensor, target_quantiles: torch.Tensor, quantile_taus: torch.Tensor
) -> torch.Tensor:
    """计算两两配对的分位数 Huber 回归损失，用于分布式 QR-DQN / IQN 风格 Critic 更新。"""
    # pred_quantiles: (B, K), target_quantiles: (B, K) -> td_error: (B, K, K)
    td_error = target_quantiles.unsqueeze(1) - pred_quantiles.unsqueeze(2)
    huber_loss = torch.where(td_error.abs() <= 1.0, 0.5 * td_error.pow(2), td_error.abs() - 0.5)
    asymmetric_weight = (quantile_taus.view(1, -1, 1) - (td_error.detach() < 0).float()).abs()
    return (asymmetric_weight * huber_loss).mean()


def train_centralized_cvar_sac(
    env: AnnualCoupledZEAEnv,
    train_days: Sequence[int],
    cfg: Optional[CVaRSACTrainConfig] = None,
    name: str = "Safe-RL",
) -> CentralizedCVaRSACAgent:
    """在指定训练日集合上训练集中式 CVaR-SAC 安全强化学习控制器。"""
    c = cfg or CVaRSACTrainConfig()
    start_time = time.perf_counter()
    torch.manual_seed(c.seed)
    np.random.seed(c.seed)
    rng = np.random.default_rng(c.seed)
    device = _select_compute_device(c.use_cuda)

    init_global_obs, _ = env.reset_day(int(train_days[0]), reset_health=True)
    obs_dim = len(init_global_obs)
    act_dim = env.n_zones * 4
    agent = CentralizedCVaRSACAgent(obs_dim, env.n_zones, device, name=name)

    critic_1 = QuantileCritic(obs_dim, act_dim, n_quantiles=16).to(device)
    critic_2 = QuantileCritic(obs_dim, act_dim, n_quantiles=16).to(device)
    target_critic_1 = QuantileCritic(obs_dim, act_dim, n_quantiles=16).to(device)
    target_critic_2 = QuantileCritic(obs_dim, act_dim, n_quantiles=16).to(device)
    target_critic_1.load_state_dict(critic_1.state_dict())
    target_critic_2.load_state_dict(critic_2.state_dict())

    opt_actor = torch.optim.Adam(agent.actor.parameters(), lr=c.lr_actor)
    opt_critic = torch.optim.Adam(list(critic_1.parameters()) + list(critic_2.parameters()), lr=c.lr_critic)
    quantile_taus = torch.linspace(0.5 / 16.0, 1.0 - 0.5 / 16.0, 16, device=device)
    k_cvar_tail = max(1, int(round(16 * c.cvar_tail_frac)))

    # 预分配定长循环回放池（避免 Python list 频繁拷贝）
    buffer_cap = max(8000, c.n_episodes * 24 + 2000)
    buf_obs = np.zeros((buffer_cap, obs_dim), dtype=np.float32)
    buf_act = np.zeros((buffer_cap, act_dim), dtype=np.float32)
    buf_rew = np.zeros((buffer_cap, 1), dtype=np.float32)
    buf_next_obs = np.zeros((buffer_cap, obs_dim), dtype=np.float32)
    buf_done = np.zeros((buffer_cap, 1), dtype=np.float32)
    buf_anchor_act = np.zeros((buffer_cap, act_dim), dtype=np.float32)
    write_ptr, buffer_size = 0, 0

    def _push_transition(s, a, r, ns, d, a_anchor):
        nonlocal write_ptr, buffer_size
        buf_obs[write_ptr] = s
        buf_act[write_ptr] = a
        buf_rew[write_ptr, 0] = r
        buf_next_obs[write_ptr] = ns
        buf_done[write_ptr, 0] = d
        buf_anchor_act[write_ptr] = a_anchor
        write_ptr = (write_ptr + 1) % buffer_cap
        buffer_size = min(buffer_size + 1, buffer_cap)

    # 阶段 1：因果信念锚定热启动（Vanilla-SAC 对照会关闭此阶段）
    if c.use_warm_start:
        n_seed_days = min(32, len(train_days))
        sampled_seed_days = rng.choice(train_days, size=n_seed_days, replace=False)
        for seed_day in sampled_seed_days:
            # 随机化年初至年末全范围 SOH [0.91, 0.985]，确保策略对跨年退化具备泛化力
            init_soh = np.full(env.n_zones, float(rng.uniform(0.91, 0.985)))
            env.reset_annual(seed=int(rng.integers(0, 100000)), init_soh=init_soh)
            global_obs, _ = env.reset_day(int(seed_day), reset_health=False)
            done = False
            while not done:
                agent.norm.update(global_obs)
                anchor_flat = compute_causal_belief_anchor_action(env).reshape(-1)
                noisy_act = np.clip(
                    anchor_flat + rng.normal(0.0, 0.08, size=act_dim), -1.0, 1.0
                ).astype(np.float32)
                next_global_obs, _, reward, done, _ = env.step_rl_action(noisy_act.reshape(env.n_zones, 4))
                agent.norm.update(next_global_obs)
                _push_transition(global_obs, noisy_act, reward * c.reward_scale, next_global_obs, float(done), anchor_flat)
                global_obs = next_global_obs

        # 对策略网络执行短暂行为克隆预热
        for _ in range(c.bc_warm_steps):
            batch_idx = rng.integers(0, buffer_size, size=min(c.batch_size, buffer_size))
            batch_s = torch.as_tensor(agent.norm.normalize(buf_obs[batch_idx]), device=device)
            batch_anchor = torch.as_tensor(buf_anchor_act[batch_idx], device=device)
            mu, _ = agent.actor(batch_s)
            loss_bc = F.mse_loss(torch.tanh(mu), batch_anchor)
            opt_actor.zero_grad()
            loss_bc.backward()
            torch.nn.utils.clip_grad_norm_(agent.actor.parameters(), 2.0)
            opt_actor.step()

    # 阶段 2：跨季节随机化 SOH 的在线离策略 CVaR-SAC 强化学习
    pbar = TrainingProgressMonitor(f"{name} s{c.seed}", c.n_episodes, enabled=c.show_progress)
    for episode_idx in range(c.n_episodes):
        day_ep = int(train_days[int(rng.integers(0, len(train_days)))])
        init_soh = np.full(env.n_zones, float(rng.uniform(0.905, 0.985)))
        env.reset_annual(seed=c.seed * 1000 + episode_idx, init_soh=init_soh)
        global_obs, _ = env.reset_day(day_ep, reset_health=False)
        ep_total_cost = 0.0
        ep_loss_q_list: List[float] = []
        ep_loss_a_list: List[float] = []
        done = False

        while not done:
            agent.norm.update(global_obs)
            anchor_flat = (
                compute_causal_belief_anchor_action(env).reshape(-1)
                if c.use_warm_start
                else np.zeros(act_dim, dtype=np.float32)
            )
            with torch.no_grad():
                agent.actor.eval()
                obs_t = torch.as_tensor(agent.norm.normalize(global_obs), device=device).unsqueeze(0)
                act_t, _ = agent.actor.sample(obs_t, deterministic=False)
                act_np = act_t.squeeze(0).cpu().numpy()

            next_global_obs, _, reward, done, info = env.step_rl_action(act_np.reshape(env.n_zones, 4))
            ep_total_cost += info["total_cost"]
            _push_transition(global_obs, act_np, reward * c.reward_scale, next_global_obs, float(done), anchor_flat)
            global_obs = next_global_obs

            if buffer_size >= c.batch_size:
                agent.actor.train()
                batch_idx = rng.integers(0, buffer_size, size=c.batch_size)
                bs = torch.as_tensor(agent.norm.normalize(buf_obs[batch_idx]), device=device)
                ba = torch.as_tensor(buf_act[batch_idx], device=device)
                br = torch.as_tensor(buf_rew[batch_idx], device=device)
                bns = torch.as_tensor(agent.norm.normalize(buf_next_obs[batch_idx]), device=device)
                bd = torch.as_tensor(buf_done[batch_idx], device=device)

                with torch.no_grad():
                    next_act, next_logp = agent.actor.sample(bns, deterministic=False)
                    target_q_min = torch.minimum(target_critic_1(bns, next_act), target_critic_2(bns, next_act))
                    target_q = br + c.gamma * (1.0 - bd) * (target_q_min - c.alpha_ent * next_logp)

                loss_critic = (
                    _compute_quantile_huber_loss(critic_1(bs, ba), target_q, quantile_taus)
                    + _compute_quantile_huber_loss(critic_2(bs, ba), target_q, quantile_taus)
                )
                opt_critic.zero_grad()
                loss_critic.backward()
                torch.nn.utils.clip_grad_norm_(list(critic_1.parameters()) + list(critic_2.parameters()), 5.0)
                opt_critic.step()

                # 风险敏感 CVaR 策略梯度更新：兼顾均值 Q 与最差 25% 分位低尾 CVaR
                pred_act, pred_logp = agent.actor.sample(bs, deterministic=False)
                pred_q = torch.minimum(critic_1(bs, pred_act), critic_2(bs, pred_act))
                q_mean = pred_q.mean(dim=-1, keepdim=True)
                q_cvar = torch.sort(pred_q, dim=-1).values[:, :k_cvar_tail].mean(dim=-1, keepdim=True)
                q_risk_adjusted = (1.0 - c.risk_weight) * q_mean + c.risk_weight * q_cvar
                loss_actor = (c.alpha_ent * pred_logp - q_risk_adjusted).mean()

                # 前期平滑衰减的软锚定约束，避免价值函数尚未收敛时策略剧烈发散
                if c.use_warm_start and episode_idx < c.bc_decay_episodes:
                    anchor_weight = 0.25 * (1.0 - episode_idx / float(c.bc_decay_episodes))
                    batch_anchor = torch.as_tensor(buf_anchor_act[batch_idx], device=device)
                    loss_actor = loss_actor + anchor_weight * F.mse_loss(pred_act, batch_anchor)

                opt_actor.zero_grad()
                loss_actor.backward()
                torch.nn.utils.clip_grad_norm_(agent.actor.parameters(), 2.0)
                opt_actor.step()
                ep_loss_q_list.append(float(loss_critic.item()))
                ep_loss_a_list.append(float(loss_actor.item()))

                # Polyak 软更新双目标 Critic 网络
                with torch.no_grad():
                    for p_src, p_dst in zip(critic_1.parameters(), target_critic_1.parameters()):
                        p_dst.data.mul_(1.0 - c.tau).add_(c.tau * p_src.data)
                    for p_src, p_dst in zip(critic_2.parameters(), target_critic_2.parameters()):
                        p_dst.data.mul_(1.0 - c.tau).add_(c.tau * p_src.data)

        mean_lq = float(np.mean(ep_loss_q_list)) if ep_loss_q_list else 0.0
        mean_la = float(np.mean(ep_loss_a_list)) if ep_loss_a_list else 0.0
        pbar.update(episode_idx + 1, {"cost": ep_total_cost, "loss_q": mean_lq, "loss_a": mean_la})
        if (episode_idx + 1) % 10 == 0 or episode_idx == 0:
            agent.train_history.append({
                "episode": episode_idx + 1,
                "daily_cost": float(ep_total_cost),
                "loss_critic": mean_lq,
                "loss_actor": mean_la,
                "elapsed_s": float(time.perf_counter() - start_time),
            })

    pbar.close()
    agent.actor.eval()
    agent.train_time_s = time.perf_counter() - start_time
    return agent


# ==============================================================================
# 2. 分布式扩展：拓扑感知图神经网络多智能体近端策略优化（GNN-MAPPO / CTDE）
# ==============================================================================


class GNNDecentralizedActor(nn.Module):
    """参数共享的去中心化区域 GNN 策略网络，原生支持任意区域规模 Z ∈ {4..20}。"""

    def __init__(self, node_dim: int = 18, act_dim: int = 4, hidden_dim: int = 128):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(node_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        # 两层馈线拓扑消息传递层（残差自身映射 + 邻域聚合映射）
        self.msg1 = nn.Linear(hidden_dim, hidden_dim)
        self.self1 = nn.Linear(hidden_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.msg2 = nn.Linear(hidden_dim, hidden_dim)
        self.self2 = nn.Linear(hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.head_mu = nn.Linear(hidden_dim, act_dim)
        self.log_std = nn.Parameter(torch.full((act_dim,), -1.6))

    def forward(self, zone_obs: torch.Tensor, adj_matrix: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """沿区域馈线邻接矩阵执行两跳消息传递，输出各区动作均值与标准差。

        参数:
            zone_obs: (B, Z, node_dim) 各区局部观测张量
            adj_matrix: (Z, Z) 行归一化馈线区域图邻接矩阵
        """
        hidden = self.enc(zone_obs)
        agg_hop1 = torch.matmul(adj_matrix, hidden)
        hidden = F.silu(self.ln1(self.self1(hidden) + self.msg1(agg_hop1)))
        agg_hop2 = torch.matmul(adj_matrix, hidden)
        hidden = F.silu(self.ln2(self.self2(hidden) + self.msg2(agg_hop2)))
        mu = torch.tanh(self.head_mu(hidden))
        std = torch.clamp(self.log_std, -3.5, -0.3).exp().expand_as(mu)
        return mu, std


class CTDEGraphCritic(nn.Module):
    """集中训练期（CTDE）置换不变图池化状态价值网络，推理期完全丢弃。"""

    def __init__(self, node_dim: int = 18, hidden_dim: int = 128):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(node_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())
        self.val = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, zone_obs: torch.Tensor) -> torch.Tensor:
        node_emb = self.enc(zone_obs)
        graph_pooled = torch.cat([node_emb.mean(dim=1), node_emb.max(dim=1).values], dim=-1)
        return self.val(graph_pooled)


@dataclass
class GNNMAPPOTrainConfig:
    """分布式拓扑感知 GNN-MAPPO（CTDE）训练超参数配置。"""

    n_updates: int = 60            # 在策略 PPO 迭代轮数
    episodes_per_update: int = 6   # 每轮采样完整运行天数
    ppo_epochs: int = 4            # 每轮批内 PPO 裁剪更新次数
    clip_eps: float = 0.15         # PPO 重要度采样裁剪阈值
    gamma: float = 0.96            # 折扣因子
    gae_lambda: float = 0.95       # GAE 广义优势估计衰减系数
    lr_actor: float = 1.5e-4       # 去中心化 GNN Actor 学习率
    lr_critic: float = 5e-4        # CTDE 图 Critic 学习率
    ent_coef: float = 0.002        # 策略熵探索系数
    reward_scale: float = 1e-3     # 奖励缩放系数
    bc_warm_steps: int = 220       # 因果信念热启动监督步数
    critic_warm_steps: int = 120   # CTDE Critic 预训练步数（保障首轮 GAE 准确）
    seed: int = 0
    use_cuda: bool = True
    show_progress: bool = True     # 是否实时打印训练进度条、预估剩余时间与 loss 变化


class DistributedGNNMAPPOAgent:
    """拓扑感知去中心化 GNN-MAPPO 滚动控制器（论文分布式扩展方法）。"""

    def __init__(self, node_dim: int, device: torch.device, name: str = "GNN-MAPPO"):
        self.node_dim = node_dim
        self.device = device
        self.name = name
        self.actor = GNNDecentralizedActor(node_dim=node_dim, act_dim=4).to(device)
        self.norm = RunningObsNormalizer(node_dim)
        self.train_history: List[Dict[str, float]] = []
        self.train_time_s: float = 0.0

    @torch.no_grad()
    def select_rl_action(
        self, _global_obs: np.ndarray, zone_obs: np.ndarray, env: AnnualCoupledZEAEnv
    ) -> np.ndarray:
        """去中心化确定性推理：仅消费各区局部观测与馈线邻接矩阵，支持任意 ZEA 数量。"""
        self.actor.eval()
        norm_zone_obs = self.norm.normalize(zone_obs)
        obs_t = torch.as_tensor(norm_zone_obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        adj_t = torch.as_tensor(env.zea_graph_adj, dtype=torch.float32, device=self.device)
        mu, _ = self.actor(obs_t, adj_t)
        return mu.squeeze(0).cpu().numpy()

    def save(self, checkpoint_path: str):
        """保存 GNN 策略权重、冻结节点观测标准化器与训练日志至 .pt 检查点。"""
        torch.save(
            {
                "node_dim": self.node_dim,
                "actor": self.actor.state_dict(),
                "norm": self.norm.state_dict(),
                "train_history": self.train_history,
                "train_time_s": self.train_time_s,
            },
            checkpoint_path,
        )

    @classmethod
    def load(
        cls, checkpoint_path: str, prefer_cuda: bool = True, name: str = "GNN-MAPPO"
    ) -> "DistributedGNNMAPPOAgent":
        """从 .pt 检查点恢复分布式 GNN-MAPPO 控制器。"""
        device = _select_compute_device(prefer_cuda)
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        agent = cls(ckpt["node_dim"], device, name=name)
        agent.actor.load_state_dict(ckpt["actor"])
        agent.norm.load_state_dict(ckpt["norm"])
        agent.train_history = ckpt.get("train_history", [])
        agent.train_time_s = float(ckpt.get("train_time_s", 0.0))
        return agent


def train_distributed_gnn_mappo(
    env: AnnualCoupledZEAEnv,
    train_days: Sequence[int],
    cfg: Optional[GNNMAPPOTrainConfig] = None,
    name: str = "GNN-MAPPO",
) -> DistributedGNNMAPPOAgent:
    """在 CTDE 框架下训练拓扑感知分布式 GNN-MAPPO 控制器。"""
    c = cfg or GNNMAPPOTrainConfig()
    start_time = time.perf_counter()
    torch.manual_seed(c.seed)
    np.random.seed(c.seed)
    rng = np.random.default_rng(c.seed)
    device = _select_compute_device(c.use_cuda)

    _, init_zone_obs = env.reset_day(int(train_days[0]), reset_health=True)
    node_dim = init_zone_obs.shape[1]
    agent = DistributedGNNMAPPOAgent(node_dim=node_dim, device=device, name=name)
    graph_critic = CTDEGraphCritic(node_dim=node_dim).to(device)
    adj_t = torch.as_tensor(env.zea_graph_adj, dtype=torch.float32, device=device)

    opt_actor = torch.optim.Adam(agent.actor.parameters(), lr=c.lr_actor)
    opt_critic = torch.optim.Adam(graph_critic.parameters(), lr=c.lr_critic)

    # 阶段 1：收集严格因果信念轨迹，用于同时预热 GNN Actor 与 CTDE Critic
    demo_zone_obs, demo_actions, demo_returns = [], [], []
    n_seed_days = min(36, len(train_days))
    for seed_day in rng.choice(train_days, size=n_seed_days, replace=False):
        init_soh = np.full(env.n_zones, float(rng.uniform(0.91, 0.985)))
        env.reset_annual(seed=int(rng.integers(0, 100000)), init_soh=init_soh)
        _, zone_obs = env.reset_day(int(seed_day), reset_health=False)
        ep_z, ep_a, ep_r = [], [], []
        done = False
        while not done:
            agent.norm.update(zone_obs)
            anchor_act = compute_causal_belief_anchor_action(env)
            ep_z.append(zone_obs.copy())
            ep_a.append(anchor_act.copy())
            _, zone_obs, reward, done, _ = env.step_rl_action(anchor_act)
            ep_r.append(reward * c.reward_scale)

        running_ret = 0.0
        discounted_rets = [0.0] * len(ep_r)
        for i in reversed(range(len(ep_r))):
            running_ret = ep_r[i] + c.gamma * running_ret
            discounted_rets[i] = running_ret
        demo_zone_obs.extend(ep_z)
        demo_actions.extend(ep_a)
        demo_returns.extend(discounted_rets)

    # 热启动样本收集后即冻结 agent.norm，避免 PPO 在策略更新期间观测分布漂移
    demo_z_arr = np.asarray(demo_zone_obs, dtype=np.float32)
    demo_z_norm = agent.norm.normalize(demo_z_arr.reshape(-1, node_dim)).reshape(-1, env.n_zones, node_dim)
    demo_a_arr = np.asarray(demo_actions, dtype=np.float32)
    demo_ret_arr = np.asarray(demo_returns, dtype=np.float32)

    for _ in range(c.bc_warm_steps):
        batch_idx = rng.integers(0, len(demo_z_norm), size=min(64, len(demo_z_norm)))
        bz = torch.as_tensor(demo_z_norm[batch_idx], device=device)
        ba = torch.as_tensor(demo_a_arr[batch_idx], device=device)
        mu, _ = agent.actor(bz, adj_t)
        loss_actor = F.mse_loss(mu, ba)
        opt_actor.zero_grad()
        loss_actor.backward()
        torch.nn.utils.clip_grad_norm_(agent.actor.parameters(), 2.0)
        opt_actor.step()

    # 预训练 CTDE 值函数网络，避免初期 GAE 优势估计噪声破坏热启动策略
    for _ in range(c.critic_warm_steps):
        batch_idx = rng.integers(0, len(demo_z_norm), size=min(64, len(demo_z_norm)))
        bz = torch.as_tensor(demo_z_norm[batch_idx], device=device)
        br = torch.as_tensor(demo_ret_arr[batch_idx], device=device)
        val_pred = graph_critic(bz).squeeze(-1)
        loss_val = F.mse_loss(val_pred, br)
        opt_critic.zero_grad()
        loss_val.backward()
        torch.nn.utils.clip_grad_norm_(graph_critic.parameters(), 2.0)
        opt_critic.step()

    # 阶段 2：在策略 CTDE-PPO 精细化训练（冻结标准化器 + 前半程衰减软锚定）
    pbar = TrainingProgressMonitor(f"{name} s{c.seed}", c.n_updates, enabled=c.show_progress)
    for update_idx in range(c.n_updates):
        traj_z, traj_a, traj_anchor, traj_logp, traj_r, traj_v, traj_done = [], [], [], [], [], [], []
        batch_ep_costs = []

        for ep_i in range(c.episodes_per_update):
            day_ep = int(train_days[int(rng.integers(0, len(train_days)))])
            init_soh = np.full(env.n_zones, float(rng.uniform(0.905, 0.985)))
            env.reset_annual(seed=c.seed * 10000 + update_idx * 10 + ep_i, init_soh=init_soh)
            _, zone_obs = env.reset_day(day_ep, reset_health=False)
            ep_cost = 0.0
            done = False
            while not done:
                norm_z = agent.norm.normalize(zone_obs)
                anchor_act = compute_causal_belief_anchor_action(env)
                obs_t = torch.as_tensor(norm_z, dtype=torch.float32, device=device).unsqueeze(0)
                with torch.no_grad():
                    mu, std = agent.actor(obs_t, adj_t)
                    dist = torch.distributions.Normal(mu, std)
                    act_t = torch.clamp(dist.sample(), -1.0, 1.0)
                    logp = dist.log_prob(act_t).sum(dim=(1, 2))
                    val = graph_critic(obs_t).squeeze(-1)
                act_np = act_t.squeeze(0).cpu().numpy()
                _, next_zone_obs, reward, done, info = env.step_rl_action(act_np)
                ep_cost += info["total_cost"]
                traj_z.append(norm_z)
                traj_a.append(act_np)
                traj_anchor.append(anchor_act)
                traj_logp.append(float(logp.item()))
                traj_r.append(reward * c.reward_scale)
                traj_v.append(float(val.item()))
                traj_done.append(float(done))
                zone_obs = next_zone_obs
            batch_ep_costs.append(ep_cost)

        # 计算 GAE 广义优势估计与目标回报
        n_steps = len(traj_r)
        advantages = np.zeros(n_steps, dtype=np.float32)
        returns = np.zeros(n_steps, dtype=np.float32)
        gae_acc = 0.0
        for i in reversed(range(n_steps)):
            next_val = 0.0 if traj_done[i] > 0.5 else (traj_v[i + 1] if i + 1 < n_steps else 0.0)
            td_delta = traj_r[i] + c.gamma * next_val - traj_v[i]
            gae_acc = td_delta + c.gamma * c.gae_lambda * (1.0 - traj_done[i]) * gae_acc
            advantages[i] = gae_acc
            returns[i] = gae_acc + traj_v[i]
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-6)

        tz = torch.as_tensor(np.asarray(traj_z), dtype=torch.float32, device=device)
        ta = torch.as_tensor(np.asarray(traj_a), dtype=torch.float32, device=device)
        t_anchor = torch.as_tensor(np.asarray(traj_anchor), dtype=torch.float32, device=device)
        t_old_logp = torch.as_tensor(np.asarray(traj_logp), dtype=torch.float32, device=device)
        t_adv = torch.as_tensor(advantages, dtype=torch.float32, device=device)
        t_ret = torch.as_tensor(returns, dtype=torch.float32, device=device)

        agent.actor.train()
        graph_critic.train()
        anchor_weight = 0.15 * max(0.0, 1.0 - update_idx / float(max(1, c.n_updates // 2)))
        upd_la_list: List[float] = []
        upd_lv_list: List[float] = []
        for _ in range(c.ppo_epochs):
            mu, std = agent.actor(tz, adj_t)
            dist = torch.distributions.Normal(mu, std)
            new_logp = dist.log_prob(ta).sum(dim=(1, 2))
            entropy = dist.entropy().mean()
            ratio = torch.exp(torch.clamp(new_logp - t_old_logp, -4.0, 4.0))
            surr_1 = ratio * t_adv
            surr_2 = torch.clamp(ratio, 1.0 - c.clip_eps, 1.0 + c.clip_eps) * t_adv
            loss_actor = -torch.minimum(surr_1, surr_2).mean() - c.ent_coef * entropy + anchor_weight * F.mse_loss(mu, t_anchor)

            opt_actor.zero_grad()
            loss_actor.backward()
            torch.nn.utils.clip_grad_norm_(agent.actor.parameters(), 1.0)
            opt_actor.step()

            val_pred = graph_critic(tz).squeeze(-1)
            loss_val = F.mse_loss(val_pred, t_ret)
            opt_critic.zero_grad()
            loss_val.backward()
            torch.nn.utils.clip_grad_norm_(graph_critic.parameters(), 2.0)
            opt_critic.step()
            upd_la_list.append(float(loss_actor.item()))
            upd_lv_list.append(float(loss_val.item()))

        mean_ep_cost = float(np.mean(batch_ep_costs))
        mean_la = float(np.mean(upd_la_list)) if upd_la_list else 0.0
        mean_lv = float(np.mean(upd_lv_list)) if upd_lv_list else 0.0
        pbar.update(update_idx + 1, {"cost": mean_ep_cost, "loss_pi": mean_la, "loss_v": mean_lv})
        if (update_idx + 1) % 5 == 0 or update_idx == 0:
            agent.train_history.append({
                "episode": (update_idx + 1) * c.episodes_per_update,
                "daily_cost": mean_ep_cost,
                "loss_actor": mean_la,
                "loss_value": mean_lv,
                "elapsed_s": float(time.perf_counter() - start_time),
            })

    pbar.close()
    agent.actor.eval()
    agent.train_time_s = time.perf_counter() - start_time
    return agent
