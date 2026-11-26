"""实验编排：单次运行、老化/电价敏感性、多种子对照。

这里只做“跑环境、收账本”的编排，不在实验层重写物理或策略。
"""

import time
from dataclasses import replace

import numpy as np

from .env import OBS_DIM, V2GEnv
from .policy import CEMPolicy, RuleBasedPolicy
from .soh import (
    PinnSohObserver,
    SohObserver,
    SohObserverParams,
    load_soh_sessions,
)
from .train import train_cem


def run_episode(env: V2GEnv, policy, reset: bool = True) -> None:
    """跑完一天；环境和策略都由调用方提供。"""
    obs = env.reset(seed=env.seed) if reset else env._observation()
    done = False
    while not done:
        obs, _, done, _ = env.step(policy.act(obs))


def run_multiday(policy_factory, days: int = 30, seed: int = 0,
                 n_ev: int = 20, health_envelope: bool = True,
                 aging_price: str = "binned", public: bool = False,
                 soh_observer=None, day_profiles=None):
    """跨日运行：每天重开车队行程，但保留上一日的 SOH 与累计损伤。

    ``policy_factory(env, day)`` 每天返回一个策略；同一个 SAC agent 可以
    在工厂外复用。返回 ``(rows, env)``。
    """
    env = V2GEnv(
        seed=seed, n_ev=n_ev, health_envelope=health_envelope,
        aging_price=aging_price, public=public, soh_observer=soh_observer,
    )
    soh = None
    damage = None
    rows = []
    for day in range(days):
        if day_profiles is not None:
            env.day = day_profiles[day % len(day_profiles)]
            env._grid_interval_cache = {}
        env.reset(seed=seed + day, soh=soh, damage_pct=damage)
        policy = policy_factory(env, day)
        done = False
        obs = env._observation()
        while not done:
            obs, _, done, _ = env.step(policy.act(obs))
        states = env.states
        soh = [s.h for s in states]
        damage = [s.damage_pct for s in states]
        rows.append({
            "day": day,
            "reward": round(env.ledger["reward"], 6),
            "energy_cost": round(env.ledger["energy_cost"], 6),
            "aging_cost": round(env.ledger["aging_cost"], 6),
            "reserve_revenue": round(env.ledger["reserve_revenue"], 6),
            "shortfall_kwh": round(env.ledger["shortfall_kwh"], 6),
            "mean_soh": round(float(np.mean(soh)), 8),
            "min_soh": round(float(np.min(soh)), 8),
        })
    return rows, env


def cvar(values, alpha: float = 0.1) -> float:
    """收益（或奖励）下尾 CVaR；alpha=0.1 表示最差 10% 的均值。"""
    x = np.sort(np.asarray(values, dtype=float))
    k = max(1, int(np.ceil(alpha * len(x))))
    return float(x[:k].mean())


def summary_row(env: V2GEnv, policy_name: str, seed: int, n_ev: int,
             v_loss_mult: float, price_mult: float,
             train_s: float, runtime_s: float,
             soh_bias: float = 0.0, soh_noise: float = 0.0) -> dict:
    final_soh = [state.h for state in env.states]
    max_voltage_violation = max(
        max(0.0, env.grid.v_min - h["v_min"], h["v_max"] - env.grid.v_max)
        for h in env.history
    )
    return {
        "policy": policy_name,
        "seed": seed,
        "n_ev": n_ev,
        "v_loss_mult": v_loss_mult,
        "price_mult": price_mult,
        "soh_bias": soh_bias,
        "soh_noise": soh_noise,
        "health_envelope": env.health_envelope,
        "aging_price": env.aging_price,
        "steps": len(env.history),
        "train_s": round(train_s, 3),
        "runtime_s": round(runtime_s, 3),
        "reward": round(env.ledger["reward"], 6),
        "energy_cost": round(env.ledger["energy_cost"], 6),
        "aging_cost": round(env.ledger["aging_cost"], 6),
        "reserve_revenue": round(env.ledger["reserve_revenue"], 6),
        "shortfall_kwh": round(env.ledger["shortfall_kwh"], 6),
        "violation_penalty": round(env.ledger["violation_penalty"], 6),
        "final_mean_soh": round(sum(final_soh) / len(final_soh), 8),
        "max_voltage_violation": round(max_voltage_violation, 8),
    }


def run_rule_case(seed: int = 0, n_ev: int = 20,
                  v_loss_mult: float = 1.0, price_mult: float = 1.0,
                  soh_bias: float = 0.0, soh_noise: float = 0.0,
                  health_envelope: bool = True,
                  aging_price: str = "binned") -> dict:
    """规则策略单次运行，可缩放老化/电价，可注入 SOH 观测误差。"""
    observer = SohObserver(SohObserverParams(bias=soh_bias, noise_std=soh_noise))
    env = V2GEnv(seed=seed, n_ev=n_ev, soh_observer=observer,
                 health_envelope=health_envelope, aging_price=aging_price)
    if v_loss_mult != 1.0:
        env.aging = replace(
            env.aging,
            v_loss_yuan_per_pct=env.aging.v_loss_yuan_per_pct * v_loss_mult,
        )
    if price_mult != 1.0:
        env.day.price_buy = env.day.price_buy * price_mult
        env.day.price_sell = env.day.price_sell * price_mult

    policy = RuleBasedPolicy()
    t0 = time.perf_counter()
    run_episode(env, policy)
    runtime_s = time.perf_counter() - t0
    return summary_row(env, policy.name, seed, n_ev, v_loss_mult, price_mult,
                    0.0, runtime_s, soh_bias=soh_bias, soh_noise=soh_noise)


def run_mpc_case(seed: int = 0, n_ev: int = 20,
                 health_envelope: bool = True,
                 aging_price: str = "binned") -> dict:
    """滚动时域 MPC 基线；模型只用观测与公开日曲线。"""
    from .mpc import MPCPolicy

    env = V2GEnv(
        seed=seed, n_ev=n_ev,
        health_envelope=health_envelope, aging_price=aging_price,
    )
    policy = MPCPolicy(env.day)
    t0 = time.perf_counter()
    run_episode(env, policy)
    runtime_s = time.perf_counter() - t0
    return summary_row(env, policy.name, seed, n_ev, 1.0, 1.0, 0.0, runtime_s)


def run_sac_case(seed: int = 0, n_ev: int = 20, episodes: int = 60,
                 risk_weight: float = 0.0, aging_budget: float = None,
                 health_envelope: bool = True,
                 aging_price: str = "binned",
                 fixed_alpha: float = 0.1, lr: float = 1e-4,
                 verbose: bool = False):
    """训练 SAC 后用全新环境贪心评估；返回 ``(env, summary, agent)``。"""
    from .sac import SACPolicy, train_sac

    train_env = V2GEnv(
        seed=seed, n_ev=n_ev,
        health_envelope=health_envelope, aging_price=aging_price,
    )
    t0 = time.perf_counter()
    agent, history = train_sac(
        train_env, episodes=episodes, seed=seed,
        risk_weight=risk_weight, aging_budget=aging_budget,
        fixed_alpha=fixed_alpha, lr=lr, verbose=verbose,
    )
    train_s = time.perf_counter() - t0

    env = V2GEnv(
        seed=seed, n_ev=n_ev,
        health_envelope=health_envelope, aging_price=aging_price,
    )
    policy = SACPolicy(agent)
    t0 = time.perf_counter()
    run_episode(env, policy)
    runtime_s = time.perf_counter() - t0
    row = summary_row(env, policy.name, seed, n_ev, 1.0, 1.0, train_s, runtime_s)
    row["episodes"] = episodes
    row["risk_weight"] = risk_weight
    row["aging_budget"] = aging_budget
    row["lam"] = round(agent.lam, 6)
    row["train_reward_last"] = round(history[-1]["reward"], 6)
    return env, row, agent


def run_pinn_case(seed: int = 0, n_ev: int = 20, observer=None,
                  sessions=None) -> dict:
    """会话级 SOH 观测器（默认 PINN）接入闭环；同时报告估计误差。"""
    if sessions is None:
        sessions = load_soh_sessions()
    observer = observer or PinnSohObserver()
    env = V2GEnv(
        seed=seed,
        n_ev=n_ev,
        soh_observer=observer,
        soh_sessions=sessions,
    )
    policy = RuleBasedPolicy()
    t0 = time.perf_counter()
    run_episode(env, policy)
    runtime_s = time.perf_counter() - t0

    name = "rule_pinn" if isinstance(observer, PinnSohObserver) else "rule_truth"
    row = summary_row(env, name, seed, n_ev, 1.0, 1.0, 0.0, runtime_s)
    init_err = [
        abs(est - true)
        for est, true in zip(env.soh_init_est, env.soh_init_true)
    ]
    final_err = [
        abs(est - state.h) for est, state in zip(env.h_est, env.states)
    ]
    row["soh_init_mae"] = round(float(sum(init_err) / len(init_err)), 6)
    row["soh_init_max"] = round(float(max(init_err)), 6)
    row["soh_final_mae"] = round(float(sum(final_err) / len(final_err)), 6)
    row["soh_final_max"] = round(float(max(final_err)), 6)
    return env, row


def run_cem_case(seed: int = 0, n_ev: int = 20,
                 generations: int = 2, population: int = 4) -> dict:
    """CEM 训练一次，再用全新环境评估；训练和评估分开计时。"""
    train_env = V2GEnv(seed=seed, n_ev=n_ev)
    policy = CEMPolicy(obs_dim=OBS_DIM, seed=seed)
    t0 = time.perf_counter()
    train_cem(
        policy,
        train_env,
        seed=seed,
        generations=generations,
        population=population,
    )
    train_s = time.perf_counter() - t0

    env = V2GEnv(seed=seed, n_ev=n_ev)
    t0 = time.perf_counter()
    run_episode(env, policy)
    runtime_s = time.perf_counter() - t0
    return summary_row(env, policy.name, seed, n_ev, 1.0, 1.0, train_s, runtime_s)


def sweep_sensitivity(seed: int = 0, n_ev: int = 20,
                      v_loss_mults=(0.5, 1.0, 2.0),
                      price_mults=(0.8, 1.0, 1.2)):
    """老化价格倍数 × 电价倍数。"""
    rows = []
    for v_mult in v_loss_mults:
        for p_mult in price_mults:
            rows.append(run_rule_case(seed=seed, n_ev=n_ev,
                                      v_loss_mult=v_mult, price_mult=p_mult))
    return rows


def sweep_seeds(seeds=(0, 1, 2, 3, 4), n_ev: int = 20,
                cem_generations: int = 2, cem_population: int = 4):
    """多种子规则/CEM 对照。"""
    rows = []
    for seed in seeds:
        rows.append(run_rule_case(seed=seed, n_ev=n_ev))
        rows.append(run_cem_case(seed=seed, n_ev=n_ev,
                                 generations=cem_generations,
                                 population=cem_population))
    return rows


def sweep_soh_error(seed: int = 0, n_ev: int = 20,
                    bias_values=(-0.02, -0.01, 0.0, 0.01, 0.02)):
    """SOH 观测偏差扫描；噪声保持 0，先看系统误差。"""
    return [
        run_rule_case(seed=seed, n_ev=n_ev, soh_bias=bias)
        for bias in bias_values
    ]
