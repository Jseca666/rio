# time_sampler.py
"""
Time sampler for Solomon VRPTW instances (arc-level stochastic times).

This module implements the sample-generation schemes commonly used in the
Robust Data-Driven VRPTW / GRI literature, with the default being the "asymmetric
two-point" distribution with probabilities (0.75, 0.25) and per-arc volatility
lambda_a ~ Uniform[0.1, 0.5], i.e. sigma_a = lambda_a * mu_a, where mu_a is the
deterministic Euclidean travel time.

It produces per-arc samples for:
- depot -> customer (z0): shape (N, n)
- customer -> customer (z): shape (N, n, n)
- customer -> depot (z_back): shape (N, n)

No lateness propagation is done here; this module only "造时间数据".
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple, Literal, Optional, Dict
import numpy as np


# -----------------------------
# Data container
# -----------------------------

@dataclass
class TimeSamples:
    N: int
    z0: np.ndarray       # (N, n)      depot -> i
    z: np.ndarray        # (N, n, n)   i -> j
    z_back: np.ndarray   # (N, n)      i -> depot
    meta: Dict[str, object]


# -----------------------------
# Utilities
# -----------------------------

def _round_down_1_dec(x: np.ndarray) -> np.ndarray:
    return np.floor(x * 10.0) / 10.0


def _match_lognormal_params(mu: np.ndarray, sigma: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Given desired mean mu and std sigma (both > 0), return (mu_log, sigma_log) such that
    if X ~ LogNormal(mu_log, sigma_log^2), then E[X] = mu and Std[X] = sigma.
    """
    eps = 1e-12
    var = np.maximum(sigma, eps)**2
    mu = np.maximum(mu, eps)
    sigma2_log = np.log1p(var / (mu**2))  # ln(1 + (sigma/mu)^2)
    mu_log = np.log(mu) - 0.5 * sigma2_log
    sigma_log = np.sqrt(sigma2_log)
    return mu_log, sigma_log


def _sigma_from_lambda(mu: np.ndarray, lam_low: float, lam_high: float, rng: np.random.Generator) -> np.ndarray:
    lam = rng.uniform(lam_low, lam_high, size=mu.shape)
    return lam * mu


def _sample_two_point(mu, sigma, N, rng, p_low=0.75):
    low  = mu - sigma / np.sqrt(3.0)
    high = mu + np.sqrt(3.0) * sigma
    mask = rng.random((N,) + mu.shape) < p_low
    # 直接按掩码选择，避免布尔赋值的形状陷阱
    Z = np.where(mask, low[None, ...], high[None, ...])
    return Z



def _sample_uniform(mu: np.ndarray, sigma: np.ndarray, N: int, rng: np.random.Generator) -> np.ndarray:
    a = mu - np.sqrt(3.0) * sigma
    b = mu + np.sqrt(3.0) * sigma
    U = rng.random((N,) + mu.shape)
    return a[None, ...] + (b - a)[None, ...] * U


def _sample_triangular(mu: np.ndarray, sigma: np.ndarray, N: int, rng: np.random.Generator) -> np.ndarray:
    left  = mu - np.sqrt(6.0) * sigma
    right = mu + np.sqrt(6.0) * sigma
    mode  = mu
    # Inverse CDF sampling for triangular
    U = rng.random((N,) + mu.shape)
    c = (mode - left) / np.maximum(right - left, 1e-12)
    Z = np.empty((N,) + mu.shape, dtype=float)
    mask = (U < c)
    Z[mask]  = left[None, ...][mask]  + np.sqrt(U[mask] * (right[None, ...][mask] - left[None, ...][mask]) * (mode[None, ...][mask] - left[None, ...][mask]))
    Z[~mask] = right[None, ...][~mask] - np.sqrt((1.0 - U[~mask]) * (right[None, ...][~mask] - left[None, ...][~mask]) * (right[None, ...][~mask] - mode[None, ...][~mask]))
    return Z


def _sample_lognormal(mu: np.ndarray, sigma: np.ndarray, N: int, rng: np.random.Generator) -> np.ndarray:
    mu_log, sigma_log = _match_lognormal_params(mu, sigma)
    return rng.lognormal(mean=mu_log, sigma=sigma_log, size=(N,) + mu.shape)


def _ensure_diag_zero(Z: np.ndarray) -> None:
    # Z: (N, n, n)
    N, n, m = Z.shape
    if n != m:
        raise ValueError("Z must be of shape (N, n, n)")
    for w in range(N):
        np.fill_diagonal(Z[w], 0.0)


# -----------------------------
# Public API
# -----------------------------
def sample_for_instance(inst,
                        N: int,
                        dist: Literal["two_point", "uniform", "triangular", "lognormal"] = "two_point",
                        lam_arc: Tuple[float, float] = (0.1, 0.5),
                        lam_dep: Tuple[float, float] = (0.1, 0.5),
                        seed: int = 2025,
                        round_down: bool = False,
                        symmetrize: bool = False,
                        zero_mean: bool = False) -> TimeSamples:
    """
    基于 Solomon 的确定性均值，给每条弧生成 N 个随机行驶时间样本。

    参数
    ----
    inst : SolomonBase
        solomon_reader.load_solomon_base(...) 的返回，包含均值 μ：tt0/tt/tt_back。
    N : int
        每条弧生成多少个样本（场景数）。
    dist : {"two_point", "uniform", "triangular", "lognormal"}
        采样分布（论文默认常用 two_point）。
    lam_arc : (low, high)
        客户→客户弧的 λ 抽样范围；σ = λ * μ。
    lam_dep : (low, high)
        depot→客户 & 客户→depot 弧的 λ 抽样范围。
    seed : int
        随机种子（复现实验）。
    round_down : bool
        若为 True，样本时间向下取 1 位小数（与确定性基线一致）。
    symmetrize : bool
        若为 True，对每个场景把 i→j 与 j→i 对称化：0.5*(Z+Z^T)。
    zero_mean : bool
        若为 True，对每条弧跨场景去均值，得到“零均值残差”样本。

    返回
    ----
    TimeSamples
        包含 z0 (N,n), z (N,n,n), z_back (N,n) 以及 meta 信息。
    """
    rng = np.random.default_rng(seed)

    # 从实例中取出每条弧的“确定性均值 μ”
    n = inst.n_customers
    mu0 = np.asarray(inst.tt0, dtype=float)     # (n,)    depot -> i 的 μ
    mu  = np.asarray(inst.tt, dtype=float)      # (n,n)   i -> j 的 μ
    mub = np.asarray(inst.tt_back, dtype=float) # (n,)    i -> depot 的 μ

    # 为每条弧抽 λ，并计算 σ = λ * μ（与论文设定一致）
    sigma_arc  = _sigma_from_lambda(mu,  lam_arc[0],  lam_arc[1],  rng)  # (n,n)
    sigma_dep0 = _sigma_from_lambda(mu0, lam_dep[0],  lam_dep[1],  rng)  # (n,)
    sigma_depB = _sigma_from_lambda(mub, lam_dep[0],  lam_dep[1],  rng)  # (n,)

    # 根据 dist 按 (μ, σ) 生成样本。形状：
    # z  : (N, n, n)
    # z0 : (N, n)
    # zb : (N, n)
    if dist == "two_point":
        # 两点分布：low=μ-σ/√3 (p=0.75), high=μ+√3σ (p=0.25)
        z  = _sample_two_point(mu,  sigma_arc,  N, rng)
        z0 = _sample_two_point(mu0, sigma_dep0, N, rng)
        zb = _sample_two_point(mub, sigma_depB, N, rng)
    elif dist == "uniform":
        # 区间 [μ-√3σ, μ+√3σ]
        z  = _sample_uniform(mu,  sigma_arc,  N, rng)
        z0 = _sample_uniform(mu0, sigma_dep0, N, rng)
        zb = _sample_uniform(mub, sigma_depB, N, rng)
    elif dist == "triangular":
        # 端点 μ±√6σ，众数为 μ
        z  = _sample_triangular(mu,  sigma_arc,  N, rng)
        z0 = _sample_triangular(mu0, sigma_dep0, N, rng)
        zb = _sample_triangular(mub, sigma_depB, N, rng)
    elif dist == "lognormal":
        # 匹配给定 (均值, 方差) 的对数正态参数后采样
        z  = _sample_lognormal(mu,  sigma_arc,  N, rng)
        z0 = _sample_lognormal(mu0, sigma_dep0, N, rng)
        zb = _sample_lognormal(mub, sigma_depB, N, rng)
    else:
        raise ValueError(f"Unknown dist={dist!r}")

    # 可选：对称化 i->j（场景内）；注意对角线稍后会被设为 0
    if symmetrize:
        z = 0.5 * (z + np.transpose(z, (0, 2, 1)))

    # 把 i->i 的行驶时间置零（不允许自环）
    _ensure_diag_zero(z)

    # 可选：向下取 1 位小数（更贴近基线数值）
    if round_down:
        z  = _round_down_1_dec(z)
        z0 = _round_down_1_dec(z0)
        zb = _round_down_1_dec(zb)

    # 可选：跨场景去均值（对每条弧减掉样本均值）
    if zero_mean:
        z_mean  = z.mean(axis=0, keepdims=True)   # (1,n,n)
        z0_mean = z0.mean(axis=0, keepdims=True)  # (1,n)
        zb_mean = zb.mean(axis=0, keepdims=True)  # (1,n)
        z  = z  - z_mean
        z0 = z0 - z0_mean
        zb = zb - zb_mean

    # 返回值的小修正：z0 应该是 z0，而不是 z
    return TimeSamples(
        N=N,
        z0=z0,     # ← 修正：不要写成 z
        z=z,
        z_back=zb,
        meta=dict(
            dist=dist,
            lam_arc=lam_arc,
            lam_dep=lam_dep,
            seed=seed,
            round_down=round_down,
            symmetrize=symmetrize,
            zero_mean=zero_mean,
        )
    )

