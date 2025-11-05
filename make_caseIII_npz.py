# -*- coding: utf-8 -*-
"""
批量生成 Case III 样本（η>p, f(δ)>0, f'(δ+)<0）
输出：每个样本一个 .npz，键 x (np.float64)、meta (含 eta)
"""
import argparse, os, json
import numpy as np
from pathlib import Path

def f_alpha(x, eta, a):
    return np.maximum(0.0, x + a).mean() - eta * a

def make_one(N, p, eta, delta, A, pi_delta, m_pos, jitter_pos=0.1, rng=None):
    """
    N: 样本量；p: 非负占比；eta: 风险参数(=1-gamma)；delta/A: 负尾最小/最大幅度；
    pi_delta: 负尾在 y=delta 处的质量；m_pos: 正样本的均值（约）
    """
    rng = rng or np.random.default_rng()
    n_pos = int(round(p * N))
    n_neg = N - n_pos

    # --- 正部：均值 ~ m_pos，非负
    # 用对数正态/截断正态都行，这里用轻抖动的常数模型
    x_pos = np.full(n_pos, m_pos, dtype=np.float64)
    if jitter_pos > 0:
        x_pos *= rng.lognormal(mean=0.0, sigma=jitter_pos, size=n_pos)

    # --- 负尾：部分放在 y=delta，剩余均匀抽到 (delta, A]
    n_delta = int(round(pi_delta * N))
    n_delta = min(n_delta, n_neg - 1) if n_neg > 0 else 0  # 至少留 1 个 > delta
    y_delta = np.full(n_delta, delta, dtype=np.float64)
    y_rest = rng.uniform(low=delta*(1+1e-6), high=A, size=(n_neg - n_delta))
    x_neg = -np.concatenate([y_delta, y_rest]).astype(np.float64)

    x = np.concatenate([x_pos, x_neg])
    rng.shuffle(x)

    # --- 验证 Case III ---
    N = x.size
    p_hat = np.mean(x >= 0.0)
    y_all = -x[x < 0.0]
    if y_all.size == 0:
        return None, None
    delta_hat = float(np.min(y_all))
    # π_δ 只统计“恰等于 δ”的质量（容差）
    tol = 1e-12 * (1.0 + abs(delta_hat) + np.mean(np.abs(x)))
    pi_delta_hat = np.mean(np.abs(y_all - delta_hat) <= tol)

    # 条件：η>p；f(δ)>0；p+π_δ-η<0
    mu_plus = np.where(x >= 0.0, x, 0.0).sum() / N
    cond1 = (eta > p_hat)
    cond2 = (mu_plus + (p_hat - eta) * delta_hat > 0.0)
    cond3 = (p_hat + pi_delta_hat - eta < 0.0)

    if not (cond1 and cond2 and cond3):
        return None, None

    meta = {"eta": float(eta), "p": float(p_hat), "delta": delta_hat,
            "A": float(np.max(y_all)), "pi_delta": float(pi_delta_hat),
            "mu_plus": float(mu_plus)}
    return x.astype(np.float64), meta

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=r"D:\PycharmProjects\vrp-sri-repro\results\caseIII",type=str)
    ap.add_argument("--cases", type=int, default=50)
    ap.add_argument("--N", type=int, default=64)
    ap.add_argument("--eta", type=float, default=0.2)     # 设 η>p
    ap.add_argument("--p", type=float, default=0.15)      # 让 p < η
    ap.add_argument("--delta", type=float, default=2.0)
    ap.add_argument("--A", type=float, default=8.0)
    ap.add_argument("--pi_delta", type=float, default=0.03)  # 要 < η-p
    ap.add_argument("--m_pos", type=float, default=1.6)      # 要满足 μ+ > (η-p)·δ
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    kept = 0; trials = 0
    while kept < args.cases and trials < args.cases * 50:
        trials += 1
        x, meta = make_one(args.N, args.p, args.eta, args.delta, args.A,
                           args.pi_delta, args.m_pos, rng=rng)
        if x is None:
            continue
        fn = out / f"caseIII_N{args.N}_eta{args.eta}_p{args.p}_{kept:03d}.npz"
        np.savez_compressed(fn, x=x, meta=json.dumps(meta))
        kept += 1

    print(f"[OK] generated {kept} Case-III samples to {out}")

if __name__ == "__main__":
    main()
