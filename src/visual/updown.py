# sri_envelope_demo.py
# 可视化 SRI 风险函数 f(α) 与“直方图上下包络”HB-PLR 的根区间 [LB, UB]
# 依赖：numpy, matplotlib（不需 seaborn）

import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# =========================
# 数据：生成或读取
# =========================

def make_samples(n, dist, seed=0):
    rng = np.random.default_rng(seed)
    if dist == "mixture":
        # 70% 轻尾，30% 左重尾
        mix = rng.uniform(size=n) < 0.7
        x = np.empty(n)
        x[mix] = rng.normal(loc=0.6, scale=0.6, size=mix.sum())
        x[~mix] = rng.normal(loc=-1.0, scale=1.5, size=(~mix).sum())
        return x
    if dist == "normal":
        return rng.normal(0.0, 1.0, size=n)
    if dist == "studentT":
        return rng.standard_t(df=3, size=n) * 0.9
    if dist == "lognormal_shifted":
        y = rng.lognormal(mean=0.0, sigma=0.8, size=n)
        return y - 0.8
    if dist == "two_point":
        p = 0.25
        return np.where(rng.uniform(size=n) < p, -1.5, 0.7)
    if dist == "heavy_left":
        # 强负尾以便一定有有限根
        return np.where(rng.uniform(size=n) < 0.7, -1.5, 0.3)
    raise ValueError("unknown dist")

def load_csv_firstcol(path):
    arr = np.loadtxt(path, delimiter=",", dtype=float, ndmin=1)
    if arr.ndim == 1:
        return arr
    return arr[:,0]

def load_npy(path):
    return np.load(path)

# =========================
# f(α) 与工具函数
# =========================

def f_alpha_vec(x, eta, alphas):
    a = np.asarray(alphas)[:, None]
    return np.maximum(x[None, :] + a, 0.0).mean(axis=1) - eta * np.asarray(alphas)

def f_alpha(x, eta, a):
    return np.maximum(x + a, 0.0).mean() - eta * a

def true_root_bisection(x, eta, lo=0.0, hi=None, tol=1e-10, itmax=80):
    """仅用于可视化对照：单调二分求最小非负根（会多次评 f）。"""
    flo = f_alpha(x, eta, lo)
    if flo <= 0:
        return lo
    if hi is None:
        hi = 1.0
        fhi = f_alpha(x, eta, hi)
        k = 0
        while fhi > 0 and k < 60:
            hi *= 2.0
            fhi = f_alpha(x, eta, hi); k += 1
        if fhi > 0:  # 仍未穿零
            return np.inf
    fhi = f_alpha(x, eta, hi)
    if fhi > 0:
        return np.inf
    for _ in range(itmax):
        mid = 0.5*(lo+hi)
        fm = f_alpha(x, eta, mid)
        if fm <= 0:
            hi = mid
        else:
            lo = mid
        if hi - lo <= tol*(1 + abs(hi) + abs(lo)):
            break
    return hi

# =========================
# HB-PLR：两遍直方图上下包络
# =========================

def basic_stats(x):
    """返回 p, μ_+, 负尾 Y>0, δ, A, Nneg。注意 μ_+ 是 mean(max(x,0))（按 N 归一）。"""
    pos = x > 0
    p = pos.mean()
    mu_pos = np.maximum(x, 0.0).mean()
    Y = np.maximum(-x, 0.0)
    Ypos = Y[Y > 0]
    if Ypos.size == 0:
        delta, A = np.inf, -np.inf
    else:
        delta, A = float(Ypos.min()), float(Ypos.max())
    return p, mu_pos, Ypos, delta, A, Ypos.size

def build_hist_edges(delta, A, B):
    if not np.isfinite(delta) or not np.isfinite(A) or A <= delta:
        return np.array([0.0, 0.0])
    return np.linspace(delta, A, B + 1)

def counts_from_edges(Ypos, edges):
    # numpy.histogram 的最后一箱包含右端点
    counts, _ = np.histogram(Ypos, bins=edges)
    return counts.astype(float)

def make_envelopes(p, mu_pos, eta, counts, edges):
    """返回向量化 f_down, f_up 以及它们的精确根求解器。"""
    B = len(counts)
    l = edges[:-1]; r = edges[1:]
    n = counts
    def f_down_vec(alphas, N_total):
        a = np.asarray(alphas)[:, None]
        term = (np.maximum(a - r[None, :], 0.0) * n[None, :]).sum(axis=1) / N_total
        return mu_pos + (p - eta) * np.asarray(alphas) + term
    def f_up_vec(alphas, N_total):
        a = np.asarray(alphas)[:, None]
        term = (np.maximum(a - l[None, :], 0.0) * n[None, :]).sum(axis=1) / N_total
        return mu_pos + (p - eta) * np.asarray(alphas) + term

    def root_exact(kind, N_total):
        # 逐段扫描：斜率从 (p-eta) 起，每过一个断点跳增 n_j/N
        if B == 0 or n.sum() == 0:
            slope = (p - eta)
            if slope < 0 and mu_pos > 0:  # 退化为首段直线
                return mu_pos / (eta - p)
            return 0.0 if mu_pos <= 0 else np.inf

        if kind == "down":
            bp = r   # 断点在 r_j
            jumps = n / N_total
        elif kind == "up":
            bp = l   # 断点在 l_j
            jumps = n / N_total
        else:
            raise ValueError("kind must be 'down' or 'up'")

        slope = (p - eta)
        val = mu_pos      # a=0
        if val <= 0:
            return 0.0
        prev_a = 0.0
        for j in range(B):
            seg_right = bp[j]
            if slope < 0:
                a_cross = prev_a - val / slope
                if prev_a <= a_cross <= seg_right:
                    return float(a_cross)
            # 前进到断点
            val = val + slope * (seg_right - prev_a)
            prev_a = seg_right
            slope = slope + jumps[j]
        # 最后一段
        if slope < 0:
            a_cross = prev_a - val / slope
            return float(a_cross) if a_cross >= prev_a else np.inf
        return prev_a if val <= 0 else np.inf

    return f_down_vec, f_up_vec, root_exact

# =========================
# 画图
# =========================

def plot_all(x, eta, bins, local_bins, seed=0):
    N = x.size
    p, mu_pos, Ypos, delta, A, Nneg = basic_stats(x)
    edges = build_hist_edges(delta, A, bins)
    counts = counts_from_edges(Ypos, edges) if edges.size > 2 else np.array([], dtype=float)
    f_dn, f_up, root_env = make_envelopes(p, mu_pos, eta, counts, edges)
    alpha_down = root_env("down", N)
    alpha_up   = root_env("up", N)
    alpha_true = true_root_bisection(x, eta)

    # 可选：局部再分箱
    f_dn_ref = f_up_ref = None
    alpha_down_ref = alpha_up_ref = None
    if local_bins and np.isfinite(alpha_down) and np.isfinite(alpha_up) and alpha_up > alpha_down:
        sub_edges = np.linspace(alpha_down, alpha_up, local_bins + 1)
        edges_ref = np.sort(np.unique(np.concatenate([edges, sub_edges])))
        counts_ref, _ = np.histogram(Ypos, bins=edges_ref)
        f_dn_ref, f_up_ref, root_ref = make_envelopes(p, mu_pos, eta, counts_ref.astype(float), edges_ref)
        alpha_down_ref = root_ref("down", N)
        alpha_up_ref   = root_ref("up", N)

    # α 网格范围
    if np.isfinite(alpha_up):
        amax = max(1.1*alpha_up, 1.1*(A if np.isfinite(A) else 1.0))
    else:
        amax = max(1.0, 1.1*(A if np.isfinite(A) else 1.0))
    alphas = np.linspace(0.0, amax, 900)

    f_true = f_alpha_vec(x, eta, alphas)
    f_dn_v = f_dn(alphas, N)
    f_up_v = f_up(alphas, N)

    print("=== Setup ===")
    print(f"N={N}, eta={eta}, bins={bins}, local_bins={local_bins}")
    print(f"p={p:.6f}, mu_+={mu_pos:.6f}, Nneg={Nneg}, delta={delta}, A={A}")
    h_max = 0.0 if edges.size < 2 else float(np.max(np.diff(edges)))
    print(f"h_max={h_max:.6g}")
    print("\n=== Roots ===")
    print(f"LB (alpha_down) = {alpha_down}")
    print(f"True alpha*     = {alpha_true}")
    print(f"UB (alpha_up)   = {alpha_up}")
    if alpha_down_ref is not None:
        print(f"LB_refined      = {alpha_down_ref}")
    if alpha_up_ref is not None:
        print(f"UB_refined      = {alpha_up_ref}")
    if np.isfinite(alpha_down) and np.isfinite(alpha_up):
        print(f"Width = {alpha_up - alpha_down}")

    # 图 1：f 与包络
    plt.figure()
    plt.plot(alphas, f_true, label="f(α) true")
    plt.plot(alphas, f_dn_v, label="f_down(α) envelope")
    plt.plot(alphas, f_up_v, label="f_up(α) envelope")
    if np.isfinite(alpha_down): plt.axvline(alpha_down, linestyle="--", label="LB (α↓)")
    if np.isfinite(alpha_true): plt.axvline(alpha_true, linestyle=":",  label="true root α*")
    if np.isfinite(alpha_up):   plt.axvline(alpha_up,   linestyle="--", label="UB (α↑)")
    plt.title("SRI f(α) & Histogram Envelopes")
    plt.xlabel("α"); plt.ylabel("value"); plt.legend(); plt.grid(True)

    # 图 2：竖向间隙
    plt.figure()
    plt.plot(alphas, f_up_v - f_dn_v, label="f_up - f_down")
    plt.axhline(h_max, linestyle="--", label="h_max")
    plt.title("Envelope Vertical Gap")
    plt.xlabel("α"); plt.ylabel("gap"); plt.legend(); plt.grid(True)

    # 图 3：局部再分箱（可选）
    if f_dn_ref is not None and f_up_ref is not None:
        f_dn_ref_v = f_dn_ref(alphas, N)
        f_up_ref_v = f_up_ref(alphas, N)
        plt.figure()
        plt.plot(alphas, f_true, label="f(α) true")
        plt.plot(alphas, f_dn_v, label="coarse f_down")
        plt.plot(alphas, f_up_v, label="coarse f_up")
        plt.plot(alphas, f_dn_ref_v, linestyle="--", label="refined f_down")
        plt.plot(alphas, f_up_ref_v, linestyle="--", label="refined f_up")
        if np.isfinite(alpha_down_ref): plt.axvline(alpha_down_ref, linestyle="--", label="LB_refined")
        if np.isfinite(alpha_up_ref):   plt.axvline(alpha_up_ref,   linestyle="--", label="UB_refined")
        plt.title("Local Refinement inside [LB,UB]")
        plt.xlabel("α"); plt.ylabel("value"); plt.legend(); plt.grid(True)

    plt.show()

# =========================
# CLI
# =========================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eta", type=float,default=0.9,  help="η in (0,1)")
    ap.add_argument("--n", type=int, default=50, help="sample size when generating")
    ap.add_argument("--dist", type=str, default="mixture",
                    choices=["mixture","normal","studentT","lognormal_shifted","two_point","heavy_left"],
                    help="synthetic distribution")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--bins", type=int, default=50, help="histogram bins (negative tail)")
    ap.add_argument("--local-bins", type=int, default=0, help="optional refinement bins in [LB,UB]")
    ap.add_argument("--csv", type=str, help="path to CSV; first column used as x")
    ap.add_argument("--npy", type=str, help="path to .npy array of x")
    args = ap.parse_args()

    if args.csv:
        x = load_csv_firstcol(Path(args.csv))
    elif args.npy:
        x = load_npy(Path(args.npy))
    else:
        x = make_samples(args.n, args.dist, args.seed)

    plot_all(x, args.eta, args.bins, args.local_bins, seed=args.seed)

if __name__ == "__main__":
    main()
