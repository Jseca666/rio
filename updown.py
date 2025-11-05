# -*- coding: utf-8 -*-
"""
updown.py — SRI 可视化工具
- 画 f(α) 与 “直方图上下包络(HB-PLR)” 的根区间 [LB, UB]
- 支持：单样本（npz/npy/csv/随机）、从 hist_vs_bisect*.csv 自动挑失败样本批量绘图
依赖：numpy, matplotlib, pandas(可选)
"""

import argparse
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

try:
    import pandas as pd
except Exception:
    pd = None  # 没装也可以用单样本绘图

# =========================
# 基础：数据加载/生成
# =========================

def make_samples(n, dist, seed=0):
    rng = np.random.default_rng(seed)
    if dist == "mixture":
        # 轻混合：正部 lognormal，负尾均匀
        p = 0.3
        n_pos = int(round(p*n)); n_neg = n - n_pos
        x_pos = rng.lognormal(mean=0.2, sigma=0.4, size=n_pos)
        y_neg = rng.uniform(1.0, 5.0, size=n_neg)
        x_neg = -y_neg
        x = np.concatenate([x_pos, x_neg]); rng.shuffle(x)
        return x
    elif dist == "logn_left":
        p = 0.2
        n_pos = int(round(p*n)); n_neg = n - n_pos
        x_pos = rng.lognormal(mean=0.0, sigma=0.6, size=n_pos)
        y_neg = rng.lognormal(mean=1.0, sigma=0.5, size=n_neg) + 0.5
        return np.concatenate([x_pos, -y_neg])
    else:  # normal-ish
        x = rng.normal(loc=0.0, scale=1.0, size=n)
        # 推负尾远一点
        x -= np.quantile(x, 0.2)
        return x

def load_csv_firstcol(path: Path):
    vals = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line=line.strip()
            if not line: continue
            try:
                vals.append(float(line.split(",")[0]))
            except Exception:
                pass
    return np.asarray(vals, dtype=float)

def load_npy(path: Path):
    return np.asarray(np.load(path), dtype=float)

def load_npz_with_meta(path: Path):
    d = np.load(path, allow_pickle=True)
    x = np.asarray(d["x"], dtype=float)
    eta = None
    if "meta" in d:
        try:
            meta = json.loads(str(d["meta"].item()))
            if "eta" in meta: eta = float(meta["eta"])
        except Exception:
            pass
    return x, eta

# =========================
# 数学：f(α) 与直方图包络
# =========================

def f_alpha(x: np.ndarray, eta: float, a: float) -> float:
    """SRI 的 f(α) = E[(x+α)^+] - η α   （注意：这里参数就是 η）"""
    return float(np.maximum(0.0, x + a).mean() - eta * a)

def true_root_bisection(x, eta, lo=0.0, hi=None, tol=1e-10, itmax=80):
    """最小非负根（单调二分，演示用）"""
    flo = f_alpha(x, eta, lo)
    if flo <= 0: return lo
    if hi is None:
        hi = 1.0; fhi = f_alpha(x, eta, hi); k=0
        while fhi > 0 and k < 60:
            hi *= 2.0; fhi = f_alpha(x, eta, hi); k += 1
        if fhi > 0:
            return np.inf
    fhi = f_alpha(x, eta, hi)
    if fhi > 0: return np.inf
    for _ in range(itmax):
        mid = 0.5*(lo+hi)
        fm = f_alpha(x, eta, mid)
        if fm <= 0: hi = mid
        else:       lo = mid
        if hi - lo <= tol*(1 + abs(hi) + abs(lo)): break
    return hi

def build_hist_envelopes(x: np.ndarray, eta: float, B: int = 32, B_local: int = 0):
    """
    构造直方图下/上包络（HB-PLR）：
    - 负尾 y=-x_{x<0} 等宽分箱，记录每箱左/右界 l_j/r_j 与负样本计数 n_j
    - 下包络 f_down: 把箱内负样本“推到右界 r_j”
      上包络 f_up  : 把箱内负样本“推到左界 l_j”
    - 返回：可向量评估的 f_down_vec/f_up_vec、解析的根 alpha_down/alpha_up、以及 δ/A/μ+/p/h_max
    """
    N = x.size
    pos = x[x >= 0.0]
    mu_pos = float(pos.sum()) / N
    p = float(pos.size) / N

    y = -x[x < 0.0]
    if y.size == 0:
        # 无负尾：f(α)=μ+ + (p-η)α，首段闭式
        slope = (p - eta)
        alpha_down = alpha_up = (mu_pos / (eta - p)) if (slope < 0 and mu_pos > 0) else (0.0 if mu_pos <= 0 else np.inf)
        def f_dn_vec(a, N_total=N): return mu_pos + (p - eta)*np.asarray(a)
        def f_up_vec(a, N_total=N): return mu_pos + (p - eta)*np.asarray(a)
        return dict(
            f_down=f_dn_vec, f_up=f_up_vec,
            alpha_down=float(alpha_down), alpha_up=float(alpha_up),
            delta=np.inf, A=0.0, mu_pos=mu_pos, p=p, h_max=0.0
        )

    delta = float(np.min(y))
    A = float(np.max(y))

    # 直方图（等宽）
    if B == "auto" or (isinstance(B, str) and B.lower()=="auto"):
        B = int(max(8, min(128, np.ceil(np.sqrt(y.size)))))
    B = int(B)
    bins = np.linspace(delta, A, B+1)
    n, edges = np.histogram(y, bins=bins)  # n_j, len B; edges len B+1
    l = edges[:-1]; r = edges[1:]

    # 可选：局部再分箱（把根可能处的箱再细化）——演示里只做一次简单细化
    if int(B_local) > 0:
        # 在 [delta, delta + 0.2*(A-delta)] 再细分
        cut = delta + 0.2*(A - delta)
        mask = (l < cut)
        if mask.any():
            B2 = int(B_local)
            fine_edges = np.linspace(delta, cut, B2+1)
            # 重新统计细化区间
            y_fine = y[(y >= delta) & (y <= cut)]
            n2, e2 = np.histogram(y_fine, bins=fine_edges)
            l2, r2 = e2[:-1], e2[1:]
            # 拼接：细化区 + 原 coarse 的右半
            l = np.concatenate([l2, l[~mask]])
            r = np.concatenate([r2, r[~mask]])
            # 粗略映射计数：按比例缩放（可替换为分配算法，这里够用来画图）
            n = np.concatenate([n2, n[~mask]])

    # 向量版上下包络
    def f_down_vec(alphas, N_total=N):
        a = np.asarray(alphas)[:, None]
        term = (np.maximum(a - r[None, :], 0.0) * n[None, :]).sum(axis=1) / N_total
        return mu_pos + (p - eta) * np.asarray(alphas) + term

    def f_up_vec(alphas, N_total=N):
        a = np.asarray(alphas)[:, None]
        term = (np.maximum(a - l[None, :], 0.0) * n[None, :]).sum(axis=1) / N_total
        return mu_pos + (p - eta) * np.asarray(alphas) + term

    # 解析根（分段线性：逐断点扫描）
    def root_exact(kind, N_total=N):
        if B == 0 or n.sum() == 0:
            slope = (p - eta)
            if slope < 0 and mu_pos > 0: return mu_pos/(eta-p)
            return 0.0 if mu_pos <= 0 else np.inf

        if kind == "down":
            bp = r; jumps = n / N_total
        elif kind == "up":
            bp = l; jumps = n / N_total
        else:
            raise ValueError("kind must be 'down' or 'up'")

        slope = (p - eta)
        val = mu_pos   # f(0)
        if val <= 0: return 0.0
        prev_a = 0.0

        # 按断点从小到大扫描
        order = np.argsort(bp)
        for j in order:
            a = float(bp[j])
            # 先走到 a： f += slope * (a - prev_a)
            val += slope * (a - prev_a)
            # 在断点处，斜率跳增
            slope += float(jumps[j])
            prev_a = a
            if val <= 0:
                # 落在上一段 [prev_prev, a] 内，用线性内插
                # 但这里 val 已经过了跳变点，回退一步到跳变前的值
                val_before = val - slope*(0.0)  # 无需回退，下面直接用上一段斜率
                # 上一段斜率 = slope - jumps[j]
                s_prev = slope - float(jumps[j])
                # 上一段末值（就在 a 处左极限）：
                f_left = val - float(jumps[j]) * 0.0
                # 线性根： f_left + s_prev*(α - a) = 0
                return a - f_left / max(s_prev, 1e-18)

        # 若最终仍 >0：向右延拓（右侧线性段）
        if slope > 0:
            return prev_a - val / slope  # 右侧线性根
        else:
            return np.inf

    alpha_down = float(root_exact("down"))
    alpha_up   = float(root_exact("up"))

    # 竖向间隙的粗略最大值（仅用于可视化）
    grid = np.linspace(0.0, max(A, 1.0) * 1.5, 400)
    h_max = float(np.max(f_up_vec(grid) - f_down_vec(grid)))

    return dict(
        f_down=f_down_vec, f_up=f_up_vec,
        alpha_down=alpha_down, alpha_up=alpha_up,
        delta=delta, A=A, mu_pos=mu_pos, p=p, h_max=h_max
    )

# =========================
# 从结果表挑失败样本
# =========================

def pick_failed_from_csv(csv_path: Path, topk=6, base_dir: Path | None = None):
    if pd is None:
        raise RuntimeError("需要 pandas：pip install pandas")
    df = pd.read_csv(csv_path)
    base = base_dir or csv_path.parent
    mask = (~df["ub_finite"].astype(bool)) | df["fail_tags"].fillna("").str.contains(
        "UB_INF_RIGHT|NOT_COVERED|PLAT_UNCERTAIN", regex=True
    )
    cand = df[mask].copy()
    score = (
        cand["fail_tags"].fillna("").str.contains("UB_INF_RIGHT").astype(int) * 3
        + cand["fail_tags"].fillna("").str.contains("NOT_COVERED").astype(int) * 2
        + cand["gap_rel"].fillna(0.0)
    )
    cand = cand.assign(_score=score).sort_values("_score", ascending=False).head(topk)
    out = []
    for _, r in cand.iterrows():
        npz_path = base / str(r["file"])
        out.append((npz_path, r.get("fail_tags","")))
    return out

# =========================
# 绘图
# =========================

def plot_all(x: np.ndarray, eta: float, B: int = 64, B_local: int = 0, seed: int = 0):
    x = np.asarray(x, dtype=float)
    # 统计负尾
    neg = -x[x < 0.0]
    delta = float(np.min(neg)) if neg.size else np.inf
    A = float(np.max(neg)) if neg.size else 0.0

    # 真根（演示用二分）
    alpha_true = true_root_bisection(x, eta, lo=0.0, hi=None, tol=1e-10)

    # 包络
    env = build_hist_envelopes(x, eta, B=B, B_local=B_local)
    f_dn, f_up = env["f_down"], env["f_up"]
    alpha_down, alpha_up = env["alpha_down"], env["alpha_up"]
    h_max = env["h_max"]

    # α 轴范围
    a_max = max(
        1.2 * (alpha_true if np.isfinite(alpha_true) else 0.0),
        1.2 * (alpha_up if np.isfinite(alpha_up) else 0.0),
        1.2 * (A if np.isfinite(A) else 0.0),
        6.0
    )
    alphas = np.linspace(0.0, a_max, 600)
    f_true = np.array([f_alpha(x, eta, a) for a in alphas])
    f_dn_v = f_dn(alphas, x.size)
    f_up_v = f_up(alphas, x.size)

    # 图 1：f 与包络
    plt.figure()
    plt.plot(alphas, f_true, label="f(α) true")
    plt.plot(alphas, f_dn_v, label="f_down(α) envelope")
    plt.plot(alphas, f_up_v, label="f_up(α) envelope")
    if np.isfinite(alpha_down): plt.axvline(alpha_down, linestyle="--", label="LB (α↓)")
    if np.isfinite(alpha_true): plt.axvline(alpha_true, linestyle=":",  label="true root α*")
    if np.isfinite(alpha_up):   plt.axvline(alpha_up,   linestyle="--", label="UB (α↑)")
    # δ/A 辅助线
    if np.isfinite(delta): plt.axvline(delta, color="gray", linestyle="--", alpha=0.5, label="δ")
    if np.isfinite(A):     plt.axvline(A,     color="gray", linestyle="-.", alpha=0.5, label="A")
    plt.title(f"SRI f(α) & Envelopes  (η={eta:.3f})")
    plt.xlabel("α"); plt.ylabel("value"); plt.legend(); plt.grid(True)

    # 图 2：竖向间隙
    plt.figure()
    plt.plot(alphas, f_up_v - f_dn_v, label="f_up - f_down")
    plt.axhline(h_max, linestyle="--", label="h_max")
    plt.title("Envelope Vertical Gap")
    plt.xlabel("α"); plt.ylabel("gap"); plt.legend(); plt.grid(True)

    # 图 3：x 分布（直方图）
    plt.figure()
    plt.hist(x, bins=40, alpha=0.7, edgecolor="none")
    plt.axvline(0.0, color="k", linewidth=1)
    plt.title("x histogram")
    plt.xlabel("x"); plt.ylabel("count"); plt.grid(True, axis="y", alpha=0.3)

    # 终端打印关键数
    mu = float(np.mean(x)); gamma = 1.0 - eta
    print(f"[stats] N={x.size}, mu={mu:.4f}, p={np.mean(x>=0):.3f}, mu+={np.where(x>=0,x,0).sum()/x.size:.4f}")
    print(f"[tail ] delta={delta:.4f}, A={A:.4f}, f(A)={mu + gamma*A:.6f}")
    print(f"[roots] LB={alpha_down:.6f}, α*={alpha_true:.6f}, UB={alpha_up:.6f} (η={eta})")

# =========================
# CLI
# =========================

def main():
    ap = argparse.ArgumentParser()
    # 失败样本批量绘图
    ap.add_argument("--fail-csv", type=str, help="hist_vs_bisect*.csv；自动挑失败样本绘图")
    ap.add_argument("--topk", type=int, default=6, help="最多绘制多少条失败样本")
    ap.add_argument("--base-dir", type=str, default="", help="CSV里 file 列的根目录（默认=CSV所在目录）")
    ap.add_argument("--save-dir", type=str, default="", help="若提供则保存 PNG 到此目录（不弹窗）")

    # 单样本绘图
    ap.add_argument("--npz", type=str, help="一个 .npz（含 x，可选 meta.eta）")
    ap.add_argument("--npy", type=str, help="一个 .npy（一维 x）")
    ap.add_argument("--csv", type=str, help="一个 .csv（第一列为 x）")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--dist", type=str, default="mixture",
                    choices=["mixture","logn_left","normal"])
    ap.add_argument("--eta", type=float, default=0.2)
    ap.add_argument("--eta-from-meta", action="store_true", help="npz.meta.eta 若存在则优先用")
    ap.add_argument("--bins", type=str, default="64", help="直方图箱数：'auto' 或整数")
    ap.add_argument("--local-bins", type=int, default=0, help="局部再分箱（0 关闭；建议 32/64）")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    # 批量：从失败 CSV 自动绘图
    if args.fail_csv:
        if pd is None:
            raise SystemExit("需要 pandas：pip install pandas")
        csv_path = Path(args.fail_csv)
        pairs = pick_failed_from_csv(csv_path, topk=args.topk,
                                     base_dir=(Path(args.base_dir) if args.base_dir else None))
        if not pairs:
            raise SystemExit("CSV 中没有失败样本（检查 ub_finite/fail_tags）。")
        save_dir = Path(args.save_dir) if args.save_dir else None
        for npz_path, tags in pairs:
            x, eta_in = load_npz_with_meta(npz_path)
            eta_plot = (eta_in if (args.eta_from_meta and eta_in is not None) else args.eta)
            print(f"[plot] {npz_path.name} | tags={tags} | eta={eta_plot}")
            plt.close("all")
            B = (args.bins if args.bins != "auto" else "auto")
            B = (B if isinstance(B, str) else int(B))
            plot_all(x, eta_plot, B, args.local_bins, seed=args.seed)
            if save_dir:
                save_dir.mkdir(parents=True, exist_ok=True)
                for i, name in enumerate(["env","gap","hist"], 1):
                    try:
                        plt.figure(i); plt.savefig(save_dir / f"{npz_path.stem}_{name}.png",
                                                   dpi=140, bbox_inches="tight")
                    except Exception:
                        pass
                plt.close("all")
        return

    # 单样本路径
    if args.npz:
        x, eta_in = load_npz_with_meta(Path(args.npz))
        eta_used = (eta_in if (args.eta_from_meta and eta_in is not None) else args.eta)
        B = (args.bins if args.bins != "auto" else "auto")
        B = (B if isinstance(B, str) else int(B))
        plot_all(x, eta_used, B, args.local_bins, seed=args.seed)
        import matplotlib.pyplot as plt
        plt.show()
        return

    if args.npy:
        x = load_npy(Path(args.npy))
    elif args.csv:
        x = load_csv_firstcol(Path(args.csv))
    else:
        x = make_samples(args.n, args.dist, args.seed)

    B = (args.bins if args.bins != "auto" else "auto")
    B = (B if isinstance(B, str) else int(B))
    plot_all(x, args.eta, B, args.local_bins, seed=args.seed)
    import matplotlib.pyplot as plt
    plt.show()

if __name__ == "__main__":
    main()
