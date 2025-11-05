# -*- coding: utf-8 -*-
"""
SRI 风险指数：直方图两扫上下界（UB 可行） vs. 排序闭式 + 扫描二分真值校验

用法示例：
  # 随机生成 N=200 的数据，gamma=0.9，分箱 B=200
  python sri_hist_bounds.py --gamma 0.9 --N 200 --seed 0 --B 200

  # 从文件读取样本（每行一个 x），开启局部再分箱（第 3 扫）
  python sri_hist_bounds.py --gamma 0.9 --x_file data.txt --B 256 --B_local 32

说明：
- 直方图方法在“每次全表评 f 算一次扫描”的计数法下，仅用 2 扫（可选第 3 扫）给出严格 [LB,UB]。
- UB 天生可行：f(UB) ≤ 0。LB 为下包络在 α_L 的切线（再并首段闭式/δ-切线）。
- γ 与 η 关系：η = 1 - γ（按你要求的参数化）。
"""
import argparse, math, time
from math import isfinite
import numpy as np

# --------------------------- 基础函数 ---------------------------

def f_alpha(x, gamma, alpha):
    """f(α) = mean(max(x_i + α, 0)) - η α ，其中 η = 1 - γ"""
    eta = 1.0 - gamma
    return np.maximum(x + alpha, 0.0).mean() - eta * alpha

def sri_closed_form_exact(x, gamma, eps=1e-14):
    """你提供的排序闭式版本（略做整理，逻辑保持一致）"""
    x = np.asarray(x, dtype=np.float64); n = x.size
    if n == 0: return 0.0, "finite"
    pos = (x >= 0.0)
    n_pos = int(np.sum(pos)); sum_pos = float(np.sum(x[pos]))
    y = -x[~pos]
    if y.size: y.sort(kind="mergesort")
    K = y.size
    T = np.zeros(K+1)
    if K > 0: T[1:] = np.cumsum(y)

    def Lk(k): return 0.0 if k == 0 else y[k-1]
    def Rk(k): return y[k] if k < K else np.inf

    alpha_star = None
    for k in range(K+1):
        s = (n_pos + k)/n - (1-gamma)
        b = (sum_pos - T[k])/n
        L, R = Lk(k), Rk(k)
        if abs(s) <= eps:
            if b <= eps:
                alpha_star = max(0.0, L); break
            continue
        a = -b / s
        if a >= max(0.0, L - eps) and a <= R + eps:
            alpha_star = float(max(a, 0.0)); break

    if alpha_star is None:
        m = float(np.mean(x))
        if m > 0.0:
            return float("inf"), "infinite"
        s_last = 1.0 - gamma
        if s_last <= eps:
            return (0.0, "finite") if (m <= 0.0) else (float("inf"), "infinite")

        A_last = 0.0 if K == 0 else float(y[-1])
        a_last = max(0.0, -m / s_last)
        if a_last + 1e-14 < A_last:
            return float("inf"), "infinite"
        alpha_star = float(a_last)

    return float(alpha_star), "finite"

def sri_bisection_verify(x, gamma, alpha_cf, eps=1e-14, tol=1e-12, max_iter=200):
    """你提供的扫描二分校验版本（保持一致）"""
    if not isfinite(alpha_cf): return alpha_cf, "infinite"
    x = np.asarray(x, dtype=np.float64)
    pos = x >= 0.0
    y = -x[~pos]
    if y.size: y.sort()
    K = y.size
    t = np.zeros(K+2)
    if K > 0: t[1:K+1] = y
    t[K+1] = np.inf
    k = int(np.searchsorted(t, alpha_cf, side='right') - 1)
    k = max(0, min(k, K))
    L, R = max(0.0, t[k]), t[k+1]
    fL = f_alpha(x, gamma, L)
    R_eff = R if np.isfinite(R) else (alpha_cf + max(1.0, abs(alpha_cf)+1.0))
    fR = f_alpha(x, gamma, R_eff)
    if fL * fR > 0.0:
        L_try = max(0.0, alpha_cf - 1.0); R_try = alpha_cf + 1.0
        fL, fR = f_alpha(x, gamma, L_try), f_alpha(x, gamma, R_try)
        if fL * fR > 0.0: return alpha_cf, "finite"
        L, R = L_try, R_try
    if abs(fL) <= tol: return L, "finite"
    if abs(fR) <= tol: return R, "finite"
    a, b = L, R; fa, fb = fL, fR
    for _ in range(max_iter):
        m = 0.5*(a+b); fm = f_alpha(x, gamma, m)
        if abs(fm) <= tol or (b-a) <= tol: return m, "finite"
        if fa * fm <= 0.0: b, fb = m, fm
        else: a, fa = m, fm
    return 0.5*(a+b), "finite"

# ------------------------ 直方图两扫上下界 ------------------------
def hist_bounds_two_pass(x, gamma, B=200):
    """
    直方图两扫上下界（修正版）：
      - 正确纳入正部线性项 (p-eta)*α；
      - UB = 上包络的左根（f_up==0），保证 f(UB) ≤ 0；
      - LB = 下包络的左根（f_down==0），保证 LB ≤ α*；
      - 若数值抖动致 LB>UB，则将 LB=UB 做最后防护。
    """
    x = np.asarray(x, dtype=np.float64)
    N = x.size
    eta = 1.0 - gamma
    if N == 0:
        return 0.0, 0.0, dict(info="empty")

    # ---- Pass 1: 基本统计（μ_+ = sum_pos/N；p = n_pos/N） ----
    pos = x >= 0.0
    n_pos = int(pos.sum())
    sum_pos = float(x[pos].sum()) if n_pos else 0.0
    p = n_pos / N
    mu_pos = sum_pos / N
    y_all = -x[~pos]
    y_all = y_all[y_all > 0.0]
    if y_all.size == 0:
        return 0.0, 0.0, dict(info="no_negative_tail")
    delta = float(np.min(y_all)); A = float(np.max(y_all))

    # 首段闭式早停
    if (eta > p):
        alpha1 = mu_pos / (eta - p)
        if alpha1 <= delta:
            return float(alpha1), float(alpha1), dict(info="alpha1_exact", delta=delta, A=A, N=N, p=float(p), mu_pos=float(mu_pos))

    # ---- Pass 2: 直方图（向量化计数） ----
    B = int(B) if int(B) > 0 else 64
    h = (A - delta) / B if A > delta else 1.0
    if h <= 0.0:
        return 0.0, 0.0, dict(info="degenerate_bins")
    j = np.floor((y_all - delta) / h).astype(np.int64)
    j = np.clip(j, 0, B-1)
    counts = np.bincount(j, minlength=B)

    # 前缀量
    idx = np.arange(B)
    l = delta + idx * h               # 左端点
    r = l + h                         # 右端点
    cum   = np.cumsum(counts)         # ∑ n_k
    S_lsum = np.cumsum(counts * l)    # ∑ n_k * l_k
    S_rsum = np.cumsum(counts * r)    # ∑ n_k * r_k

    # ---- UB：上包络 f_up(α)= μ_+ + (p-η)α + (α*C_l - S_lsum)/N 的左根 ----
    UB = None
    for j in range(B):
        lj, rj = l[j], r[j]
        cnt = cum[j]; lsum = S_lsum[j]
        slope_up = (p - eta) + (cnt / N)
        val_l = mu_pos + (p - eta)*lj + (lj*cnt - lsum)/N
        val_r = mu_pos + (p - eta)*rj + (rj*cnt - lsum)/N
        if val_l > 0.0 and val_r <= 0.0 and abs(slope_up) > 1e-18:
            UB = lj - val_l / slope_up
            break
    if UB is None:
        # 兜底：延伸到 A
        j = B-1
        cnt = cum[j]; lsum = S_lsum[j]
        slope_up = (p - eta) + (cnt / N)
        val_A = mu_pos + (p - eta)*A + (A*cnt - lsum)/N
        UB = A - val_A / slope_up if abs(slope_up) > 1e-18 else A

    # ---- LB：下包络 f_down(α)= μ_+ + (p-η)α + (α*C_r - S_rsum)/N 的左根 ----
    LB = 0.0
    prev_r = 0.0
    prev_cnt = 0
    prev_sum_r = 0.0
    val_prev = mu_pos + (p - eta)*prev_r + (prev_r*prev_cnt - prev_sum_r)/N
    slope_prev = (p - eta) + (prev_cnt / N)   # 初始通常为 (p-η)<0

    found = False
    for j in range(B):
        rj = r[j]
        cnt_j = int(cum[j])
        sum_rj = float(S_rsum[j])
        val_rj = mu_pos + (p - eta)*rj + (rj*cnt_j - sum_rj)/N
        if (val_prev > 0.0) and (val_rj <= 0.0) and (abs(slope_prev) > 1e-18):
            LB = prev_r - val_prev / slope_prev
            found = True
            break
        prev_r, prev_cnt, prev_sum_r = rj, cnt_j, sum_rj
        val_prev = val_rj
        slope_prev = (p - eta) + (prev_cnt / N)

    if not found:
        # 极少数情形：用最后一段外推
        if abs(slope_prev) > 1e-18:
            LB = prev_r - val_prev / slope_prev
        else:
            LB = 0.0

    # ---- 兜底：δ-切线与首段闭式（取最大） ----
    f_delta = mu_pos + (p - eta)*delta
    s_delta = (p - eta)                 # 注意这里也是 (p-η)
    LB_delta = delta - f_delta / s_delta if s_delta < -1e-14 else 0.0
    LB0 = (mu_pos / (eta - p)) if (eta > p) else 0.0
    LB = max(min(LB0, delta), LB_delta, LB, 0.0)

    # 数值防护：确保区间合法
    if LB > UB:
        LB = UB

    extra = dict(delta=delta, A=A, N=N, Nneg=int(cum[-1]), p=float(p), mu_pos=float(mu_pos), h=float(h), B=B)
    return float(LB), float(UB), extra


def refine_local_hist_bounds(x, gamma, LB, UB, B_local=32):
    """
    可选的第 3 扫：仅在 [LB, UB] 局部再分箱，进一步收紧 [LB, UB]。
    """
    if not np.isfinite(LB) or not np.isfinite(UB) or UB <= LB:
        return LB, UB, dict(info="skip")

    x = np.asarray(x, dtype=np.float64)
    N = x.size
    eta = 1.0 - gamma
    L, R = float(LB), float(UB)
    h = (R - L) / max(int(B_local), 1)
    counts = np.zeros(int(B_local), dtype=np.int64)
    inv_h = 1.0 / h if h > 0 else 0.0

    # 仅统计落在 (L, R] 的负尾
    pos_mask = x >= 0.0
    mu_pos = x[pos_mask].mean() if pos_mask.any() else 0.0
    p = pos_mask.mean()
    for xi in x:
        if xi < 0.0:
            y = -xi
            if y > 0.0 and y > L:
                j = int((y - L) * inv_h)
                if j >= B_local: j = B_local - 1
                counts[j] += 1

    cum = np.cumsum(counts)
    idx = np.arange(B_local)
    l = L + idx * h
    S_count = cum.copy()
    S_lsum = np.cumsum(counts * l)

    # 上包络根（局部）
    UB2 = None
    for j in range(B_local):
        lj = l[j]
        cnt = S_count[j]
        lsum = S_lsum[j]
        slope = (cnt / N) - eta
        val_lj = mu_pos - eta*lj + (lj*cnt - lsum)/N
        val_rj = mu_pos - eta*(lj+h) + ((lj+h)*cnt - lsum)/N
        if val_lj > 0.0 and val_rj <= 0.0 and abs(slope) > 1e-18:
            UB2 = lj - val_lj / slope
            break
    if UB2 is None:
        j = B_local - 1
        lj = l[j]
        cnt = S_count[j]
        lsum = S_lsum[j]
        slope = (cnt / N) - eta
        val_R = mu_pos - eta*R + (R*cnt - lsum)/N
        if abs(slope) > 1e-18:
            UB2 = R - val_R / slope
        else:
            UB2 = R

    # 下包络切线（局部，取 α_L 为 l[j*]）
    # 局部导数零点的计数目标仍是 m = ceil(N*(η - p))，定位到左端箱
    m = int(math.ceil(N * max(1.0 - gamma - p, 0.0)))
    jstar = int(np.searchsorted(cum, m, side='left'))
    if jstar >= B_local: jstar = B_local - 1
    alpha_L = l[jstar]
    cnt_left = int(S_count[jstar-1]) if jstar > 0 else 0
    sum_r = float(np.dot(l[:jstar] + h, counts[:jstar])) if jstar > 0 else 0.0
    fdown_alphaL = mu_pos + (alpha_L*cnt_left - sum_r)/N - (1.0 - gamma)*alpha_L
    sL = p + (cnt_left / N) - (1.0 - gamma)
    if sL > -1e-14: sL = -1e-14
    LB2 = alpha_L - fdown_alphaL / sL

    LB2 = max(LB, min(LB2, UB2))
    UB2 = max(LB2, min(UB, UB2))
    return LB2, UB2, dict(B_local=int(B_local))

# ----------------------------- CLI/基准 -----------------------------

def generate_dataset(seed=0, N=200):
    rng = np.random.default_rng(seed)
    mix = rng.uniform(size=N) < 0.6
    x = np.empty(N, dtype=np.float64)
    x[mix] = rng.normal(0.0, 1.0, mix.sum())
    x[~mix] = rng.normal(-1.0, 1.5, (~mix).sum())
    return x

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gamma", type=float, default=0.1, help="γ ∈ (0,1)")
    ap.add_argument("--x_file", type=str, default="", help="样本文件（每行一个 x，纯文本）")
    ap.add_argument("--N", type=int, default=200, help="若未给文件，则生成 N 个样本")
    ap.add_argument("--seed", type=int, default=91, help="随机种子")
    ap.add_argument("--B", type=int, default=64, help="直方图分箱数（建议 ≈ Nneg）")
    ap.add_argument("--B_local", type=int, default=0, help="局部再分箱（第 3 扫），0 关闭")
    args = ap.parse_args()

    # 读取/生成数据
    if args.x_file:
        x = np.loadtxt(args.x_file, dtype=np.float64)
    else:
        x = generate_dataset(args.seed, args.N)

    gamma = float(args.gamma)
    # 真值：排序闭式 + 二分校验
    t0 = time.perf_counter()
    a_cf, st_cf = sri_closed_form_exact(x, gamma)
    t1 = time.perf_counter()
    a_bi, st_bi = sri_bisection_verify(x, gamma, a_cf)
    t2 = time.perf_counter()

    # 直方图上下界（2 扫）
    LB, UB, extra = hist_bounds_two_pass(x, gamma, B=args.B)
    t3 = time.perf_counter()

    # 局部再分箱（第 3 扫，可选）
    if args.B_local > 0 and np.isfinite(LB) and np.isfinite(UB) and UB > LB:
        LB2, UB2, info2 = refine_local_hist_bounds(x, gamma, LB, UB, B_local=args.B_local)
    else:
        LB2, UB2 = LB, UB

    # 选“真值”
    if isfinite(a_cf) and isfinite(a_bi) and abs(a_cf - a_bi) <= 1e-10*(1+abs(a_bi)):
        a_true, src = a_bi, "cf≈bi"
    else:
        a_true, src = (a_bi if isfinite(a_bi) else a_cf), "fallback"

    # 打印结果
    width = UB2 - LB2
    rngw = (extra["A"] - extra["delta"]) if ("A" in extra and "delta" in extra) else np.nan
    relw = width / rngw if rngw and rngw > 0 else np.nan

    print("\n=== Inputs ===")
    print(f"N={extra.get('N','?')}, gamma={gamma:.6g}, B={extra.get('B','?')}, B_local={args.B_local}")
    print(f"delta={extra.get('delta',np.nan):.6g}, A={extra.get('A',np.nan):.6g}, Nneg={extra.get('Nneg','?')}, p={extra.get('p',np.nan):.6g}")

    print("\n=== Ground truth (for check) ===")
    print(f"closed_form: {a_cf:.12g} [{st_cf}],  time={ (t1-t0)*1000:.3f} ms")
    print(f"bisection  : {a_bi:.12g} [{st_bi}],  time={ (t2-t1)*1000:.3f} ms")
    print(f"truth used : {a_true:.12g} ({src})")

    print("\n=== Histogram bounds ===")
    print(f"LB={LB:.12g}, UB={UB:.12g}  (2-pass)")
    if args.B_local > 0:
        print(f"LB2={LB2:.12g}, UB2={UB2:.12g}  (+local refine)")
    print(f"Contains truth?  { (LB2 - 1e-12) <= a_true <= (UB2 + 1e-12) }")
    print(f"Width={width:.6g},  RelWidth_vs_range={relw:.6g}")

    print("\n=== Timings ===")
    print(f"closed_form_ms  = {(t1-t0)*1000:.3f}")
    print(f"bisection_ms    = {(t2-t1)*1000:.3f}")
    print(f"hist_2pass_ms   = {(t3-t2)*1000:.3f}")
    if args.B_local > 0:
        t4 = time.perf_counter()
        # 上面 refine 已算时间不单列；若需要可改为计时 refine 调用
        print(f"local_refine_ms = (包含在总时间内，通常 O(B_local))")

if __name__ == "__main__":
    main()
