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
# ===== Numba-accelerated histogram bounds (no `atomic`) =====
# ===== Numba-accelerated histogram bounds (no `atomic`) =====
try:
    from numba import njit, prange
    _HAVE_NUMBA = True
except Exception:
    _HAVE_NUMBA = False

if _HAVE_NUMBA:
    import numpy as _np

    @njit(cache=True, fastmath=True)
    def _pass1_stats_numba(x):
        # 返回 p, mu_pos, delta, A, has_neg
        N = x.size
        n_pos = 0
        sum_pos = 0.0
        delta = 1e308
        A = 0.0
        has_neg = False
        for i in range(N):
            xi = x[i]
            if xi >= 0.0:
                n_pos += 1
                sum_pos += xi
            else:
                y = -xi
                if y > 0.0:
                    has_neg = True
                    if y < delta: delta = y
                    if y > A:     A = y
        p = n_pos / N
        mu_pos = sum_pos / N
        if not has_neg:
            delta = 0.0
            A = 0.0
        return p, mu_pos, delta, A, has_neg

    # 串行直方图（N 小时更快）
    @njit(cache=True, fastmath=True)
    def _hist_counts_serial(x, delta, A, B):
        counts = _np.zeros(B, _np.int64)
        inv_h = B / (A - delta)  # 1/h
        N = x.size
        for i in range(N):
            xi = x[i]
            if xi < 0.0:
                y = -xi
                if y > 0.0:
                    j = int((y - delta) * inv_h)
                    if j < 0: j = 0
                    elif j >= B: j = B - 1
                    counts[j] += 1
        return counts

    # 并行直方图（分块私有 → 归并），大 N 时更快
    @njit(parallel=True, cache=True, fastmath=True)
    def _hist_counts_blocked(x, delta, A, B):
        N = x.size
        T = min(32, max(1, N))
        counts_local = _np.zeros((T, B), _np.int64)
        inv_h = B / (A - delta)
        for t in prange(T):
            start = (t * N) // T
            end   = ((t + 1) * N) // T
            loc = counts_local[t]
            for i in range(start, end):
                xi = x[i]
                if xi < 0.0:
                    y = -xi
                    if y > 0.0:
                        j = int((y - delta) * inv_h)
                        if j < 0: j = 0
                        elif j >= B: j = B - 1
                        loc[j] += 1
        counts = _np.zeros(B, _np.int64)
        for t in range(T):
            for j in range(B):
                counts[j] += counts_local[t, j]
        return counts

    @njit(cache=True, fastmath=True)
    def _prefix_int(arr):
        out = _np.empty_like(arr)
        s = 0
        for i in range(arr.size):
            s += arr[i]
            out[i] = s
        return out

    @njit(cache=True, fastmath=True)
    def _prefix_float_from_weight(weights, vals):
        out = _np.empty(weights.size, _np.float64)
        s = 0.0
        for i in range(weights.size):
            s += weights[i] * vals[i]
            out[i] = s
        return out

    # 上包络左根：f_up(α)= μ_+ + (p-η)α + (α*C_l - S_lsum)/N
    @njit(cache=True, fastmath=True)
    def _upper_envelope_left_root(B, N, p, eta, mu_pos, delta, h, cum, S_lsum):
        for j in range(B):
            lj = delta + j * h
            rj = lj + h
            cnt = float(cum[j])
            lsum = S_lsum[j]
            slope = (p - eta) + (cnt / N)
            val_l = mu_pos + (p - eta)*lj + (lj*cnt - lsum)/N
            val_r = mu_pos + (p - eta)*rj + (rj*cnt - lsum)/N
            if (val_l > 0.0) and (val_r <= 0.0) and (abs(slope) > 1e-18):
                return lj - val_l / slope
        # 兜底延伸到 A
        A = delta + B * h
        j = B - 1
        cnt = float(cum[j])
        lsum = S_lsum[j]
        slope = (p - eta) + (cnt / N)
        val_A = mu_pos + (p - eta)*A + (A*cnt - lsum)/N
        return (A - val_A / slope) if abs(slope) > 1e-18 else A

    # 下包络左根：f_down(α)= μ_+ + (p-η)α + (α*C_r - S_rsum)/N
    @njit(cache=True, fastmath=True)
    def _lower_envelope_left_root(B, N, p, eta, mu_pos, delta, h, cum, S_rsum):
        prev_r = 0.0
        prev_cnt = 0.0
        prev_sum_r = 0.0
        val_prev = mu_pos + (p - eta)*prev_r + (prev_r*prev_cnt - prev_sum_r)/N
        slope_prev = (p - eta) + (prev_cnt / N)
        for j in range(B):
            rj = delta + (j + 1) * h
            cnt_j = float(cum[j])
            sum_rj = S_rsum[j]
            val_rj = mu_pos + (p - eta)*rj + (rj*cnt_j - sum_rj)/N
            if (val_prev > 0.0) and (val_rj <= 0.0) and (abs(slope_prev) > 1e-18):
                return prev_r - val_prev / slope_prev
            prev_r = rj
            prev_cnt = cnt_j
            prev_sum_r = sum_rj
            val_prev = val_rj
            slope_prev = (p - eta) + (prev_cnt / N)
        # 兜底：最后一段外推
        return (prev_r - val_prev / slope_prev) if abs(slope_prev) > 1e-18 else 0.0

    def sri_bounds_hist_numba(x, gamma, B=256, B_local=0):
        """
        Numba 加速两扫（可选第三扫可后续扩展）
        返回：LB, UB, info(dict)
        """
        x = _np.asarray(x, _np.float64)
        N = x.size
        eta = 1.0 - gamma
        if N == 0:
            return 0.0, 0.0, dict(info="empty")

        # Pass1
        p, mu_pos, delta, A, has_neg = _pass1_stats_numba(x)
        if not has_neg:
            return 0.0, 0.0, dict(info="no_negative_tail", N=N, p=float(p), mu_pos=float(mu_pos))
        if eta > p:
            alpha1 = mu_pos / (eta - p)
            if alpha1 <= delta:
                return float(alpha1), float(alpha1), dict(info="alpha1_exact", N=N, p=float(p), mu_pos=float(mu_pos),
                                                         delta=float(delta), A=float(A))

        # Pass2
        B = int(B) if int(B) > 0 else 64
        h = (A - delta) / B if A > delta else 1.0
        if not (h > 0.0):
            return 0.0, 0.0, dict(info="degenerate_bins", N=N)

        # 小 N / 小 B 走串行，大 N 走并行
        use_parallel = (N >= 20000) or (B >= 2048)
        counts = _hist_counts_blocked(x, delta, A, B) if use_parallel else _hist_counts_serial(x, delta, A, B)

        cum = _prefix_int(counts)
        l_vals = delta + (_np.arange(B, dtype=_np.float64) * h)
        r_vals = l_vals + h
        S_lsum = _prefix_float_from_weight(counts.astype(_np.float64), l_vals)
        S_rsum = _prefix_float_from_weight(counts.astype(_np.float64), r_vals)

        UB = float(_upper_envelope_left_root(B, float(N), float(p), float(eta), float(mu_pos),
                                             float(delta), float(h), cum.astype(_np.int64), S_lsum.astype(_np.float64)))
        LB = float(_lower_envelope_left_root(B, float(N), float(p), float(eta), float(mu_pos),
                                             float(delta), float(h), cum.astype(_np.int64), S_rsum.astype(_np.float64)))

        # 兜底：δ-切线/首段闭式
        f_delta = mu_pos + (p - eta)*delta
        s_delta = (p - eta)
        if s_delta < -1e-14:
            LB_delta = delta - f_delta / s_delta
            if LB_delta > LB:
                LB = LB_delta
        if eta > p:
            LB0 = mu_pos / (eta - p)
            if (LB0 <= delta) and (LB0 > LB):
                LB = LB0
        if LB < 0.0: LB = 0.0
        if LB > UB:  # 数值防护
            LB = UB

        info = dict(N=N, p=float(p), mu_pos=float(mu_pos), delta=float(delta), A=float(A),
                    Nneg=int(cum[-1]), h=float(h), B=B, note=("2-pass(numba," + ("par)" if use_parallel else "ser)")))
        return float(LB), float(UB), info

    # —— 预热：按实战规模把所有 jitted 内核编译好，避免把编译/线程初始化算进计时 ——
    def numba_warmup(x, gamma, B):
        if not _HAVE_NUMBA:
            return
        p, mu_pos, delta, A, has_neg = _pass1_stats_numba(x)
        if not has_neg:
            return
        # 两种直方图都跑一遍，防止后续切换路径再次编译
        _ = _hist_counts_serial(x, delta, A, int(B))
        _ = _hist_counts_blocked(x, delta, A, int(B))
        # 前缀 & 包络根预热
        dummy = _np.zeros(int(B), _np.int64)
        _ = _prefix_int(dummy)
        l_vals = delta + (_np.arange(int(B), dtype=_np.float64) * ((A - delta)/max(int(B),1)))
        r_vals = l_vals + ((A - delta)/max(int(B),1))
        _ = _prefix_float_from_weight(dummy.astype(_np.float64), l_vals)
        _ = _prefix_float_from_weight(dummy.astype(_np.float64), r_vals)
        h = (A - delta)/max(int(B),1) if (A > delta) else 1.0
        cum = _prefix_int(dummy)
        S_lsum = _prefix_float_from_weight(dummy.astype(_np.float64), l_vals)
        S_rsum = _prefix_float_from_weight(dummy.astype(_np.float64), r_vals)
        _ = _upper_envelope_left_root(int(B), float(x.size), float(p), float(1.0 - gamma), float(mu_pos),
                                      float(delta), float(h), cum.astype(_np.int64), S_lsum.astype(_np.float64))
        _ = _lower_envelope_left_root(int(B), float(x.size), float(p), float(1.0 - gamma), float(mu_pos),
                                      float(delta), float(h), cum.astype(_np.int64), S_rsum.astype(_np.float64))
else:
    # 环境无 numba 时给出兜底函数，防止 import 错误
    def sri_bounds_hist_numba(x, gamma, B=256, B_local=0):
        raise RuntimeError("Numba not available in this environment.")
    def numba_warmup(x, gamma, B):
        return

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
    ap.add_argument("--seed", type=int, default=910, help="随机种子")
    ap.add_argument("--B", type=int, default=2000, help="直方图分箱数（建议 ≈ Nneg）")
    ap.add_argument("--B_local", type=int, default=0, help="局部再分箱（第 3 扫），0 关闭")
    args = ap.parse_args()

    # 读取/生成
    if args.x_file:
        x = np.loadtxt(args.x_file, dtype=np.float64)
    else:
        x = generate_dataset(args.seed, args.N)
    gamma = float(args.gamma)

    # —— Ground truth —— #
    t0 = time.perf_counter()
    a_cf, st_cf = sri_closed_form_exact(x, gamma)
    t1 = time.perf_counter()
    a_bi, st_bi = sri_bisection_verify(x, gamma, a_cf)
    t2 = time.perf_counter()

    if isfinite(a_cf) and isfinite(a_bi) and abs(a_cf - a_bi) <= 1e-10*(1+abs(a_bi)):
        a_true, src = a_bi, "cf≈bi"
    else:
        a_true, src = (a_bi if isfinite(a_bi) else a_cf), "fallback"

    # —— NumPy 两扫 —— #
    t_np0 = time.perf_counter()
    LB_np, UB_np, extra_np = hist_bounds_two_pass(x, gamma, B=args.B)
    t_np1 = time.perf_counter()

    # —— Numba 两扫（预热后计时） —— #
    try:
        numba_warmup(x, gamma, args.B)
        t_nb0 = time.perf_counter()
        LB_nb, UB_nb, extra_nb = sri_bounds_hist_numba(x, gamma, B=args.B, B_local=args.B_local)
        t_nb1 = time.perf_counter()
        have_numba = True
    except Exception as e:
        LB_nb = UB_nb = np.nan
        extra_nb = {}
        t_nb0 = t_nb1 = time.perf_counter()
        have_numba = False

    # —— 打印 —— #
    print("\n=== Inputs ===")
    print(f"N={extra_np.get('N','?')}, gamma={gamma:.6g}, B={extra_np.get('B','?')}, B_local={args.B_local}")
    print(f"delta={extra_np.get('delta',np.nan):.6g}, A={extra_np.get('A',np.nan):.6g}, "
          f"Nneg={extra_np.get('Nneg','?')}, p={extra_np.get('p',np.nan):.6g}")

    print("\n=== Ground truth (for check) ===")
    print(f"closed_form: {a_cf:.12g} [{st_cf}],  time={(t1-t0)*1000:.3f} ms")
    print(f"bisection  : {a_bi:.12g} [{st_bi}],  time={(t2-t1)*1000:.3f} ms")
    print(f"truth used : {a_true:.12g} ({src})")

    # NumPy
    width_np = UB_np - LB_np
    rngw_np  = (extra_np["A"] - extra_np["delta"]) if ("A" in extra_np and "delta" in extra_np) else np.nan
    relw_np  = width_np / rngw_np if rngw_np and rngw_np > 0 else np.nan
    print("\n=== Histogram bounds (NumPy / 2-pass) ===")
    print(f"LB={LB_np:.12g}, UB={UB_np:.12g}")
    print(f"Contains truth?  { (LB_np - 1e-12) <= a_true <= (UB_np + 1e-12) }")
    print(f"Width={width_np:.6g},  RelWidth_vs_range={relw_np:.6g}")

    # Numba
    if have_numba:
        width_nb = UB_nb - LB_nb
        rngw_nb  = (extra_nb["A"] - extra_nb["delta"]) if ("A" in extra_nb and "delta" in extra_nb) else np.nan
        relw_nb  = width_nb / rngw_nb if rngw_nb and rngw_nb > 0 else np.nan
        print("\n=== Histogram bounds (Numba / 2-pass) ===")
        print(f"LB={LB_nb:.12g}, UB={UB_nb:.12g}")
        print(f"Contains truth?  { (LB_nb - 1e-12) <= a_true <= (UB_nb + 1e-12) }")
        print(f"Width={width_nb:.6g},  RelWidth_vs_range={relw_nb:.6g}")

    print("\n=== Timings ===")
    print(f"closed_form_ms   = {(t1-t0)*1000:.3f}")
    print(f"bisection_ms     = {(t2-t1)*1000:.3f}")
    print(f"hist_numpy_ms    = {(t_np1-t_np0)*1000:.3f}")
    if have_numba:
        print(f"hist_numba_ms    = {(t_nb1-t_nb0)*1000:.3f}  (JIT预热后)")
    else:
        print("hist_numba_ms    = N/A  (Numba unavailable)")

if __name__ == "__main__":
    main()
