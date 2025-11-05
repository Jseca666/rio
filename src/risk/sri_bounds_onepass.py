import numpy as np
from math import isfinite
try:
    from numba import njit
    _HAVE_NUMBA = True
except Exception:
    _HAVE_NUMBA = False

if _HAVE_NUMBA:
    @njit(cache=True)
    def _one_pass_stats_core(x):
        n = x.shape[0]
        mu_plus = 0.0; mu_minus = 0.0; mu2_minus = 0.0
        p_ge0_cnt = 0; p_eq0_cnt = 0; pi_delta_cnt = 0
        n_neg = 0; L = 1.0e308; U = -1.0e308; delta = 1.0e308
        for i in range(n):
            xi = x[i]
            if xi < L: L = xi
            if xi > U: U = xi
            if xi >= 0.0:
                mu_plus += xi; p_ge0_cnt += 1
                if xi == 0.0: p_eq0_cnt += 1
            else:
                a = -xi
                mu_minus += a; mu2_minus += a*a; n_neg += 1
                if a < delta: delta = a; pi_delta_cnt = 1
                elif a == delta: pi_delta_cnt += 1
        mu_plus/=n; mu_minus/=n; mu2_minus/=n
        p_ge0 = p_ge0_cnt / n; p_eq0 = p_eq0_cnt / n; A = -L
        if n_neg == 0:
            delta = float('inf'); pi_delta = 0.0
        else:
            if delta < 0.0: delta = 0.0
            if A >= 0.0 and delta > A: delta = A
            pi_delta = pi_delta_cnt / n
        m = mu_plus - mu_minus
        return (mu_plus, mu_minus, mu2_minus, m, p_ge0, p_eq0, L, U, A, n_neg, delta, pi_delta)

def one_pass_stats(x):
    x = np.asarray(x, dtype=np.float64)
    if _HAVE_NUMBA:
        (mu_plus, mu_minus, mu2_minus, m, p_ge0, p_eq0, L, U, A, n_neg, delta, pi_delta) = _one_pass_stats_core(x)
        return dict(mu_plus=float(mu_plus), mu_minus=float(mu_minus), mu2_minus=float(mu2_minus), m=float(m),
                    p_ge0=float(p_ge0), p_eq0=float(p_eq0), L=float(L), U=float(U), A=float(A),
                    n_neg=int(n_neg), delta=float(delta), pi_delta=float(pi_delta))
    else:
        pos = (x >= 0); neg = ~pos; y = -x[neg]
        mu_plus = float(x[pos].sum() / x.size) if pos.any() else 0.0
        mu_minus= float(y.sum() / x.size) if y.size else 0.0
        mu2_minus=float((y*y).sum() / x.size) if y.size else 0.0
        m = mu_plus - mu_minus; p_ge0 = float(pos.mean()); p_eq0 = float((x==0).mean())
        L = float(x.min()) if x.size else float('inf'); U = float(x.max()) if x.size else float('-inf')
        A = -L if np.isfinite(L) else 0.0; delta = float(y.min()) if y.size else float('inf')
        pi_delta = float(((y == delta).sum() / x.size)) if y.size else 0.0
        if np.isfinite(delta):
            if delta < 0.0: delta = 0.0
            if A >= 0.0 and delta > A:
                delta = A
                if y.size and delta == A: pi_delta = float(((y == delta).sum() / x.size))
        return dict(mu_plus=mu_plus, mu_minus=mu_minus, mu2_minus=mu2_minus, m=m,
                    p_ge0=p_ge0, p_eq0=p_eq0, L=L, U=U, A=A, n_neg=int(neg.sum()), delta=delta, pi_delta=pi_delta)

def f_alpha(x, gamma, alpha):
    x = np.asarray(x, dtype=np.float64)
    if _HAVE_NUMBA:
        from .sri_bisect import _f_alpha_sum_jit
        total = _f_alpha_sum_jit(x, float(alpha))
        return float(total / x.shape[0] - (1.0 - gamma) * alpha)
    else:
        return float(np.maximum(0.0, x + alpha).mean() - (1.0 - gamma) * alpha)

def lower_bound_guaranteed(stats, gamma, x, rel=1e-12, abs_tol=1e-15):
    """
    单遍 SRI 下界（含数值护栏）：
    - 若 η<=p_ge0（含容差），LB=0
    - 否则先尝试 alpha1（基于 mu_plus、p_ge0 / p_gt0）
    - 若 f(δ-) 明显为正，考虑 alphaL，但加“单点护栏”
    约定：eta = 1 - gamma
    """
    import numpy as np

    x = np.asarray(x, dtype=np.float64)

    # ---- 读取单遍统计 ----
    mu_plus  = float(stats["mu_plus"])
    mu_minus = float(stats.get("mu_minus", 0.0))
    p_ge0    = float(stats["p_ge0"])
    p_eq0    = float(stats.get("p_eq0", 0.0))
    p_gt0    = float(p_ge0 - p_eq0)
    delta    = float(stats["delta"])
    L_min    = float(stats.get("L", 0.0))             # L = min(x)
    A        = float(stats.get("A", max(0.0, -L_min)))# 用 stats 的 L 计算，避免重扫

    # ---- 尺度与容差（不再扫 x）----
    scale_seg   = max(1.0, abs(mu_plus), abs(delta), A)
    base_scale  = 1.0 + (abs(mu_plus) + abs(mu_minus)) + A  # ≈ 1 + E|x| + A
    tol_zero    = abs_tol + rel * scale_seg
    tol_seg     = max(tol_zero, 1e-10 * base_scale)         # 放宽：减少 f(δ-) 伪阳性

    # （1）η <= p_ge0 的零根判定
    eta = 1.0 - float(gamma)
    if eta <= p_ge0 + tol_zero:
        return 0.0, 0.0, "zero"

    # （2）alpha1 候选（p = p_ge0 / p_gt0）
    def _alpha1(p):
        denom = eta - p
        return (mu_plus / denom) if (denom > 0.0) else float("inf")

    a1_ge0  = _alpha1(p_ge0)
    a1_gt0  = _alpha1(p_gt0)
    a1_best = min(a1_ge0, a1_gt0)

    # 计算 f(δ-)（δ 左极限：对齐实现用 nextafter）
    delta_sub = np.nextafter(max(0.0, delta), 0.0)
    f_delta_minus_true = (mu_plus + delta_sub * p_ge0 - eta * delta_sub)

    # 工具：LB 单点护栏（只在需要时触发一次 O(N)）
    def _guard_lb(lb_val: float) -> float:
        scale_guard = 1.0 + abs(float(lb_val)) + (abs(mu_plus) + abs(mu_minus))  # ≈ 1 + |LB| + E|x|
        tol_guard   = max(abs_tol, 1e-12) * scale_guard
        f_lb = f_alpha(x, gamma, float(lb_val))  # 确保工程里已可见 f_alpha
        if f_lb > tol_guard:
            # 斜率 ≤ 1：左移 f(LB) 一步，必使 f<=0；再向 0 退 1 ULP，稳在根左
            lb_new = max(0.0, float(lb_val) - f_lb)
            return np.nextafter(lb_new, 0.0)
        return float(lb_val)

    # （3）alpha1 分支（f(δ-) 不显著为正）
    if f_delta_minus_true <= tol_seg:
        cand = min(a1_best, delta, A)
        lb   = np.nextafter(max(0.0, cand), 0.0)
        lb   = _guard_lb(lb)          # ← 给 alpha1 也加一次单点护栏
        return float(lb), float(a1_ge0), "alpha1"

    # （4）考虑 alphaL（需两个条件：den_L > 0 且 f(δ-) > 0）
    pi_delta = float(stats.get("pi_delta", 0.0))
    den_L    = eta - p_ge0 - pi_delta
    # 起步下界至少不超过 δ 与 A（并向左内缩 1 ULP）
    lb_min = np.nextafter(max(0.0, min(delta, A)), 0.0)

    if (den_L > tol_seg) and (f_delta_minus_true > tol_seg):
        aL  = delta + f_delta_minus_true / den_L
        lb  = max(lb_min, min(aL, A))   # 钳在 [0, A] 且不低于 δ-ULP
        lb2 = _guard_lb(lb)             # 单点护栏：若仍在根右侧则左移
        if lb2 < lb - 0.0:              # 护栏生效，说明原 aL 偏右
            return float(lb2), float(a1_ge0), "alphaL_guard"
        return float(lb2), float(a1_ge0), "alphaL"

    # （5）无法安全用 alphaL：退回 δ 分支（已向左内缩且≤A）
    return float(lb_min), float(a1_ge0), "delta"

import numpy as np

def upper_bound_safe(stats, gamma, mode="t1", eps=1e-12):
    """
    返回一个“保证可行”的上界 UB（未做验根护栏；护栏放到外层用 x 做一次 f(UB) 检）
    - 候选：端点 A、两段极端解（cand1）、夹点（alpha_mid）、Cantelli(t1)、线性尾段保底
    - 最后统一钳位到 [0, A]
    """
    mu_plus   = float(stats["mu_plus"])
    mu_minus  = float(stats["mu_minus"])
    mu2_minus = float(stats.get("mu2_minus", 0.0))
    p_ge0     = float(stats["p_ge0"])
    A         = float(stats["A"])
    delta     = float(stats["delta"])
    m         = float(stats.get("m", mu_plus - mu_minus))

    # 均值为正 => 右段无根，UB=+inf
    if m > 0.0:
        return float("inf")

    p_minus = max(0.0, 1.0 - p_ge0)
    cands = []

    # 统一的尺度化容差（不再扫 x，直接用 μ⁺+μ⁻ 近似 E|x|）
    base_scale = 1.0 + abs(mu_plus) + abs(mu_minus) + abs(A) + abs(delta)
    tolA = max(eps, 1e-12) * base_scale

    # 1) 端点 A（若在左段满足 f(A)≤0 的充分条件）
    # 判据：m + (1-γ)A ≤ 0 （允许少许容差）
    if (A > 0.0) and (m + (1.0 - gamma) * A <= tolA):
        cands.append(A)

    # 2) 两个封闭式候选（两段最坏组合）
    # 条件：p_minus>0 且 右段存在（(1-γ) - p_ge0 > 0）
    den_right = (1.0 - gamma) - p_ge0
    if (A > 0.0) and (p_minus > eps) and (den_right > eps):
        cand1a = mu_minus / p_minus
        cand1b = (mu_plus + mu_minus) / den_right
        cand1  = max(cand1a, cand1b)
        if cand1 <= A + tolA:
            cands.append(cand1)

    # 3) 夹点（delta 与 A 的混合）
    if (p_minus > eps) and np.isfinite(delta) and (delta < A - 1e-15):
        B = mu_minus / p_minus                  # 负段均值幅度
        denom = (A - delta)
        if denom > eps:
            q = (A - B) / denom                 # 右端点 A 与 δ 的线性权重
            q = min(max(q, 0.0), 1.0)
            den_mid = (1.0 - gamma) - p_ge0 - p_minus * q
            num_mid = mu_plus - p_minus * q * delta
            if den_mid > eps:
                alpha_mid = num_mid / den_mid
                Lmid = max(delta, 0.0)
                if alpha_mid >= Lmid - tolA:
                    cands.append(min(alpha_mid, A))

    # 4) Cantelli 型（t1）
    if mode.lower() == "t1":
        if (p_minus > eps) and np.isfinite(delta) and (delta < A - 1e-15):
            B  = mu_minus / p_minus
            B2 = mu2_minus / p_minus if (mu2_minus > 0.0) else (B * B)
            sigma2 = max(0.0, B2 - B * B)
            L = max(delta, 0.0)
            U = min(A, B - 1e-15)              # 右端别超过负段均值 B
            if (sigma2 > eps) and (U > L + 1e-12):
                def g_cantelli(alpha):
                    t = B - alpha
                    frac = sigma2 / (sigma2 + t * t)       # ∈ (0,1)
                    return mu_plus + alpha * p_ge0 + p_minus * (alpha - delta) * frac - (1.0 - gamma) * alpha
                gL = g_cantelli(L)
                gU = g_cantelli(U)
                if gL <= tolA:
                    cands.append(L)
                elif gU <= -tolA:
                    a, b = L, U; fa, fb = gL, gU
                    # 二分找 g=0
                    for _ in range(50):
                        mid = 0.5 * (a + b); fm = g_cantelli(mid)
                        if abs(fm) <= tolA or (b - a) <= 1e-12 * max(1.0, abs(mid)):
                            cands.append(mid); break
                        if fa * fm <= 0.0:
                            b, fb = mid, fm
                        else:
                            a, fa = mid, fm

    # 5) 线性尾段保底：f 在右段的线性上界根（可作为兜底候选）
    if (1.0 - gamma) > eps:
        a_last = max(0.0, (-m) / (1.0 - gamma))
        # 只要有限就加入（防止 cands 为空），再统一钳位
        if np.isfinite(a_last):
            cands.append(min(a_last, A))

    # 若仍无候选，则 UB=+∞（无可行有限上界）
    if not cands:
        return float("inf")

    # 取最小候选，并统一钳位到 [0, A]
    ub = min(cands)
    ub = max(0.0, min(ub, max(0.0, A)))
    return float(ub)

def bounds_guarded(x_eff: np.ndarray, eta: float, tol: float, ub_mode: str = "t1", guard: bool = True):
    gamma = 1.0 - float(eta)
    st = one_pass_stats(x_eff)

    lb, _, _ = lower_bound_guaranteed(st, gamma, x_eff)
    ub = upper_bound_safe(st, gamma, mode=ub_mode)

    if guard and np.isfinite(ub):
        # 统一的尺度化容差（免 O(N)）：1 + |UB| + E|x| ≈ 1 + |UB| + (μ⁺+μ⁻)
        scale = 1.0 + abs(float(ub)) + (abs(float(st["mu_plus"])) + abs(float(st["mu_minus"])))
        tol_scaled = max(tol, 1e-12) * scale
        if f_alpha(x_eff, gamma, float(ub)) > tol_scaled:
            ub = float("inf")

    return float(lb), float(ub), (not np.isfinite(ub))

