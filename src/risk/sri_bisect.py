import numpy as np, time
from math import isfinite
from typing import Optional, NamedTuple

try:
    from numba import njit
    _HAVE_NUMBA = True
except Exception:
    _HAVE_NUMBA = False

if _HAVE_NUMBA:
    @njit(cache=True)
    def _f_alpha_sum_jit(x, alpha):
        n = x.shape[0]; s = 0.0
        for i in range(n):
            v = x[i] + alpha
            if v > 0.0: s += v
        return s

def f_alpha(x, gamma, alpha):
    x = np.asarray(x, dtype=np.float64)
    if _HAVE_NUMBA:
        total = _f_alpha_sum_jit(x, float(alpha))
        return float(total / x.shape[0] - (1.0 - gamma) * alpha)
    else:
        return float(np.maximum(0.0, x + alpha).mean() - (1.0 - gamma) * alpha)

def sri_closed_form_exact(x, gamma, eps=1e-14):
    x = np.asarray(x, dtype=np.float64); n = x.size
    if n == 0: return 0.0, "finite"
    pos = (x >= 0.0)
    n_pos = int(np.sum(pos)); sum_pos = float(np.sum(x[pos]))
    y = -x[~pos]; 
    if y.size: y.sort(kind="mergesort")
    K = y.size; T = np.zeros(K+1); 
    if K>0: T[1:] = np.cumsum(y)
    def Lk(k): return 0.0 if k==0 else y[k-1]
    def Rk(k): return y[k] if k<K else np.inf
    alpha_star = None
    for k in range(K+1):
        s = (n_pos + k)/n - (1-gamma)
        b = (sum_pos - T[k])/n
        L, R = Lk(k), Rk(k)
        if abs(s) <= eps:
            if b <= eps: alpha_star = max(0.0, L); break
            continue
        a = -b / s
        if a >= max(0.0, L - eps) and a <= R + eps:
            alpha_star = float(max(a, 0.0)); break
    if alpha_star is None:
        m = float(np.mean(x))
        if m > 0.0: return float("inf"), "infinite"
        s_last = 1.0 - gamma
        if s_last <= eps: return 0.0, "finite"
        A_last = 0.0 if K == 0 else float(y[-1])
        a_last = max(0.0, -m / s_last)
        if a_last + 1e-14 < A_last: return float("inf"), "infinite"
        alpha_star = float(a_last)
    return float(alpha_star), "finite"

import numpy as np



def _tail_A(x: np.ndarray) -> float:
    """A = max_{x<0}(-x)，若无负样本则 A = 0."""
    x = np.asarray(x, np.float64)
    neg = x < 0.0
    if not np.any(neg):
        return 0.0
    return float(np.max(-x[neg]))


def _scaled_tols(x: np.ndarray, a: float, b: float, tol: float):
    """返回 (ftol, rtol)：函数值/区间长度的尺度化容差。"""
    scale = 1.0 + abs(a) + abs(b) + float(np.mean(np.abs(x)))
    ftol = max(tol, 1e-12) * scale
    rtol = max(tol, 1e-12)
    return ftol, rtol


def sri_bisection_verify(x: np.ndarray,
                         gamma: float,
                         alpha_cf: float,
                         L: float | None = None,
                         U: float | None = None,
                         tol: float = 1e-12,
                         max_iter: int = 200):
    """
    精确 SRI（二分，返回最小非负根），接口与 risk_api 的调用保持一致。
    关键不变量：始终维护 f(a) >= 0, f(b) <= 0；终止时返回 b ⇒ 最小根。
    * 若 f(0) <= 0    ⇒ 返回 0
    * 若 f(A)  > 0    ⇒ 返回 +inf（A = max{-x: x<0}，右侧斜率 γ>0，故无根）
    * 否则根位于 [0, A]；若传入了 clamp(L,U)，尽量用 [max(0,L), min(A,U)] 缩短区间，
      但保证仍满足 f(a)>=0, f(b)<=0；不满足时回退到 [0, A]。

    返回: (alpha_star, n_iters)
    """
    x = np.asarray(x, np.float64)

    # ---------- 结构化早判 ----------
    f0 = f_alpha(x, gamma, 0.0)
    if f0 <= 0.0:
        return 0.0, 0  # 最小非负根即 0

    A = _tail_A(x)
    fA = f_alpha(x, gamma, A)
    if fA > 0.0:
        # A 右侧斜率恒为 γ>0，A 处已 >0 ⇒ 后续更不可能 ≤0 ⇒ 无根
        return float("inf"), 0

    # 到这里：存在有限根，且最小根一定 ∈ (0, A]
    # ---------- 先尝试用 clamp 缩短括号 ----------
    a = 0.0
    b = A
    if L is not None or U is not None:
        a_try = max(0.0, float(L)) if (L is not None and np.isfinite(L)) else 0.0
        b_try = float(U) if (U is not None and np.isfinite(U)) else A
        b_try = min(b_try, A)  # 根不会超过 A
        # 计算端点函数值
        fa = f_alpha(x, gamma, a_try)
        fb = f_alpha(x, gamma, b_try)
        # 需要不变量：fa >= 0, fb <= 0
        if (fa >= 0.0) and (fb <= 0.0):
            a, b = a_try, b_try
        else:
            # 回退到 [0, A]（此时 f(0)>0 且 f(A)<=0 已保证能括号）
            a, b = 0.0, A

    # 再次确保不变量
    fa = f_alpha(x, gamma, a)
    fb = f_alpha(x, gamma, b)
    if not (fa >= 0.0 and fb <= 0.0):
        # 理论上不会到这里；若到了，强行回到 [0,A]
        a, b = 0.0, A
        fa = f_alpha(x, gamma, a)
        fb = f_alpha(x, gamma, b)

    # ---------- 二分：保持“右端 f<=0”，返回 b 作为“最小根” ----------
    ftol, rtol = _scaled_tols(x, a, b, tol)
    iters = 0
    for _ in range(max_iter):
        m = 0.5 * (a + b)
        fm = f_alpha(x, gamma, m)

        # 收敛判断：函数值足够小，或区间足够短（相对量纲）
        if (abs(fm) <= ftol) or ((b - a) <= rtol * (1.0 + abs(b))):
            return float(b), iters + 1  # 返回 b ⇒ 最小使 f<=0 的点

        if fm <= 0.0:
            # 右端保持 f<=0
            b, fb = m, fm
        else:
            a, fa = m, fm

        iters += 1

    # 保护性返回：到达迭代上限时仍给出“右端 b”
    return float(b), iters


def sri_exact_via_closedform_and_verify(x_eff: np.ndarray, eta: float, tol: float):
    t0 = time.perf_counter()
    gamma = 1.0 - float(eta)
    a_cf, flag = sri_closed_form_exact(x_eff, gamma)
    if flag == "infinite":
        dt = time.perf_counter() - t0
        return float('inf'), 0, dt
    a_bi, _, iters = sri_bisection_verify(x_eff, gamma, a_cf, tol=tol, return_iters=True)
    alpha = float(a_bi if np.isfinite(a_bi) else a_cf)
    dt = time.perf_counter() - t0
    return float(alpha), int(iters), float(dt)
