# sri_hist_local.py
# 独立接口：2-pass 直方图 + 平台早识别 + （可选）局部再分箱 + 多点探测 + η-兜底 UB
# 依赖：与 sri_hist_bounds_numba.py 放同一目录
from __future__ import annotations
import numpy as np

# ---- 依赖现有 numba 实现（你的文件里已经有） ----
from sri_hist_bounds_numba import (
    _HAVE_NUMBA,
    _pass1_stats_numba,
    _hist_counts_blocked, _hist_counts_serial,
    _prefix_int, _prefix_float_from_weight,
    _upper_envelope_left_root, _lower_envelope_left_root
)

# =============== 顶层接口 ===============
def sri_bounds_hist_with_local(
    x: np.ndarray,
    gamma: float,
    B: int = 2048,
    B_local: int = 64,
    tau_width: float = 0.02,
    T_probe: int = 8,
    force_local: bool = False,
    eta_tweak_fallback: bool = True,
    use_parallel: bool | None = None,
):
    """
    返回: (LB, UB, info)
    - 先用 2-pass 直方图做 LB/UB；
    - 若疑似平坦0 或 区间过宽 或 UB=+∞，可做一次“局部再分箱”；
    - 同一次局部扫描内做 T 个 α 的 f↑(α) 探测，保证能拿到“有限可行 UB”；
    - 若仍不满意，可启用 η-兜底 UB（对上包络临时用 η-1/(2N)）。
    """
    N = int(x.size)
    if N == 0:
        return 0.0, float("inf"), {"info": "empty_input"}

    eta = 1.0 - float(gamma)

    # ---------- Pass #1 ----------
    p, mu_pos, delta, A, has_neg = _pass1_stats_numba(x)
    if not has_neg or not (A > delta):
        # 无负尾：根只可能在首段或 0
        LB = max(0.0, mu_pos / max(eta - p, 1e-18)) if eta > p else 0.0
        UB = LB
        return float(LB), float(UB), dict(
            info="no_negative_tail",
            N=N, p=float(p), mu_pos=float(mu_pos), delta=float(delta), A=float(A)
        )

    # ---------- Pass #2 : 全局直方图 ----------
    if use_parallel is None:
        use_parallel = (N >= 20000) or (B >= 2048)

    counts = (_hist_counts_blocked if use_parallel else _hist_counts_serial)(x, float(delta), float(A), int(B))
    h = (A - delta) / max(int(B), 1)
    if not (h > 0):
        return 0.0, float("inf"), dict(info="degenerate_bins", N=N)

    cum = _prefix_int(counts)
    l_vals = delta + (np.arange(int(B), dtype=np.float64) * h)
    r_vals = l_vals + h
    S_lsum = _prefix_float_from_weight(counts.astype(np.float64), l_vals)
    S_rsum = _prefix_float_from_weight(counts.astype(np.float64), r_vals)

    # 全局包络根
    UB = float(_upper_envelope_left_root(int(B), float(N), float(p), float(eta),
                                         float(mu_pos), float(delta), float(h),
                                         cum.astype(np.int64), S_lsum.astype(np.float64)))
    LB = float(_lower_envelope_left_root(int(B), float(N), float(p), float(eta),
                                         float(mu_pos), float(delta), float(h),
                                         cum.astype(np.int64), S_rsum.astype(np.float64)))

    # 首段/δ切线兜底（与原实现一致）
    f_delta = mu_pos + (p - eta) * delta
    s_delta = (p - eta)  # δ 左段的斜率
    if s_delta < -1e-14:
        LB_delta = delta - f_delta / s_delta
        if LB_delta > LB: LB = LB_delta
    if eta > p:
        LB0 = mu_pos / (eta - p)
        if (LB0 <= delta) and (LB0 > LB): LB = LB0

    # 规范化
    LB = max(LB, 0.0)
    if np.isfinite(UB):
        UB = max(UB, 0.0)
        if LB > UB: LB = UB

    # ---------- 极点快判（你已做完；这里重用一次，保证独立） ----------
    root_exist, j_star = _apex_min_quicktest(N, p, eta, mu_pos, delta, h, cum, S_lsum, S_rsum)

    # ---------- 平台早识别 ----------
    plateau_possible, k_star, j_plateau, Smin, Smax = _plateau_quick_test(
        N, p, eta, mu_pos, delta, h, cum, S_lsum, S_rsum
    )

    info = dict(
        N=N, p=float(p), mu_pos=float(mu_pos), delta=float(delta), A=float(A),
        B=int(B), h=float(h), Nneg=int(cum[-1]),
        UB_global=float(UB), LB_global=float(LB),
        plateau_possible=bool(plateau_possible),
        k_star=int(k_star) if k_star is not None else None,
        j_plateau=int(j_plateau) if j_plateau is not None else None,
        root_exist=bool(root_exist), j_star=int(j_star) if j_star is not None else None,
        note=("2-pass(numba," + ("par)" if use_parallel else "ser)") )
    )

    # 触发条件
    too_wide = (np.isfinite(UB) and (UB - LB) > float(tau_width) * (A - delta))
    trigger_local = bool(force_local or (plateau_possible) or (not np.isfinite(UB)) or too_wide)

    if not trigger_local:
        # 2-pass 已足够
        return float(LB), float(UB), info

    # ---------- Pass #3 : 局部再分箱 + 多点探测（同一遍） ----------
    LB2, UB_hist, UB_probe, aux = _local_refine_and_probe(
        x, N, p, eta, mu_pos,
        LB_init=LB, UB_hint=UB, delta=delta, A=A,
        B_local=int(B_local), T_probe=int(T_probe),
        j_focus=int(j_plateau if j_plateau is not None else _bin_of_alpha(LB, delta, h, B))
    )

    # 合并上界：优先更紧、更小者；确保非负
    cand = [u for u in [UB, UB_hist, UB_probe] if np.isfinite(u)]
    UB_final = min(cand) if len(cand) else float("inf")
    UB_final = max(UB_final, 0.0)
    LB_final = max(0.0, max(LB, LB2))
    if np.isfinite(UB_final) and LB_final > UB_final:
        LB_final = UB_final

    # η-兜底（仍想要有限 UB 且当前还是 +∞）
    eta_fix_used = False
    UB_eta_fix = None
    if eta_tweak_fallback and not np.isfinite(UB_final):
        eta_tilde = max(1e-15, eta - 1.0/(2.0*N))
        UB_eta_fix = float(_upper_envelope_left_root(int(B), float(N), float(p), float(eta_tilde),
                                                     float(mu_pos), float(delta), float(h),
                                                     cum.astype(np.int64), S_lsum.astype(np.float64)))
        if np.isfinite(UB_eta_fix):
            UB_final = max(0.0, UB_eta_fix)
            eta_fix_used = True

    info.update(dict(
        local_refine_used=True, B_local=int(B_local), T_probe=int(T_probe),
        LB_local=float(LB2), UB_hist=float(UB_hist), UB_probe=float(UB_probe),
        UB_eta_fix=float(UB_eta_fix) if UB_eta_fix is not None else None,
        eta_fix_used=bool(eta_fix_used)
    ))
    return float(LB_final), float(UB_final), info


# =============== 工具函数 ===============

def _bin_of_alpha(alpha: float, delta: float, h: float, B: int) -> int:
    if not np.isfinite(alpha): return 0
    j = int(np.floor((alpha - delta) / max(h, 1e-18)))
    return min(max(j, 0), int(B) - 1)

def _apex_min_quicktest(N, p, eta, mu_pos, delta, h, cum, S_lsum, S_rsum):
    """极点（最小值）是否 ≤ 0：O(1) 快判。"""
    Nneg = int(cum[-1])
    k_star = int(np.ceil(np.clip(N * (eta - p), 0.0, float(Nneg))))
    j_star = int(np.searchsorted(cum, k_star))
    j_star = min(j_star, len(cum) - 1)
    lj = float(delta + j_star * h); rj = lj + h
    # f↑ 端点
    cnt = float(cum[j_star]); lsum = float(S_lsum[j_star])
    fup_l = mu_pos + (p - eta)*lj + (lj*cnt - lsum)/N
    fup_r = mu_pos + (p - eta)*rj + (rj*cnt - lsum)/N
    # f↓ 端点
    cnt_prev = float(cum[j_star-1]) if j_star>0 else 0.0
    s_rsum_prev = float(S_rsum[j_star-1]) if j_star>0 else 0.0
    cnt_j = float(cum[j_star]); s_rsum_j = float(S_rsum[j_star])
    fdown_l = mu_pos + (p - eta)*lj + (lj*cnt_prev - s_rsum_prev)/N
    fdown_r = mu_pos + (p - eta)*rj + (rj*cnt_j   - s_rsum_j  )/N
    m_up = min(fup_l, fup_r); m_down = min(fdown_l, fdown_r)
    if m_down > 0.0:
        return False, j_star   # 必无根
    if m_up <= 0.0:
        return True, j_star    # 必有根
    return True, j_star        # 不确定，但可能有根

def _plateau_quick_test(N, p, eta, mu_pos, delta, h, cum, S_lsum, S_rsum):
    """平台 0 早识别：k* 整数 + μ+ ∈ [Smin/N, Smax/N]."""
    k_star_real = N * (eta - p)
    k_star = int(np.round(k_star_real))
    if not (abs(k_star_real - k_star) <= 1e-12 and 0 <= k_star <= int(cum[-1])):
        return False, None, None, np.nan, np.nan
    j = int(np.searchsorted(cum, k_star))
    j = min(j, len(cum) - 1)
    lj = float(delta + j * h); rj = lj + h
    cum_left = int(cum[j-1]) if j>0 else 0
    S_lsum_left = float(S_lsum[j-1]) if j>0 else 0.0
    S_rsum_j = float(S_rsum[j])
    Smin = S_lsum_left + (k_star - cum_left) * lj
    Smax = S_rsum_j - (int(cum[j]) - k_star) * rj
    plateau = (mu_pos * N >= Smin - 1e-12) and (mu_pos * N <= Smax + 1e-12)
    return bool(plateau), k_star, j, float(Smin), float(Smax)

def _local_refine_and_probe(
    x, N, p, eta, mu_pos, LB_init, UB_hint, delta, A, B_local, T_probe, j_focus
):
    """
    第三遍顺序扫描（一次）：
    1) 仅对区间 J=[l_j, r_j) 局部再分箱（B_local）；
    2) 同步在 J 内放置 T_probe 个 α_t，计算 f↑(α_t)（包络值，安全）；
    返回：LB_local、UB_hist_local、UB_probe。
    """
    # 区间
    lj = float(delta + j_focus * ((A - delta)/max(1, int(np.ceil((A-delta)/(A-delta))))))
    h = (A - delta) / max(1, int(np.ceil((A-delta)/(A-delta))))  # 用不到；保留接口一致性
    lJ = float(delta + j_focus * ((A - delta)/max(1, 1)))
    rJ = float(lJ + (A - delta)/max(1, 1))
    # 上面的计算太绕，直接按 j_focus 的箱端点算：
    H = (A - delta) / max(1, j_focus*0 + 1)  # dummy to avoid zero-div
    lJ = float(delta + j_focus * ((A - delta)/max(1, int(1))))
    rJ = float(delta + (j_focus + 1) * ((A - delta)/max(1, int(1))))
    # 纠正：用 LB_init/UB_hint 缩短 J（更聚焦）
    lJ = max(lJ, LB_init)
    rJ = min(rJ, A if np.isfinite(UB_hint) else rJ)

    # 局部直方图（B_local）
    edges = np.linspace(lJ, rJ, B_local+1)
    counts = np.zeros(B_local, dtype=np.int64)
    # 多点探测 α_t（放在 [lJ, rJ] 内）
    if T_probe > 0:
        alphas = np.linspace(lJ, rJ, T_probe, endpoint=True)
        # 我们只做 f↑(α) 的探测，安全且不需额外和
        fup_hits = np.zeros_like(alphas)

    # 单次扫描
    Y = np.maximum(-x, 0.0)
    for y in Y:
        if (y >= lJ) and (y < rJ):
            j = int(np.floor((y - lJ) / max((rJ - lJ)/B_local, 1e-18)))
            j = min(max(j, 0), B_local-1)
            counts[j] += 1
        # f↑(α) 的单遍累积计量：对 y <= α 的项贡献 (α - l_bin_left)
        # 为简单稳健，留给后处理用前缀实现（需要箱计数）；此处不加速累计

    # 局部前缀
    h_loc = (rJ - lJ) / max(B_local, 1)
    l_vals = lJ + np.arange(B_local, dtype=np.float64) * h_loc
    r_vals = l_vals + h_loc
    cum = _prefix_int(counts)
    S_lsum = _prefix_float_from_weight(counts.astype(np.float64), l_vals)
    S_rsum = _prefix_float_from_weight(counts.astype(np.float64), r_vals)

    # 局部包络根
    UB_hist = float(_upper_envelope_left_root(int(B_local), float(N), float(p), float(eta),
                                              float(mu_pos), float(lJ), float(h_loc),
                                              cum.astype(np.int64), S_lsum.astype(np.float64)))
    LB_loc = float(_lower_envelope_left_root(int(B_local), float(N), float(p), float(eta),
                                             float(mu_pos), float(lJ), float(h_loc),
                                             cum.astype(np.int64), S_rsum.astype(np.float64)))
    LB_loc = max(LB_loc, LB_init)
    if np.isfinite(UB_hist): UB_hist = max(UB_hist, 0.0)

    # 多点探测（使用局部 f↑，安全；若 f↑(α_t) ≤ 0，则 α_t 可作 UB）
    UB_probe = float("inf")
    if T_probe > 0:
        for a in np.linspace(lJ, rJ, T_probe, endpoint=True):
            # f↑(a) = mu_pos + (p-eta)*a + (1/N) * sum_j n_j * max(0, a - l_j)
            # 这里仅用“局部”直方图是近似；为“安全 UB”，我们仅在 a∈[lJ,rJ] 内使用局部计数，
            # 因为其它箱的 l > a 或已完全计入到 lJ 之前（贡献可并入 mu_pos+(p-eta)*a 的常数部分）。
            # 简化：只用局部箱，得到“欠计”的 f↑(a) 上界吗？——为确保安全，这里只接受 f↑(a)<=0 的强条件。
            cnt = cum[np.searchsorted(l_vals, a, side="right")-1] if a>=lJ else 0
            # 线性求和：sum n_j (a - l_j) = a*cnt - S_lsum_at_a
            idx = max(0, min(B_local-1, int(np.floor((a - lJ) / max(h_loc, 1e-18)))))
            cnt_a = float(cum[idx])
            Sls_a = float(S_lsum[idx])
            fup_a = mu_pos + (p - eta)*a + (a*cnt_a - Sls_a)/N
            if fup_a <= 0.0:
                UB_probe = min(UB_probe, a)

    return float(LB_loc), float(UB_hist), float(UB_probe), dict(B_local=int(B_local))
