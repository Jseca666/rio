# src/risk/sri_hist_bounds_numba.py
import numpy as np
try:
    from numba import njit, prange
    _HAVE_NUMBA = True
except Exception:
    _HAVE_NUMBA = False

def f_alpha(x, gamma, alpha):
    eta = 1.0 - gamma
    x = np.asarray(x, np.float64)
    return np.maximum(x + alpha, 0.0).mean() - eta * alpha

if _HAVE_NUMBA:
    import numpy as _np

    @njit(cache=True, fastmath=True)
    def _pass1_stats_numba(x):
        N = x.size; n_pos = 0; sum_pos = 0.0; delta = 1e308; A = 0.0; has_neg = False
        for i in range(N):
            xi = x[i]
            if xi >= 0.0:
                n_pos += 1; sum_pos += xi
            else:
                y = -xi
                if y > 0.0:
                    has_neg = True
                    if y < delta: delta = y
                    if y > A:     A = y
        p = n_pos / N; mu_pos = sum_pos / N
        if not has_neg: delta = 0.0; A = 0.0
        return p, mu_pos, delta, A, has_neg

    @njit(cache=True, fastmath=True)
    def _hist_counts_serial(x, delta, A, B):
        counts = _np.zeros(B, _np.int64); inv_h = B / (A - delta); N = x.size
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

    @njit(parallel=True, cache=True, fastmath=True)
    def _hist_counts_blocked(x, delta, A, B):
        N = x.size; T = min(32, max(1, N))
        counts_local = _np.zeros((T, B), _np.int64); inv_h = B / (A - delta)
        for t in prange(T):
            start = (t * N) // T; end = ((t + 1) * N) // T; loc = counts_local[t]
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
        out = _np.empty_like(arr); s = 0
        for i in range(arr.size): s += arr[i]; out[i] = s
        return out

    @njit(cache=True, fastmath=True)
    def _prefix_float_from_weight(weights, vals):
        out = _np.empty(weights.size, _np.float64); s = 0.0
        for i in range(weights.size): s += weights[i] * vals[i]; out[i] = s
        return out

    @njit(cache=True, fastmath=True)
    def _upper_envelope_left_root(B, N, p, eta, mu_pos, delta, h, cum, S_lsum):
        for j in range(B):
            lj = delta + j * h; rj = lj + h
            cnt = float(cum[j]); lsum = S_lsum[j]
            slope = (p - eta) + (cnt / N)
            val_l = mu_pos + (p - eta)*lj + (lj*cnt - lsum)/N
            val_r = mu_pos + (p - eta)*rj + (rj*cnt - lsum)/N
            if (val_l > 0.0) and (val_r <= 0.0) and (abs(slope) > 1e-18):
                return lj - val_l / slope
        A = delta + B * h
        j = B - 1; cnt = float(cum[j]); lsum = S_lsum[j]
        slope = (p - eta) + (cnt / N)
        val_A = mu_pos + (p - eta)*A + (A*cnt - lsum)/N
        return (A - val_A / slope) if abs(slope) > 1e-18 else A

    @njit(cache=True, fastmath=True)
    def _lower_envelope_left_root(B, N, p, eta, mu_pos, delta, h, cum, S_rsum):
        prev_r = 0.0; prev_cnt = 0.0; prev_sum_r = 0.0
        val_prev = mu_pos + (p - eta)*prev_r + (prev_r*prev_cnt - prev_sum_r)/N
        slope_prev = (p - eta) + (prev_cnt / N)
        for j in range(B):
            rj = delta + (j + 1) * h
            cnt_j = float(cum[j]); sum_rj = S_rsum[j]
            val_rj = mu_pos + (p - eta)*rj + (rj*cnt_j - sum_rj)/N
            if (val_prev > 0.0) and (val_rj <= 0.0) and (abs(slope_prev) > 1e-18):
                return prev_r - val_prev / slope_prev
            prev_r, prev_cnt, prev_sum_r = rj, cnt_j, sum_rj
            val_prev = val_rj; slope_prev = (p - eta) + (prev_cnt / N)
        return (prev_r - val_prev / slope_prev) if abs(slope_prev) > 1e-18 else 0.0

    def sri_bounds_hist_numba(x, gamma, B=256, B_local=0):
        x = _np.asarray(x, _np.float64); N = x.size; eta = 1.0 - gamma
        if N == 0: return 0.0, 0.0, dict(info="empty")
        p, mu_pos, delta, A, has_neg = _pass1_stats_numba(x)
        if not has_neg: return 0.0, 0.0, dict(info="no_negative_tail", N=N, p=float(p), mu_pos=float(mu_pos))
        if eta > p:
            alpha1 = mu_pos / (eta - p)
            if alpha1 <= delta:
                return float(alpha1), float(alpha1), dict(info="alpha1_exact", N=N, p=float(p), mu_pos=float(mu_pos), delta=float(delta), A=float(A))
        B = int(B) if int(B) > 0 else 64
        h = (A - delta) / B if A > delta else 1.0
        if not (h > 0.0): return 0.0, 0.0, dict(info="degenerate_bins", N=N)
        use_parallel = (N >= 20000) or (B >= 2048)
        counts = _hist_counts_blocked(x, delta, A, B) if use_parallel else _hist_counts_serial(x, delta, A, B)
        cum = _prefix_int(counts)
        l_vals = delta + (_np.arange(B, dtype=_np.float64) * h); r_vals = l_vals + h
        S_lsum = _prefix_float_from_weight(counts.astype(_np.float64), l_vals)
        S_rsum = _prefix_float_from_weight(counts.astype(_np.float64), r_vals)
        UB = float(_upper_envelope_left_root(B, float(N), float(p), float(eta), float(mu_pos), float(delta), float(h), cum.astype(_np.int64), S_lsum.astype(_np.float64)))
        LB = float(_lower_envelope_left_root(B, float(N), float(p), float(eta), float(mu_pos), float(delta), float(h), cum.astype(_np.int64), S_rsum.astype(_np.float64)))
        # 兜底防护
        f_delta = mu_pos + (p - eta)*delta; s_delta = (p - eta)
        if s_delta < -1e-14:
            LB_delta = delta - f_delta / s_delta
            if LB_delta > LB: LB = LB_delta
        if eta > p:
            LB0 = mu_pos / (eta - p)
            if (LB0 <= delta) and (LB0 > LB): LB = LB0
        if LB < 0.0: LB = 0.0
        if LB > UB: LB = UB
        info = dict(N=N, p=float(p), mu_pos=float(mu_pos), delta=float(delta), A=float(A), Nneg=int(cum[-1]), h=float(h), B=B, note=("2-pass(numba," + ("par)" if use_parallel else "ser)")))
        return float(LB), float(UB), info

    def numba_warmup(x, gamma, B):
        if not _HAVE_NUMBA: return
        p, mu_pos, delta, A, has_neg = _pass1_stats_numba(x)
        if not has_neg: return
        _ = _hist_counts_serial(x, delta, A, int(B))
        _ = _hist_counts_blocked(x, delta, A, int(B))
        dummy = _np.zeros(int(B), _np.int64)
        _ = _prefix_int(dummy)
        l_vals = delta + (_np.arange(int(B), dtype=_np.float64) * ((A - delta)/max(int(B),1))); r_vals = l_vals + ((A - delta)/max(int(B),1))
        _ = _prefix_float_from_weight(dummy.astype(_np.float64), l_vals)
        _ = _prefix_float_from_weight(dummy.astype(_np.float64), r_vals)
        h = (A - delta)/max(int(B),1) if (A > delta) else 1.0
        cum = _prefix_int(dummy)
        S_lsum = _prefix_float_from_weight(dummy.astype(_np.float64), l_vals)
        S_rsum = _prefix_float_from_weight(dummy.astype(_np.float64), r_vals)
        _ = _upper_envelope_left_root(int(B), float(x.size), float(p), float(1.0 - gamma), float(mu_pos), float(delta), float(h), cum.astype(_np.int64), S_lsum.astype(_np.float64))
        _ = _lower_envelope_left_root(int(B), float(x.size), float(p), float(1.0 - gamma), float(mu_pos), float(delta), float(h), cum.astype(_np.int64), S_rsum.astype(_np.float64))
else:
    def sri_bounds_hist_numba(x, gamma, B=256, B_local=0):
        raise RuntimeError("Numba not available.")
    def numba_warmup(x, gamma, B):
        return
