# src/risk/sri_hist_bounds_numba.py
import numpy as np
import time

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
    import numpy as np
    from numba import njit


    # --- Numba 核心：只做数值计算，不创建 dict（nopython 友好） ---
    @njit(cache=True)
    def _tighten_bounds_by_plateau_core(
            LB, UB,
            eta, p, N,
            delta, h, B,
            cum, S_lsum, S_rsum,
            mu_pos,
            atol, rtol
    ):
        # 返回字段说明：
        # new_LB, new_UB, plateau_flag(0/1), action_code(0:skip,1:uncertain,2:UB<=rj,3:LB>=Lright),
        # k_star, j_star, lj, rj, A, S_k_min, S_k_max, muN
        new_LB = float(LB)
        new_UB = float(UB)

        if B <= 0 or cum.size == 0:
            return (new_LB, new_UB, 0, 0, -1, -1, 0.0, 0.0, 0.0, 0.0, 0.0, float(mu_pos) * float(N))

        Nneg = int(cum[cum.size - 1])
        if Nneg <= 1:
            return (new_LB, new_UB, 0, 0, -1, -1, 0.0, 0.0, 0.0, 0.0, 0.0, float(mu_pos) * float(N))

        # k* = N*(eta - p)
        k_raw = float(N) * (float(eta) - float(p))
        # 取整的稳健性
        k_star = int(np.rint(k_raw))
        tol_k = atol * (1.0 if N < 1 else float(N))
        if not (abs(k_raw - k_star) <= tol_k and 1 <= k_star <= (Nneg - 1)):
            return (new_LB, new_UB, 0, 0, k_star, -1, 0.0, 0.0, 0.0, 0.0, 0.0, float(mu_pos) * float(N))

        # 找含第 k* 个负尾的箱
        j_star = int(np.searchsorted(cum, k_star))
        if j_star >= B:
            j_star = B - 1

        C_prev = float(cum[j_star - 1]) if j_star > 0 else 0.0
        lj = float(delta + j_star * h)
        rj = float(lj + h)
        A = float(delta + B * h)

        # 前缀和（到 j*-1）
        S_l_pref = float(S_lsum[j_star - 1]) if (j_star > 0 and S_lsum.size > 0) else 0.0
        S_r_pref = float(S_rsum[j_star - 1]) if (j_star > 0 and S_rsum.size > 0) else 0.0

        rem = float(k_star) - C_prev
        if rem < 0.0:
            rem = 0.0
        # 前 k* 小和的上下界
        S_k_min = S_l_pref + rem * lj
        S_k_max = S_r_pref + rem * rj

        muN = float(mu_pos) * float(N)
        scale = 1.0 + abs(muN) + abs(S_k_min) + abs(S_k_max)
        tol_sum = atol * scale + rtol * scale

        # 判定并收紧
        # action_code: 0=skip(不可能), 1=uncertain(可能但不能判符号), 2=UB<=rj, 3=LB>=L_right
        plateau_flag = 1
        action_code = 1  # 默认不收紧

        if muN < S_k_min - tol_sum:
            # c_k < 0 ⇒ 根在平台左侧 ⇒ α* ≤ Y_(k) ≤ rj
            if rj < 0.0:
                rj_clip = 0.0
            else:
                rj_clip = rj if rj <= A else A
            if rj_clip < new_UB:
                new_UB = rj_clip
            action_code = 2
        elif muN > S_k_max + tol_sum:
            # c_k > 0 ⇒ 根在平台右侧 ⇒ α* ≥ Y_(k+1) ≥ L_right
            # L_right: 同箱取 lj；若 k*==cum[j*]，则右端是下一箱左端
            cum_j = int(cum[j_star])
            if k_star < cum_j:
                L_right = lj
            else:
                next_l = float(delta + (j_star + 1) * h)
                if next_l > A:
                    next_l = A
                L_right = next_l
            if L_right < 0.0:
                L_right = 0.0
            if L_right > new_LB:
                new_LB = L_right
            action_code = 3
        else:
            # 可能平台，但 c_k 符号不确定，先不动
            action_code = 1

        return (new_LB, new_UB, plateau_flag, action_code, k_star, j_star,
                lj, rj, A, S_k_min, S_k_max, muN)


    # --- Python 包装：把核心结果转成人类友好的 info 字典 ---
    def tighten_bounds_by_plateau_numba(
            LB, UB,
            *, eta, p, N,
            delta, h, B,
            cum, S_lsum, S_rsum,
            mu_pos,
            atol=1e-12, rtol=1e-12
    ):
        (new_LB, new_UB, plateau_flag, action_code, k_star, j_star,
         lj, rj, A, S_k_min, S_k_max, muN) = _tighten_bounds_by_plateau_core(
            float(LB), float(UB),
            float(eta), float(p), int(N),
            float(delta), float(h), int(B),
            np.asarray(cum), np.asarray(S_lsum), np.asarray(S_rsum),
            float(mu_pos),
            float(atol), float(rtol)
        )

        action_map = {0: "skip", 1: "uncertain_ck (no tighten)", 2: "ck<0 => UB<=rj", 3: "ck>0 => LB>=L_right"}
        info = dict(
            plateau_possible=bool(plateau_flag == 1),
            action=action_map.get(int(action_code), "skip"),
            k_star=(int(k_star) if k_star >= 0 else None),
            j_star=(int(j_star) if j_star >= 0 else None),
            lj=float(lj), rj=float(rj), A=float(A),
            S_k_min=float(S_k_min), S_k_max=float(S_k_max), muN=float(muN),
            LB_before=float(LB), UB_before=float(UB),
            LB_after=float(new_LB), UB_after=float(new_UB),
        )
        return float(new_LB), float(new_UB), info


    @njit(cache=True, fastmath=True)
    def _pass1_stats_numba(x):
        N = x.size; n_pos = 0; sum_pos = 0.0; delta = 1e308; A = 0.0; has_neg = False
        sum_neg_y = 0.0  # 新增：负尾的 y=(-x)^+ 之和
        for i in range(N):
            xi = x[i]
            if xi >= 0.0:
                n_pos += 1; sum_pos += xi
            else:
                y = -xi
                if y > 0.0:
                    has_neg = True
                    sum_neg_y += y  # 新增：累计负尾和
                    if y < delta: delta = y
                    if y > A:     A = y
        p = n_pos / N; mu_pos = sum_pos / N
        mu = (sum_pos - sum_neg_y) / N  # 新增：x 的均值 = 正和 - 负尾和
        if not has_neg: delta = 0.0; A = 0.0
        return p, mu_pos,mu, delta, A, has_neg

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
            if val_l <= 0.0:
                return lj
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
            if val_prev <= 0.0:
                return prev_r
            if (val_prev > 0.0) and (val_rj <= 0.0) and (abs(slope_prev) > 1e-18):
                return prev_r - val_prev / slope_prev

            prev_r, prev_cnt, prev_sum_r = rj, cnt_j, sum_rj
            val_prev = val_rj; slope_prev = (p - eta) + (prev_cnt / N)
        return (prev_r - val_prev / slope_prev) if abs(slope_prev) > 1e-18 else 0.0

    def sri_bounds_hist_numba(x, gamma, B=256, B_local=0):
        x = _np.asarray(x, _np.float64); N = x.size; eta = 1.0 - gamma
        if N == 0: return 0.0, 0.0, dict(info="empty")
        t0 = time.perf_counter()
        p, mu_pos, mu, delta, A, has_neg = _pass1_stats_numba(x)
        t1 = time.perf_counter()
        if not has_neg: return 0.0, 0.0, dict(info="no_negative_tail", N=N, p=float(p), mu_pos=float(mu_pos))
        # === 早判分支：不建直方图就能决定的三种情况 ===
        f0 = mu_pos  # f(0) = E[(x)^+] = mu_pos
        if f0 <= 0.0:
            return 0.0, 0.0, dict(info="root_at_zero", N=N, p=float(p), mu=float(mu), mu_pos=float(mu_pos), A=float(A))

        fA = mu + (1.0 - eta) * A  # α>=A 时 f(α)=μ+(1-η)α
        if fA > 0.0:
            # 右侧是递增直线，A 点已为正 ⇒ 无有限根
            return float("inf"), float("inf"), dict(
                info="no_finite_root_by_fA>0", N=N, p=float(p),
                mu=float(mu), mu_pos=float(mu_pos), A=float(A), fA=float(fA)
            )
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
        t2 = time.perf_counter()
        UB = float(_upper_envelope_left_root(B, float(N), float(p), float(eta), float(mu_pos), float(delta), float(h), cum.astype(_np.int64), S_lsum.astype(_np.float64)))
        LB = float(_lower_envelope_left_root(B, float(N), float(p), float(eta), float(mu_pos), float(delta), float(h), cum.astype(_np.int64), S_rsum.astype(_np.float64)))
        t3 = time.perf_counter()
        # 兜底防护
        f_delta = mu_pos + (p - eta)*delta; s_delta = (p - eta)
        # 在已有的 cum, S_lsum, S_rsum, l_vals, r_vals, h 等都算好之后插入：
        Nneg = int(cum[-1])
        k_star = int(_np.ceil(max(0.0, min(float(Nneg), N * (eta - p)))))  # 夹到 [0, Nneg]
        j_star = int(_np.searchsorted(cum, k_star))  # 第一个 cum[j] >= k_star
        if j_star >= B: j_star = B - 1

        # 端点
        lj = float(delta + j_star * h)
        rj = float(lj + h)

        # f_up 在端点（复用与 _upper_envelope_left_root 相同的公式）
        cnt = float(cum[j_star]);
        lsum = float(S_lsum[j_star])
        fup_l = mu_pos + (p - eta) * lj + (lj * cnt - lsum) / N
        fup_r = mu_pos + (p - eta) * rj + (rj * cnt - lsum) / N

        # f_down 在端点（复用与 _lower_envelope_left_root 相同的公式）
        cnt_prev = float(cum[j_star - 1]) if j_star > 0 else 0.0
        s_rsum_prev = float(S_rsum[j_star - 1]) if j_star > 0 else 0.0
        cnt_j = float(cum[j_star]);
        s_rsum_j = float(S_rsum[j_star])
        fdown_l = mu_pos + (p - eta) * lj + (lj * cnt_prev - s_rsum_prev) / N
        fdown_r = mu_pos + (p - eta) * rj + (rj * cnt_j - s_rsum_j) / N

        m_up = min(fup_l, fup_r)
        m_down = min(fdown_l, fdown_r)

        # === 极点界判定 ===
        if m_down > 0.0:
            # 必无根
            LB = 0.0
            UB = float("inf")
            info = dict(
                N=N, p=float(p), mu_pos=float(mu_pos),
                delta=float(delta), A=float(A),
                Nneg=int(cum[-1]), h=float(h), B=B,
                note=("2-pass(numba," + ("par)" if use_parallel else "ser)")),
                reason="no_root_by_vertex_bound"
            )
            return float(LB), float(UB), info


        # 继续你原有的 UB/LB 求解流程 ...

        if s_delta < -1e-14:
            LB_delta = delta - f_delta / s_delta
            if LB_delta > LB: LB = LB_delta
        if eta > p:
            LB0 = mu_pos / (eta - p)
            if (LB0 <= delta) and (LB0 > LB): LB = LB0

        #处理平台为0情况
        # === plateau tighten (numba) —— 放在归一化之前 ===
        t3p = time.perf_counter()
        LB, UB, info_plat = tighten_bounds_by_plateau_numba(
            LB, UB,
            eta=eta, p=p, N=N,
            delta=delta, h=h, B=B,
            cum=cum, S_lsum=S_lsum, S_rsum=S_rsum,
            mu_pos=mu_pos,
            atol=1e-12, rtol=1e-12
        )
        t4 = time.perf_counter()  # 平台收紧 结束
        # --- normalize interval ---
        # clamp to domain
        LB = max(LB, 0.0)
        if _np.isfinite(UB):
            UB = max(UB, 0.0)
            if LB > UB:
                LB = UB
        else:
            # UB is +inf: nothing else to do
            pass

        # === 最终 info（含计时 + 平台诊断）===
        info = dict(
                N=N, p=float(p), mu_pos=float(mu_pos),
                delta=float(delta), A=float(A),
                Nneg=int(cum[-1]), h=float(h), B=B,
                note=("2-pass(numba," + ("par)" if use_parallel else "ser)")),
                t_pass1_ms=(t1 - t0) * 1e3,
                t_hist_ms=(t2 - t1) * 1e3,
                t_env_ms=(t3 - t2) * 1e3,
                t_plateau_ms=(t4 - t3p) * 1e3,
                t_total_ms=(t4 - t0) * 1e3,
            )
        for k, v in info_plat.items():
            info[f"plateau.{k}"] = v
        return float(LB), float(UB), info


    def numba_warmup(x, gamma, B):
        """
        预热所有 numba 核：pass1 / 直方图(串+并) / 前缀 / 包络两根 / 平台收紧核。
        注意：
          - 请传入与正式运行一致的 dtype（float64）与 B（若运行时是 auto，可选 256）
          - x 若不含负值，这里会拼接少量负样本确保编译到负尾路径
        """
        if not _HAVE_NUMBA:
            return

        # —— 保证 warmup 数据既有正也有负（避免 pass1 的 no_negative_tail 提前返回）——
        x = _np.asarray(x, _np.float64)
        if x.size == 0 or not _np.any(x < 0.0) or not _np.any(x > 0.0):
            x = _np.concatenate([x, _np.array([-3.0, -0.8, -0.1, 0.2, 1.5, 4.0], dtype=_np.float64)], axis=0)

        N = int(x.size)
        eta = 1.0 - float(gamma)
        B = int(B) if int(B) > 0 else 256

        # —— Pass1 —— #
        p, mu_pos,mu, delta, A, has_neg = _pass1_stats_numba(x)

        # 若极端退化（A==delta），造个最小宽度，确保后续核能编译
        if not _np.isfinite(A) or not _np.isfinite(delta) or (A <= delta):
            A = delta + 1.0

        # —— 直方图（串 + 并） —— #
        _ = _hist_counts_serial(x, delta, A, B)
        _ = _hist_counts_blocked(x, delta, A, B)

        # —— 前缀与权重前缀 —— #
        dummy = _np.zeros(B, _np.int64)
        _ = _prefix_int(dummy)
        h = (A - delta) / max(B, 1)
        l_vals = delta + (_np.arange(B, dtype=_np.float64) * h)
        r_vals = l_vals + h
        _ = _prefix_float_from_weight(dummy.astype(_np.float64), l_vals)
        _ = _prefix_float_from_weight(dummy.astype(_np.float64), r_vals)

        # —— 包络根（上/下） —— #
        cum = _prefix_int(dummy)
        S_lsum = _prefix_float_from_weight(dummy.astype(_np.float64), l_vals)
        S_rsum = _prefix_float_from_weight(dummy.astype(_np.float64), r_vals)
        _ = _upper_envelope_left_root(B, float(N), float(p), eta, float(mu_pos), float(delta), float(h),
                                      cum.astype(_np.int64), S_lsum.astype(_np.float64))
        _ = _lower_envelope_left_root(B, float(N), float(p), eta, float(mu_pos), float(delta), float(h),
                                      cum.astype(_np.int64), S_rsum.astype(_np.float64))

        # —— 平台收紧 numba 核（若已集成） —— #
        try:
            _ = _tighten_bounds_by_plateau_core(
                0.0, A,  # LB, UB（随便给个可行区间）
                eta, float(p), int(N),
                float(delta), float(h), int(B),
                cum.astype(_np.int64),
                S_lsum.astype(_np.float64),
                S_rsum.astype(_np.float64),
                float(mu_pos),
                1e-12, 1e-12
            )
        except NameError:
            # 如果你还没把平台核集成，这里忽略
            pass

else:
    def sri_bounds_hist_numba(x, gamma, B=256, B_local=0):
        raise RuntimeError("Numba not available.")
    def numba_warmup(x, gamma, B):
        return
