# -*- coding: utf-8 -*-
"""
测试直方图两扫（Numba）上下界的有效性：
- 可选：先合成一批“Case III（η>p，f(δ)>0，f'(δ+)<0）”样本（多数存在根，也混入一部分无根）
- 对每个 npz（要求含 x 和可选 meta.eta），计算：
  1) Bounds: LB/UB（backend='hist_numba'）
  2) Exact: 纯扫描二分的真值 alpha_true（不夹持）
  3) Clamped: 用 [LB,UB] 夹持后的精确值 alpha_clamped（验证夹持加速）
- 记录：UB 是否有限、覆盖率、区间宽度/相对宽度、三段耗时与加速比
- 输出：明细 csv + 汇总 csv
"""
import argparse, time
from pathlib import Path
import json
import numpy as np
import pandas as pd

# ---- 项目内接口（保持与你当前工程一致）----
from src.api.risk_api import sri_eval_bounds, sri_eval_exact_clamped

def f_alpha(x, eta, alpha):
    """SRI: f(α)=E[(x+α)^+] - η·α ；alpha 非有限时直接返回 +inf/-inf"""
    if not np.isfinite(alpha):
        # SRI 场景下 η∈(0,1)，当 alpha=+inf 时 f(α)→ +inf；-inf 不会出现，这里一并保护
        return float("inf") if alpha > 0 else float("-inf")
    x = np.asarray(x, dtype=float)
    v = np.maximum(0.0, x + alpha).mean()
    return float(v - eta * alpha)

# ------------------------ 合成 Case III 样本工具 ------------------------
def _caseIII_make_one(
    N: int, eta: float, rng: np.random.Generator,
    target_mode: str = "any",
    p_range=(0.05, 0.18), delta_range=(1.0, 3.0),
    A_range=(6.0, 18.0), pi_delta_max_margin=0.02,
    mpos_margin_range=(0.2, 1.0), jitter_pos=0.08,
    # 下面三项是新增的“有根/δ点裕度”参数（可按需调大调小）
    margin_A: float = 0.5,      # 让 f(A') = -margin_A  ≤ 0，确保“有根”
    margin_delta: float = 0.3,  # 让 f(δ') = +margin_delta > 0，确保 Case-III 第二条
    tol: float = 1e-12
):
    """
    生成一个满足 Case III 的样本；返回 (x, meta, cat)
    cat ∈ {"inside_root","right_root","no_root"}:
      - inside_root: α* ∈ (0, A]
      - right_root : α* > A   （在一致口径下几乎不会出现）
      - no_root    : α* 不存在（f(α)>0 对所有 α≥0）
    """
    # ---- 1) 随机参数（确保 η>p，且 π_δ < η-p）----
    p = rng.uniform(*p_range)
    p = min(p, eta - 0.01)  # η>p
    delta = rng.uniform(*delta_range)
    A = rng.uniform(*A_range)

    # 平台质量 π_δ 取 < η-p，预留 margin
    pi_delta = rng.uniform(0.005, max(0.006, (eta - p) - pi_delta_max_margin))

    # 正部期望：需满足 f(δ)>0 ⇒ μ+ > (η-p)δ；先取一个略高于阈值的 m_pos
    # 近似 μ+ ≈ p * m_pos（负部对 μ+ 无贡献）
    mpos_min = ((eta - p) * delta) / max(p, 1e-12)
    m_pos = mpos_min + rng.uniform(*mpos_margin_range)

    # ---- 2) 造样本向量 ----
    n_pos = max(1, int(round(p * N)))
    n_neg = N - n_pos
    if n_neg <= 1:
        n_pos = N - 2
        n_neg = 2

    # 正样本：轻抖动
    x_pos = np.full(n_pos, m_pos, dtype=np.float64)
    if jitter_pos > 0:
        x_pos *= rng.lognormal(mean=0.0, sigma=jitter_pos, size=n_pos)

    # 负尾：π_δ 放在 y=δ，余下均匀抽到 (δ, A]
    n_delta = min(int(round(pi_delta * N)), max(0, n_neg - 1))
    y_delta = np.full(n_delta, delta, dtype=np.float64)
    y_rest = rng.uniform(low=delta*(1+1e-6), high=A, size=(n_neg - n_delta))
    y = np.concatenate([y_delta, y_rest]).astype(np.float64)  # y = -x_neg > 0
    x_neg = -y

    # ---- 3) 先验统计量 ----
    x = np.concatenate([x_pos, x_neg]); rng.shuffle(x)
    mu_plus = float(np.where(x >= 0.0, x, 0.0).sum()/x.size)
    mu = float(np.mean(x))
    p_hat = float(np.mean(x >= 0.0))
    y_all = -x[x < 0.0]
    delta_hat = float(np.min(y_all)) if y_all.size else np.inf
    A_hat = float(np.max(y_all)) if y_all.size else 0.0
    pi_delta_hat = float(np.mean(np.isclose(y_all, delta_hat, rtol=0, atol=1e-12*(1+abs(delta_hat)+np.mean(np.abs(x))))))

    # ---- 4) 结构化“拉负尾/抬正部”，把 Case-III 三条做成硬约束 ----
    # 4.1 右端必须“可行”：f(A') = μ + (1-η)A' ≤ -margin_A
    fA = mu + (1.0 - eta) * A_hat
    if fA > -margin_A:
        # 对 y 整体加 c：A' = A + c,  μ' = μ - (1-p)c
        # f(A') = f(A) + c·(p-η)；Case III 下 (p-η)<0，取 c>0 即可降低 f(A')
        need = (fA + margin_A) / max((eta - p_hat), 1e-12)  # c ≥ need
        c = max(0.0, need)
        y = y + c
        x_neg = -y
        A_hat = A_hat + c
        delta_hat = delta_hat + c
        mu = float((x_pos.sum() + x_neg.sum()) / N)  # 负部更负 ⇒ μ 下降
        fA = mu + (1.0 - eta) * A_hat

    # 4.2 δ 处必须“正”：f(δ') = μ+ + (p-η)δ' ≥ +margin_delta
    fdelta = mu_plus + (p_hat - eta) * delta_hat
    if fdelta < margin_delta:
        # 只抬正样本：x_pos += d ⇒ μ+ ↑ p·d
        need = (margin_delta - fdelta) / max(p_hat, 1e-12)
        d = max(0.0, need)
        x_pos = x_pos + d
        mu_plus = float((x_pos[x_pos >= 0.0].sum()) / N)
        mu = float((x_pos.sum() + x_neg.sum()) / N)
        # f(A) 也会随 μ 变化，略微变大，但之前给了 margin_A 兜底
        fA = mu + (1.0 - eta) * A_hat

    # 4.3 再核验导数与 η>p：f'(δ+)=p+π_δ−η<0（p、π_δ 不随平移改变）
    cond1 = (eta > p_hat)
    cond3 = (p_hat + pi_delta_hat - eta < -1e-12)

    # 4.4 组回 x
    x = np.concatenate([x_pos, x_neg]); rng.shuffle(x)

    # ---- 5) Case III 判定 + 分类 ----
    # f(δ)>0（带裕度）、η>p、f'(δ+)<0
    cond2 = (mu_plus + (p_hat - eta) * delta_hat > 0.0)
    if not (cond1 and cond2 and cond3):
        return None, None, None

    # 真值（你的工程精确解接口）
    alpha_true = float(sri_eval_exact_clamped(x, eta, 1e-10, clamp=None))

    # 分类（在一致口径下，right_root 基本不会出现）
    cat = "no_root"
    if np.isfinite(alpha_true) and alpha_true > 0.0:
        cat = "inside_root" if (alpha_true <= A_hat + 1e-12) else "right_root"

    meta = {
        "eta": float(eta), "p": float(p_hat), "delta": float(delta_hat),
        "A": float(A_hat), "pi_delta": float(pi_delta_hat), "mu_plus": float(mu_plus),
        "mu": float(mu), "cat": cat
    }
    return x.astype(np.float64), meta, cat

def synth_caseIII_npz_batch(out_dir: Path, N: int, eta: float, cases: int,
                            mix_inside=0.6, mix_right=0.3, mix_noroot=0.1,
                            seed: int = 42):
    """
    生成一批 Case III 样本到 out_dir；尽量满足三类目标占比（允许轻微偏差）
    """
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    target_counts = {
        "inside_root": int(round(cases * mix_inside)),
        "right_root":  int(round(cases * mix_right)),
        "no_root":     cases  # 其余自动补齐
    }
    got = {"inside_root": 0, "right_root": 0, "no_root": 0}
    attempts = 0
    max_attempts = cases * 200

    while sum(got.values()) < cases and attempts < max_attempts:
        attempts += 1
        # 动态偏好：优先生成尚未满足配额的类别
        if got["inside_root"] < target_counts["inside_root"]:
            pref = "inside"
        elif got["right_root"] < target_counts["right_root"]:
            pref = "right"
        else:
            pref = "any"

        x, meta, cat = _caseIII_make_one(
            N=N, eta=eta, rng=rng,
            target_mode=pref,
            p_range=(0.05, max(0.06, eta - 0.02)),
            delta_range=(1.0, 3.0),
            A_range=(8.0, 20.0),         # 适度放大范围，混合出 right_root/inside_root
            pi_delta_max_margin=0.01,
            mpos_margin_range=(0.3, 1.2),
            jitter_pos=0.10
        )
        if x is None:
            continue
        # 录入
        idx = sum(got.values())
        fn = out_dir / f"caseIII_N{N}_eta{eta:.2f}_{idx:03d}.npz"
        np.savez_compressed(fn, x=x, meta=json.dumps(meta))
        got[cat] += 1

    return got, attempts

# ------------------------ 评测主逻辑 ------------------------

def eval_one(npz_path: Path, eta_arg: float, tol: float, hist_cfg: dict):
    data = np.load(npz_path, allow_pickle=True)
    x = np.asarray(data["x"], dtype=float)
    meta = json.loads(str(data["meta"].item())) if "meta" in data else {}
    eta = float(meta.get("eta", eta_arg))


    # 1) Bounds（内部计时优先，外部计时兜底）
    t0 = time.perf_counter()
    B = sri_eval_bounds(x, eta, tol, backend="hist_numba", hist=hist_cfg)
    t_bounds_ext = time.perf_counter() - t0
    t_bounds = float(getattr(B, "info", {}).get("t_total_ms", np.nan))/1000.0
    if not np.isfinite(t_bounds):
        t_bounds = float(t_bounds_ext)

    # 2) 纯二分真值（不夹持）
    t0 = time.perf_counter()
    res_true = sri_eval_exact_clamped(x, eta, tol, clamp=None)
    t_exact_ext = time.perf_counter() - t0
    alpha_true = float(res_true)
    t_exact = float(getattr(res_true, "info", {}).get("t_exact_ms", np.nan))/1000.0
    if not np.isfinite(t_exact):
        t_exact = float(t_exact_ext)

    # 3) 夹持二分（验证加速）
    t0 = time.perf_counter()
    res_clamped = sri_eval_exact_clamped(x, eta, tol, clamp=B)
    t_clamped_ext = time.perf_counter() - t0
    alpha_clamped = float(res_clamped)
    t_clamped = float(getattr(res_clamped, "info", {}).get("t_exact_ms", np.nan))/1000.0
    if not np.isfinite(t_clamped):
        t_clamped = float(t_clamped_ext)

    # 诊断与指标
    ub_finite = np.isfinite(B.ub)
    lb_finite = np.isfinite(B.lb)

    # 尺度化容差用于覆盖判决（避免假阴性）
    scale_cov = 1.0 + abs(alpha_true) + float(np.mean(np.abs(x))) + float(getattr(B, "info", {}).get("A", 0.0) or 0.0)
    tol_cov = 1e-12 * scale_cov
    covered = int(lb_finite and ub_finite and (B.lb - tol_cov <= alpha_true <= B.ub + tol_cov))

    gap = (B.ub - B.lb) if (lb_finite and ub_finite) else np.inf
    scale = 1.0 + abs(alpha_true) + float(np.mean(np.abs(x)))
    gap_rel = float(gap / scale) if np.isfinite(gap) else np.inf

    f_lb = f_alpha(x, eta, B.lb) if lb_finite else np.nan
    f_ub = f_alpha(x, eta, B.ub) if ub_finite else np.nan
    f_true = f_alpha(x, eta, alpha_true)

    # 平台诊断（若后端提供）
    pinf = getattr(B, "info", {})
    p_hat = float(pinf.get("p", np.nan))
    delta = float(pinf.get("delta", np.nan))
    A_hat = float(pinf.get("A", np.nan))
    if not np.isfinite(A_hat):  # 兜底：从样本现算 A
        neg = -x[x < 0.0]
        A_hat = float(neg.max()) if neg.size else 0.0
    mu_pos = float(pinf.get("mu_pos", np.nan))
    mu = float(np.mean(x))

    f0 = mu_pos
    fdelta = mu_pos + (p_hat - eta) * delta
    fA = mu + (1.0 - eta) * A_hat

    # 失败/薄弱标签
    tags = []
    if np.isfinite(A_hat):
        if fA <= tol_cov and not np.isfinite(B.ub):
            tags.append("UB_INF_RIGHT")      # 右侧应有根却没给出有限UB
        if fA > tol_cov and not np.isfinite(B.ub):
            tags.append("UB_INF_LEFT_OK")    # 合理：右侧无根
    if not ((B.lb - tol_cov) <= alpha_true <= ((B.ub if np.isfinite(B.ub) else np.inf) + tol_cov)):
        tags.append("NOT_COVERED")
    if np.isfinite(B.lb) and np.isfinite(B.ub):
        if ((B.ub - B.lb) / (1.0 + abs(alpha_true) + float(np.mean(np.abs(x))))) > 1e-2:
            tags.append("GAP_WIDE")
    plat_action = str(pinf.get("plateau.action", ""))
    if "uncertain" in plat_action:
        tags.append("PLAT_UNCERTAIN")
    reason = str(pinf.get("reason", ""))
    if reason == "no_root_by_vertex_bound":
        tags.append("NO_ROOT_BY_VERTEX")

    cat = meta.get("cat", "")
    return {
        "file": npz_path.name,
        "N": int(x.size),
        "eta": eta,
        "lb": float(B.lb),
        "ub": float(B.ub) if ub_finite else np.inf,
        "ub_finite": int(ub_finite),
        "A": float(A_hat),
        "alpha_true": float(alpha_true),
        "alpha_clamped": float(alpha_clamped),
        "covered": int(covered),
        "gap": float(gap),
        "gap_rel": float(gap_rel),
        "f_lb": float(f_lb) if np.isfinite(f_lb) else np.nan,
        "f_ub": float(f_ub) if np.isfinite(f_ub) else np.nan,

        "f_true": float(f_true),
        "f0": float(f0),
        "fdelta": float(fdelta),
        "fA": float(fA),
        "case_guess": (
            "I" if f0 <= tol_cov else ("II" if (eta > p_hat and (mu_pos / max(eta - p_hat, 1e-18)) <= delta) else "III")),
        "fail_tags": "|".join(tags),
        "cat": cat,  # 合成时的真类别（inside/right/no_root），真实数据则为空
        # —— 计时（内部优先）——
        "t_bounds": float(t_bounds),
        "t_exact": float(t_exact),
        "t_clamped": float(t_clamped),
        "t_pass1_ms": float(pinf.get("t_pass1_ms", np.nan)),
        "t_hist_ms": float(pinf.get("t_hist_ms", np.nan)),
        "t_env_ms": float(pinf.get("t_env_ms", np.nan)),
        "t_plateau_ms": float(pinf.get("t_plateau_ms", np.nan)),
        # —— 其他诊断（有则记）——
        "plateau_possible": int(bool(pinf.get("plateau.plateau_possible", False))),
        "plateau_action": str(pinf.get("plateau.action", "")),
        "k_star": pinf.get("plateau.k_star", np.nan),
        "j_star": pinf.get("plateau.j_star", np.nan),
        # 速度对比：夹持 vs 原始
        "speedup_vs_exact": float(t_exact / max(t_clamped, 1e-12)),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz_dir", type=str, default=r"D:\PycharmProjects\vrp-sri-repro\results\failures_npz",
                    help="包含若干 *.npz，须有数组 x，meta 可含 eta；若留空且提供 --synth_cases，将自动生成")
    ap.add_argument("--out", type=str, default="results/hist_vs_bisect.csv")
    ap.add_argument("--eta", type=float, default=0.2,
                    help="若样本未提供 meta.eta，则用此 eta（=1-γ）")
    ap.add_argument("--tol", type=float, default=1e-8)
    # 直方图后端设置
    ap.add_argument("--B", type=str, default="50", help="箱数：auto 或 整数（建议 32/64/128）")
    ap.add_argument("--B_local", type=int, default=0, help="局部再分箱，0 关闭；如 32/64")
    ap.add_argument("--warmup", action="store_true", help="首轮预热 numba JIT")
    # 合成 Case III 批量配置
    ap.add_argument("--synth_cases", type=int, default=0, help=">0 则自动生成该数量的 Case III 样本并评测")
    ap.add_argument("--synth_N", type=int, default=64)
    ap.add_argument("--synth_mix_inside", type=float, default=0.6)
    ap.add_argument("--synth_mix_right", type=float, default=0.3)
    ap.add_argument("--synth_mix_noroot", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    # 若需要，先生成一批 Case III 样本到一个临时目录
    if args.synth_cases > 0:
        out_dir = Path(args.out).parent / f"synth_caseIII_eta{args.eta:.2f}_N{args.synth_N}"
        got, attempts = synth_caseIII_npz_batch(
            out_dir=out_dir, N=args.synth_N, eta=args.eta, cases=args.synth_cases,
            mix_inside=args.synth_mix_inside, mix_right=args.synth_mix_right, mix_noroot=args.synth_mix_noroot,
            seed=args.seed
        )
        print(f"[synth] wrote {sum(got.values())}/{args.synth_cases} cases to: {out_dir} (attempts={attempts})")
        print(f"[synth] class counts: {got}")
        npz_dir = out_dir
    else:
        npz_dir = Path(args.npz_dir)

    files = sorted(Path(npz_dir).glob("*.npz"))
    if not files:
        raise SystemExit(f"No *.npz found in: {npz_dir}")

    # hist 后端参数
    hist_cfg = {
        "B": (args.B if args.B != "auto" else "auto"),
        "B_local": int(args.B_local),
        "warmup": bool(args.warmup),
    }

    rows = []
    for p in files:
        rows.append(eval_one(p, args.eta, args.tol, hist_cfg))

    df = pd.DataFrame(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    # 汇总
    summ = {
        "cases": len(df),
        "N_median": float(df["N"].median()),
        "ub_finite_ratio": float(df["ub_finite"].mean()),
        "cover_rate": float(df["covered"].mean()),
        "gap_rel_p50": float(df["gap_rel"].replace(np.inf, np.nan).median()),
        "gap_rel_p90": float(df["gap_rel"].replace(np.inf, np.nan).quantile(0.9)),
        "t_bounds_avg_ms": 1000.0 * float(df["t_bounds"].mean()),
        "t_exact_avg_ms": 1000.0 * float(df["t_exact"].mean()),
        "t_clamped_avg_ms": 1000.0 * float(df["t_clamped"].mean()),
        "speedup_vs_exact_avg": float((df["t_exact"]/df["t_clamped"].clip(lower=1e-12)).mean()),
        # 类别占比（若是合成数据）
        "cat_inside_ratio": float((df["cat"]=="inside_root").mean()) if "cat" in df.columns else np.nan,
        "cat_right_ratio": float((df["cat"]=="right_root").mean()) if "cat" in df.columns else np.nan,
        "cat_noroot_ratio": float((df["cat"]=="no_root").mean()) if "cat" in df.columns else np.nan,
        # 失败标签统计（粗略）
        "ub_inf_right_ratio": float(df["fail_tags"].fillna("").str.contains("UB_INF_RIGHT").mean()),
        "plat_uncertain_ratio": float(df["fail_tags"].fillna("").str.contains("PLAT_UNCERTAIN").mean()),
        "not_covered_ratio": float(df["fail_tags"].fillna("").str.contains("NOT_COVERED").mean()),
    }
    pd.DataFrame([summ]).to_csv(out.with_suffix(".summary.csv"), index=False)

    print(f"[OK] Wrote: {out}")
    print(f"[OK] Summary: {out.with_suffix('.summary.csv')}")
    print("Key metrics:",
          f"ub_finite_ratio={summ['ub_finite_ratio']:.3f},",
          f"cover_rate={summ['cover_rate']:.3f},",
          f"gap_rel_p50={summ['gap_rel_p50']:.3g},",
          f"speedup_vs_exact_avg={summ['speedup_vs_exact_avg']:.3f},",
          f"mix_inside/right/no={summ.get('cat_inside_ratio',np.nan):.2f}/"
          f"{summ.get('cat_right_ratio',np.nan):.2f}/"
          f"{summ.get('cat_noroot_ratio',np.nan):.2f}")

if __name__ == "__main__":
    main()
