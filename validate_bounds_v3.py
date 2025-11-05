
import argparse, time, math, csv, os, sys, json, io
from dataclasses import dataclass, asdict
from typing import List
import numpy as np

# Ensure project src is importable
sys.path.append(".")
from src.api.risk_api import sri_eval_exact, sri_eval_bounds

def f_alpha_local(x: np.ndarray, gamma: float, alpha: float) -> float:
    x = np.asarray(x, dtype=np.float64)
    return float(np.maximum(0.0, x + alpha).mean() - (1.0 - gamma) * alpha)

# ---------- sampling families (x_eff) ----------
def sample_x_eff(family: str, N: int, rng: np.random.Generator) -> np.ndarray:
    family = family.lower()
    if family == "normal_ind_light":
        mu = rng.uniform(-0.2, 0.2)
        return rng.normal(loc=mu, scale=1.0, size=N).astype(float)
    elif family == "student_heavy":
        df = int(rng.integers(2, 6))
        base = rng.standard_t(df, size=N)
        scale = rng.uniform(0.8, 1.5)
        shift = rng.uniform(-0.3, 0.3)
        return (base * scale + shift).astype(float)
    elif family == "two_point_extreme":
        p = rng.uniform(0.05, 0.95)
        a = rng.uniform(0.5, 2.0)   # negative magnitude
        b = rng.uniform(0.1, 1.5)   # positive magnitude
        x = np.where(rng.random(N) < p, -a, b)
        return x.astype(float)
    elif family == "mixture_contam":
        base = rng.normal(loc=0.0, scale=1.0, size=N)
        contam = rng.normal(loc=-3.0, scale=2.0, size=N)
        mask = rng.random(N) < 0.1
        x = np.where(mask, contam, base)
        shift = rng.uniform(-0.2, 0.2)
        return (x + shift).astype(float)
    elif family == "uniform":
        a = rng.uniform(-1.0, 0.0)
        b = rng.uniform(0.0, 1.0)
        return rng.uniform(a, b, size=N).astype(float)
    else:
        raise ValueError(f"Unknown family: {family}")

# ---------- metrics row ----------
@dataclass
class Row:
    run_id: int
    seed: int
    family: str
    N: int
    eta: float
    tol: float
    A: float
    alpha: float
    lb: float
    ub: float
    is_inf: int
    covered: int
    fail_type: str
    lb_gt_A: int
    lb_gt_ub: int
    ub_finite_alpha_inf: int
    ub_inf_alpha_finite: int
    gap_abs: float
    gap_over_A: float
    rel_viol: float
    t_bounds_ms: float
    t_exact_ms: float
    dump_path: str

def decide_fail_type(alpha, lb, ub):
    if np.isfinite(alpha):
        if alpha < lb - 1e-12:
            return "alpha_below_LB"
        if np.isfinite(ub) and (alpha > ub + 1e-12):
            return "alpha_above_UB"
        return "ok"
    else:
        return "alpha_inf_ub_finite" if np.isfinite(ub) else "ok"

def run_once(run_id: int, rng: np.random.Generator, family: str, N: int, eta: float, tol: float,
             dump_failures_dir: str | None) -> Row:
    x = sample_x_eff(family, N, rng)
    A = float(max(0.0, -np.min(x)))

    t0 = time.perf_counter()
    lb, ub, is_inf = sri_eval_bounds(x, eta=eta, tol=tol)
    t1 = time.perf_counter()
    alpha = sri_eval_exact(x, eta=eta, tol=tol)
    t2 = time.perf_counter()

    # coverage
    covered = 0
    if math.isfinite(alpha):
        if (not math.isfinite(ub)) or (lb - 1e-12 <= alpha <= ub + 1e-12):
            covered = 1
    else:
        covered = 1 if (not math.isfinite(ub)) else 0

    # flags
    lb_gt_A = 1 if (np.isfinite(lb) and (lb > A + 1e-12)) else 0
    lb_gt_ub = 1 if (np.isfinite(lb) and np.isfinite(ub) and (lb > ub + 1e-12)) else 0
    ub_finite_alpha_inf = 1 if (np.isfinite(ub) and (not np.isfinite(alpha))) else 0
    ub_inf_alpha_finite = 1 if ((not np.isfinite(ub)) and np.isfinite(alpha)) else 0
    fail_type = decide_fail_type(alpha, lb, ub)

    gap_abs = float(ub - lb) if (np.isfinite(ub) and np.isfinite(lb)) else float("nan")
    gap_over_A = (gap_abs / A) if (np.isfinite(gap_abs) and A > 0.0) else float("nan")

    # relative violation magnitude (for failures)
    if np.isfinite(alpha):
        under = max(lb - alpha, 0.0)
        over  = max(alpha - ub, 0.0) if np.isfinite(ub) else 0.0
        viol = max(under, over)
        rel_viol = (viol / A) if (A > 0.0) else float("nan")
    else:
        rel_viol = float("inf") if np.isfinite(ub) else 0.0

    dump_path = ""
    if (covered == 0) and dump_failures_dir:
        os.makedirs(dump_failures_dir, exist_ok=True)
        # compute some diagnostics for quick inspection
        gamma = 1.0 - float(eta)
        diag = {
            "A": A, "lb": float(lb), "ub": float(ub),
            "alpha": float(alpha), "eta": float(eta), "tol": float(tol),
            "is_inf": int(is_inf), "covered": int(covered), "fail_type": fail_type,
            "f_lb": f_alpha_local(x, gamma, float(lb)) if np.isfinite(lb) else None,
            "f_ub": f_alpha_local(x, gamma, float(ub)) if np.isfinite(ub) else None,
            "E_abs_x": float(np.mean(np.abs(x))),
        }
        fn = f"fail_{family}_N{N}_eta{eta}_run{run_id}_seed{int(rng.bit_generator.state['state']['state'])}.npz"
        dump_path = os.path.join(dump_failures_dir, fn)
        np.savez_compressed(dump_path, x=x, meta=json.dumps(diag, ensure_ascii=False))

    return Row(
        run_id=int(run_id),
        seed=int(rng.bit_generator.state["state"]["state"]),
        family=family, N=int(N), eta=float(eta), tol=float(tol), A=A,
        alpha=float(alpha), lb=float(lb), ub=float(ub), is_inf=int(is_inf),
        covered=int(covered), fail_type=fail_type,
        lb_gt_A=int(lb_gt_A), lb_gt_ub=int(lb_gt_ub),
        ub_finite_alpha_inf=int(ub_finite_alpha_inf),
        ub_inf_alpha_finite=int(ub_inf_alpha_finite),
        gap_abs=float(gap_abs) if np.isfinite(gap_abs) else float("nan"),
        gap_over_A=float(gap_over_A) if (gap_over_A==gap_over_A) else float("nan"),
        rel_viol=float(rel_viol) if (rel_viol==rel_viol) else float("nan"),
        t_bounds_ms=(t1 - t0)*1e3, t_exact_ms=(t2 - t1)*1e3,
        dump_path=dump_path
    )

def summarize(df):
    import pandas as pd, numpy as np
    out = {}
    out['cases'] = len(df)
    out['coverage'] = df['covered'].mean()
    out['lb_gt_A_count'] = int(df['lb_gt_A'].sum())
    out['lb_gt_ub_count'] = int(df['lb_gt_ub'].sum())
    out['ub_finite_alpha_inf'] = int(df['ub_finite_alpha_inf'].sum())
    out['ub_inf_alpha_finite'] = int(df['ub_inf_alpha_finite'].sum())
    gap = df['gap_over_A'].replace([np.inf, -np.inf], np.nan).dropna()
    out['gap_p50'] = float(gap.median()) if len(gap) else float('nan')
    out['gap_p90'] = float(gap.quantile(0.90)) if len(gap) else float('nan')
    out['gap_p99'] = float(gap.quantile(0.99)) if len(gap) else float('nan')
    out['t_bounds_med_ms'] = float(df['t_bounds_ms'].median())
    out['t_exact_med_ms'] = float(df['t_exact_ms'].median())
    out['speedup_med'] = (out['t_exact_med_ms']/out['t_bounds_med_ms']) if out['t_bounds_med_ms']>0 else float('nan')
    return out

def main():
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", nargs="+", default=["normal_ind_light","student_heavy","two_point_extreme","mixture_contam","uniform"])
    ap.add_argument("--Ns", nargs="+", type=int, default=[16, 64, 256])
    ap.add_argument("--etas", nargs="+", type=float, default=[0.1, 0.2, 0.3, 0.5])
    ap.add_argument("--tol", type=float, default=1e-10)
    ap.add_argument("--cases_per_combo", type=int, default=50)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--out", type=str, default="results/validate_bounds_v3.csv")
    ap.add_argument("--summary_out", type=str, default="results/validate_bounds_v3_summary.csv")
    ap.add_argument("--fails_out", type=str, default="results/validate_bounds_v3_failures.csv")
    ap.add_argument("--dump_failures_dir", type=str, default="results/failures_npz")
    args = ap.parse_args()

    rng_master = np.random.default_rng(args.seed)
    combos = [(f, N, e) for f in args.families for N in args.Ns for e in args.etas]

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    rows: List[Row] = []
    run_id = 0

    for (fam, N, eta) in combos:
        for _ in range(args.cases_per_combo):
            run_id += 1
            # independent stream per run (stable & reproducible)
            seed_i = int(rng_master.integers(0, 2**31-1))
            rng = np.random.default_rng(seed_i)
            row = run_once(run_id, rng, fam, int(N), float(eta), float(args.tol), args.dump_failures_dir)
            rows.append(row)

    # Write detailed CSV
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(asdict(rows[0]).keys()))
        w.writeheader()
        for r in rows:
            w.writerow(asdict(r))

    df = pd.read_csv(args.out)

    # Failures only CSV (with useful columns first)
    cols = ["run_id","family","N","eta","A","alpha","lb","ub","covered","fail_type","rel_viol","dump_path","lb_gt_A","lb_gt_ub","ub_finite_alpha_inf","ub_inf_alpha_finite","gap_over_A","t_bounds_ms","t_exact_ms"]
    df_fail = df[df["covered"]==0][cols]
    if len(df_fail):
        os.makedirs(os.path.dirname(args.fails_out), exist_ok=True)
        df_fail.to_csv(args.fails_out, index=False)

    # Summaries
    overall = summarize(df)
    fam = df.groupby('family').apply(summarize).apply(pd.Series)
    fam.insert(0, 'family', fam.index); fam.reset_index(drop=True, inplace=True)
    byN = df.groupby('N').apply(summarize).apply(pd.Series)
    byN.insert(0, 'N', byN.index); byN.reset_index(drop=True, inplace=True)

    # Write summary CSV (3 sections with markers)
    with open(args.summary_out, "w", newline="", encoding="utf-8") as f:
        f.write("# OVERALL\n")
        import pandas as pd
        pd.DataFrame([overall]).to_csv(f, index=False)
        f.write("\n# BY_FAMILY\n")
        fam.to_csv(f, index=False)
        f.write("\n# BY_N\n")
        byN.to_csv(f, index=False)

    print("== OVERALL ==")
    for k,v in overall.items():
        print(f"{k}: {v}")
    print(f"\nFailures dumped: {len(df_fail)} -> {args.dump_failures_dir}")
    print(f"CSV: {args.out}\nSummary: {args.summary_out}\nFailures index: {args.fails_out}")

if __name__ == "__main__":
    main()
