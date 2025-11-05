
import argparse, time, math, csv, os, sys
from dataclasses import dataclass, asdict
from typing import List
import numpy as np

# Ensure project src is importable
sys.path.append(".")
from src.api.risk_api import sri_eval_exact, sri_eval_bounds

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

# ---------- metrics ----------
@dataclass
class Row:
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
    lb_gt_A: int
    lb_gt_ub: int
    ub_finite_alpha_inf: int
    ub_inf_alpha_finite: int
    gap_abs: float
    gap_over_A: float
    t_bounds_ms: float
    t_exact_ms: float

def run_once(rng: np.random.Generator, family: str, N: int, eta: float, tol: float) -> Row:
    x = sample_x_eff(family, N, rng)
    A = float(max(0.0, -np.min(x)))

    t0 = time.perf_counter()
    lb, ub, is_inf = sri_eval_bounds(x, eta=eta, tol=tol)
    t1 = time.perf_counter()
    alpha = sri_eval_exact(x, eta=eta, tol=tol)
    t2 = time.perf_counter()

    # basic coverage
    covered = 0
    if math.isfinite(alpha):
        if (not math.isfinite(ub)) or (lb - 1e-12 <= alpha <= ub + 1e-12):
            covered = 1
    else:
        covered = 1 if (not math.isfinite(ub)) else 0

    # diagnostics (no clamping here)
    lb_gt_A = 1 if (math.isfinite(lb) and (lb > A + 1e-12)) else 0
    lb_gt_ub = 1 if (math.isfinite(lb) and math.isfinite(ub) and (lb > ub + 1e-12)) else 0
    ub_finite_alpha_inf = 1 if (math.isfinite(ub) and (not math.isfinite(alpha))) else 0
    ub_inf_alpha_finite = 1 if ((not math.isfinite(ub)) and math.isfinite(alpha)) else 0

    gap_abs = float(ub - lb) if (math.isfinite(ub) and math.isfinite(lb)) else float("nan")
    gap_over_A = (gap_abs / A) if (math.isfinite(gap_abs) and A > 0.0) else float("nan")

    return Row(
        seed=int(rng.integers(0, 2**31-1)),
        family=family, N=N, eta=float(eta), tol=float(tol), A=A,
        alpha=float(alpha), lb=float(lb), ub=float(ub), is_inf=int(is_inf),
        covered=int(covered),
        lb_gt_A=int(lb_gt_A), lb_gt_ub=int(lb_gt_ub),
        ub_finite_alpha_inf=int(ub_finite_alpha_inf),
        ub_inf_alpha_finite=int(ub_inf_alpha_finite),
        gap_abs=float(gap_abs) if math.isfinite(gap_abs) else float("nan"),
        gap_over_A=float(gap_over_A) if (gap_over_A==gap_over_A) else float("nan"),
        t_bounds_ms=(t1 - t0)*1e3, t_exact_ms=(t2 - t1)*1e3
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
    ap.add_argument("--out", type=str, default="results/validate_bounds_v2.csv")
    ap.add_argument("--summary_out", type=str, default="results/validate_bounds_v2_summary.csv")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    combos = [(f, N, e) for f in args.families for N in args.Ns for e in args.etas]

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[k for k in asdict(Row(0,'',0,0.0,0.0,0.0,0.0,0.0,0.0,0,0,0,0,0,0,0.0,0.0,0.0,0.0)).keys()])
        w.writeheader()
        for (fam, N, eta) in combos:
            for _ in range(args.cases_per_combo):
                row = run_once(rng, fam, N, eta, args.tol)
                w.writerow(asdict(row))

    df = pd.read_csv(args.out)

    # Overall summary
    overall = summarize(df)

    # By family and by N
    fam = df.groupby('family').apply(summarize).apply(pd.Series)
    fam.insert(0, 'family', fam.index); fam.reset_index(drop=True, inplace=True)
    byN = df.groupby('N').apply(summarize).apply(pd.Series)
    byN.insert(0, 'N', byN.index); byN.reset_index(drop=True, inplace=True)

    # Write summary CSV (3 tables concatenated with section markers)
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
    print("\n== BY FAMILY ==")
    print(fam.to_string(index=False))
    print("\n== BY N ==")
    print(byN.to_string(index=False))

if __name__ == "__main__":
    main()
