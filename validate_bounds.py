
import argparse, time, math, csv, os, sys, random
from dataclasses import dataclass, asdict
from typing import List, Dict, Any
import numpy as np

# Assumes you run from project root so that "src" is importable
sys.path.append(".")
from src.api.risk_api import sri_eval_exact, sri_eval_bounds

# ---------- sampling families (x_eff) ----------
def sample_x_eff(family: str, N: int, rng: np.random.Generator) -> np.ndarray:
    family = family.lower()
    if family == "normal_ind_light":
        # mean around -0.2 .. +0.2, sd 1.0
        mu = rng.uniform(-0.2, 0.2)
        return rng.normal(loc=mu, scale=1.0, size=N).astype(float)
    elif family == "student_heavy":
        df = rng.integers(2, 6)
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
        # 90% light normal + 10% heavy left tail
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

    covered = 1 if (math.isfinite(alpha) and (lb - 1e-12 <= alpha <= ub + 1e-12)) or (is_inf and not math.isfinite(alpha)) else 0
    gap_abs = float(ub - lb) if math.isfinite(ub) else float("nan")
    gap_over_A = (gap_abs / A) if (math.isfinite(gap_abs) and A > 0.0) else float("nan")

    return Row(
        seed=int(rng.integers(0, 2**31-1)),
        family=family, N=N, eta=float(eta), tol=float(tol), A=A,
        alpha=float(alpha), lb=float(lb), ub=float(ub), is_inf=int(is_inf),
        covered=int(covered),
        gap_abs=float(gap_abs) if math.isfinite(gap_abs) else float("nan"),
        gap_over_A=float(gap_over_A) if (gap_over_A==gap_over_A) else float("nan"),
        t_bounds_ms=(t1 - t0)*1e3, t_exact_ms=(t2 - t1)*1e3
    )

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", nargs="+", default=["normal_ind_light","student_heavy","two_point_extreme","mixture_contam","uniform"])
    ap.add_argument("--Ns", nargs="+", type=int, default=[16, 64, 256])
    ap.add_argument("--etas", nargs="+", type=float, default=[0.1, 0.2, 0.3, 0.5])
    ap.add_argument("--tol", type=float, default=1e-10)
    ap.add_argument("--cases_per_combo", type=int, default=50)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--out", type=str, default="results/validate_bounds.csv")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    rows: List[Row] = []
    total = 0
    combos = [(f, N, e) for f in args.families for N in args.Ns for e in args.etas]

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[k for k in asdict(Row(0,'',0,0.0,0.0,0.0,0.0,0.0,0.0,0,0,0.0,0.0,0.0,0.0)).keys()])
        w.writeheader()
        for (fam, N, eta) in combos:
            for _ in range(args.cases_per_combo):
                row = run_once(rng, fam, N, eta, args.tol)
                w.writerow(asdict(row))
                total += 1
                if total % 50 == 0:
                    print(f"[{total}] {fam} N={N} eta={eta:.2f}  covered={row.covered}  gap/A={row.gap_over_A}")

    # quick summary
    import pandas as pd
    df = pd.read_csv(args.out)
    cov = df["covered"].mean()
    print(f"\nCoverage = {cov:.6f} ({cov*100:.4f}%) over {len(df)} cases")
    print(df.groupby(["family","N","eta"])[["gap_over_A","t_bounds_ms","t_exact_ms"]].mean())

if __name__ == "__main__":
    main()
