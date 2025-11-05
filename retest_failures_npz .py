
import argparse, json, os, math, sys
import numpy as np
import pandas as pd

# Ensure we can import project APIs
sys.path.append(".")

# Always import these two from risk_api
from src.api.risk_api import sri_eval_bounds, sri_eval_exact

# Try to import f_alpha from any available module; otherwise define a local fallback
def _resolve_f_alpha():
    try:
        from src.api.risk_api import f_alpha as f_a
        return f_a
    except Exception:
        pass
    try:
        from src.api.sri_bounds_onepass import f_alpha as f_a
        return f_a
    except Exception:
        pass
    # Fallback: pure formula (no extra project deps)
    def f_a(x, gamma, alpha):
        x = np.asarray(x, dtype=np.float64)
        return float(np.maximum(0.0, x + float(alpha)).mean() - (1.0 - float(gamma)) * float(alpha))
    return f_a

f_alpha = _resolve_f_alpha()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz_dir", type=str, default="results/failures_npz", help="Directory of *.npz failure cases")
    ap.add_argument("--out", type=str, default="results/retest_results.csv")
    args = ap.parse_args()

    p = Path(args.npz_dir)
    files = sorted(p.glob("*.npz"))
    if not files:
        print(f"No .npz found under: {p.resolve()}")
        return

    rows = []
    for fp in files:
        data = np.load(fp, allow_pickle=True)
        x = data["x"]
        meta = json.loads(str(data["meta"].item())) if "meta" in data else {}

        alpha_old = float(meta.get("alpha", float("nan")))
        lb_old    = float(meta.get("lb", float("nan")))
        ub_old    = float(meta.get("ub", float("inf")))
        covered_old = int(meta.get("covered", -1))
        is_inf_old  = int(meta.get("is_inf", int(not np.isfinite(ub_old))))

        eta = float(meta.get("eta", 0.3))
        tol = float(meta.get("tol", 1e-10))

        # New evaluation
        lb_new, ub_new, is_inf_new = sri_eval_bounds(x, eta=eta, tol=tol)
        alpha_new = sri_eval_exact(x, eta=eta, tol=tol)

        # Coverage rule
        if math.isfinite(alpha_new):
            covered_new = 1 if ((not math.isfinite(ub_new)) or (lb_new - 1e-12 <= alpha_new <= ub_new + 1e-12)) else 0
        else:
            covered_new = 1 if (not math.isfinite(ub_new)) else 0

        gamma = 1.0 - float(eta)
        f_lb_new = f_alpha(x, gamma, float(lb_new)) if math.isfinite(lb_new) else float("nan")
        f_ub_new = f_alpha(x, gamma, float(ub_new)) if math.isfinite(ub_new) else float("nan")

        rows.append({
            "file": fp.name,
            "eta": eta,
            "A": float(meta.get("A", float("nan"))),
            "alpha_old": alpha_old,
            "lb_old": lb_old,
            "ub_old": ub_old,
            "covered_old": covered_old,
            "is_inf_old": is_inf_old,
            "alpha_new": float(alpha_new),
            "lb_new": float(lb_new),
            "ub_new": float(ub_new),
            "covered_new": int(covered_new),
            "is_inf_new": int(is_inf_new),
            "fixed": int(1 if (covered_old==0 and covered_new==1) else 0),
            "still_fail": int(1 if (covered_new==0) else 0),
            "f_lb_new": float(f_lb_new),
            "f_ub_new": float(f_ub_new),
        })

    df = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    total = len(df)
    fixed = int(df["fixed"].sum())
    still = int(df["still_fail"].sum())
    print(f"Retested {total} cases.")
    print(f"Fixed (was fail -> now covered): {fixed}")
    print(f"Still failing: {still}")
    if total>0:
        print(f"UB now infinite for {int(df['is_inf_new'].sum())} / {total} cases "
              f"(was {int(df['is_inf_old'].sum())}).")
        finite_lb = df[np.isfinite(df["lb_new"])]
        if len(finite_lb):
            med_abs = finite_lb["f_lb_new"].abs().median()
            print(f"Median |f(LB_new)| (finite LB): {med_abs:.3e}")

if __name__ == "__main__":
    main()
