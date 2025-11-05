
import argparse, os, json
from pathlib import Path
import numpy as np
import pandas as pd

def one_pass_stats(x: np.ndarray):
    x = np.asarray(x, dtype=float)
    n = x.size
    pos = (x >= 0.0)
    y = -x[~pos]
    mu_plus = float(x[pos].sum() / n) if pos.any() else 0.0
    mu_minus = float(y.sum() / n) if y.size else 0.0
    mu2_minus = float((y*y).sum() / n) if y.size else 0.0
    p_ge0 = float(pos.mean())
    p_eq0 = float((x==0.0).mean())
    L = float(np.min(x)) if n else float('inf')
    A = max(0.0, -L)
    delta = float(np.min(y)) if y.size else float('inf')
    pi_delta = float((y == delta).sum() / n) if np.isfinite(delta) and y.size else 0.0
    m = mu_plus - mu_minus
    return dict(mu_plus=mu_plus, mu_minus=mu_minus, mu2_minus=mu2_minus, p_ge0=p_ge0, p_eq0=p_eq0,
                L=L, A=A, delta=delta, pi_delta=pi_delta, m=m)

def discrete_signatures(x: np.ndarray):
    n = x.size
    vals, counts = np.unique(np.round(x, 12), return_counts=True)
    counts = counts.astype(int)
    k_unique = vals.size
    top1 = int(np.max(counts)) if counts.size else 0
    top2 = int(np.partition(counts, -2)[-2]) if counts.size >= 2 else 0
    two_point_score = (top1 + top2) / n if n>0 else 0.0
    return dict(k_unique=int(k_unique), top1_share=top1/n if n else 0.0, top2_share=top2/n if n else 0.0,
                two_point_score=two_point_score)

def shape_moments(x: np.ndarray):
    x = np.asarray(x, dtype=float)
    n = x.size
    if n == 0:
        return dict(mean=np.nan, std=np.nan, skew=np.nan, kurt=np.nan)
    mu = float(np.mean(x))
    xc = x - mu
    s2 = float(np.mean(xc*xc))
    s = np.sqrt(max(s2, 0.0))
    skew = float(np.mean((xc/(s if s>0 else 1.0))**3)) if s>0 else 0.0
    kurt = float(np.mean((xc/(s if s>0 else 1.0))**4)) if s>0 else 0.0
    return dict(mean=mu, std=s, skew=skew, kurt=kurt)

def f_alpha(x: np.ndarray, gamma: float, alpha: float) -> float:
    return float(np.maximum(0.0, x + alpha).mean() - (1.0 - gamma) * alpha)

def analyze_npz_dir(npz_dir: str, out_csv: str):
    rows = []
    for p in sorted(Path(npz_dir).glob("*.npz")):
        data = np.load(p, allow_pickle=True)
        x = data["x"]
        meta = json.loads(str(data["meta"].item())) if "meta" in data else {}
        st = one_pass_stats(x)
        disc = discrete_signatures(x)
        shp = shape_moments(x)

        eta = float(meta.get("eta", np.nan))
        gamma = 1.0 - eta if np.isfinite(eta) else np.nan
        f_delta_minus_true = (st["mu_plus"] + max(0.0, st["delta"]) * st["p_ge0"] - (1.0 - gamma) * max(0.0, st["delta"])) if np.isfinite(gamma) else np.nan
        den_L = (eta - st["p_ge0"] - st["pi_delta"]) if np.isfinite(eta) else np.nan

        rows.append(dict(
            file=str(p.name), family=meta.get("family",""), N=meta.get("N", np.nan), eta=meta.get("eta", np.nan),
            A=meta.get("A", np.nan), lb=meta.get("lb", np.nan), ub=meta.get("ub", np.nan),
            alpha=meta.get("alpha", np.nan), covered=meta.get("covered", -1),
            fail_type=meta.get("fail_type",""), f_lb=meta.get("f_lb", np.nan), f_ub=meta.get("f_ub", np.nan),
            E_abs_x=meta.get("E_abs_x", np.nan),
            mu_plus=st["mu_plus"], mu_minus=st["mu_minus"], mu2_minus=st["mu2_minus"],
            p_ge0=st["p_ge0"], p_eq0=st["p_eq0"], delta=st["delta"], pi_delta=st["pi_delta"], m=st["m"],
            k_unique=disc["k_unique"], top1_share=disc["top1_share"], top2_share=disc["top2_share"],
            two_point_score=disc["two_point_score"], mean=shp["mean"], std=shp["std"], skew=shp["skew"], kurt=shp["kurt"],
            f_delta_minus_true=f_delta_minus_true, den_L=den_L
        ))
    df = pd.DataFrame(rows)
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    if len(df):
        grp = df.groupby("family").agg(
            cases=("file","size"),
            p50_pi_delta=("pi_delta","median"),
            p90_pi_delta=("pi_delta", lambda s: s.quantile(0.9)),
            p50_two_point=("two_point_score","median"),
            p90_two_point=("two_point_score", lambda s: s.quantile(0.9)),
            p50_k_unique=("k_unique","median"),
            p50_delta=("delta","median"),
            alphaL_trigger_rate=("den_L", lambda s: float(np.mean(s > 1e-12)))
        ).reset_index()
        grp.to_csv(Path(out_csv).with_suffix(".by_family.csv"), index=False)
    print(f"Analyzed {len(df)} npz files → {out_csv}")

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz_dir", type=str, default="results/failures_npz")
    ap.add_argument("--out", type=str, default="results/failure_npz_analysis.csv")
    args = ap.parse_args()
    analyze_npz_dir(args.npz_dir, args.out)

if __name__ == "__main__":
    main()
