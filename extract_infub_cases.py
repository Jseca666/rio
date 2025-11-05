
import argparse, json, os, sys, math
import numpy as np
import pandas as pd
from pathlib import Path

def try_import_generators():
    try:
        from src.data.time_sampler import sample_family as _sample_family
        def gen_x(family, N, seed):
            return _sample_family(family=family, n=int(N), seed=int(seed))
        return gen_x
    except Exception:
        pass
    try:
        from time_sampler import sample_family as _sample_family
        def gen_x(family, N, seed):
            return _sample_family(family=family, n=int(N), seed=int(seed))
        return gen_x
    except Exception:
        pass
    return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=str, default="results/validate_bounds_v3.csv",
                    help="Input validation CSV")
    ap.add_argument("--out_index", type=str, default="results/ub_inf_alpha_finite_index.csv",
                    help="Filtered cases (UB=inf & alpha finite)")
    ap.add_argument("--out_casebook", type=str, default="results/ub_inf_alpha_finite_casebook.json",
                    help="Casebook JSON for replay scripts")
    ap.add_argument("--dump_npz_dir", type=str, default="",
                    help="If given, will try to regenerate x and dump NPZs here")
    ap.add_argument("--limit", type=int, default=0, help="Optional cap on number of cases to export")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    required = {"ub","alpha","family","N","seed","eta","tol","A"}
    missing = sorted(list(required - set(df.columns)))
    if missing:
        raise RuntimeError(f"Missing columns in CSV: {missing}")

    mask = (~np.isfinite(df["alpha"])) == False
    mask = mask & (~np.isfinite(df["ub"]))
    sub = df.loc[mask].copy()

    if args.limit and args.limit > 0:
        sub = sub.head(int(args.limit)).copy()

    Path(args.out_index).parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(args.out_index, index=False)

    fields = [c for c in ["run_id","family","N","seed","eta","tol","A"] if c in sub.columns]
    casebook = sub[fields].to_dict(orient="records")
    Path(args.out_casebook).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_casebook, "w", encoding="utf-8") as f:
        json.dump(casebook, f, ensure_ascii=False, indent=2)

    print(f"Exported {len(sub)} UB=inf & alpha finite cases.")
    print(f"- Index CSV : {args.out_index}")
    print(f"- Casebook  : {args.out_casebook}")

    if args.dump_npz_dir:
        gen_x = try_import_generators()
        out_dir = Path(args.dump_npz_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        dumped = 0
        for _, row in sub.iterrows():
            fam, N, seed = row["family"], int(row["N"]), int(row["seed"])
            try:
                if gen_x is None:
                    raise RuntimeError("No generator found; add your time_sampler.sample_family to PYTHONPATH.")
                x = gen_x(fam, N, seed)
                meta = dict(
                    run_id=int(row.get("run_id", dumped)),
                    family=fam, N=N, seed=seed, eta=float(row["eta"]), tol=float(row["tol"]), A=float(row["A"]),
                    alpha=float(row["alpha"]), lb=float(row.get("lb", float("nan"))),
                    ub=float(row["ub"]), ub_is_inf=True, covered=int(row.get("covered", -1)),
                    note="UB=inf & alpha finite extraction"
                )
                fname = f"{fam}_N{N}_seed{seed}_eta{row['eta']}_run{row.get('run_id',dumped)}.npz"
                np.savez_compressed(out_dir / fname, x=np.asarray(x, dtype=np.float64), meta=str(meta))
                dumped += 1
            except Exception as e:
                print(f"[skip] {fam} N={N} seed={seed}: {e}")
        print(f"Dumped NPZs: {dumped} -> {out_dir}")

if __name__ == "__main__":
    main()
