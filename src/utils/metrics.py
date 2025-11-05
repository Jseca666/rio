import csv, os, time
from dataclasses import dataclass, asdict
@dataclass
class Metrics:
    instance: str
    eta: float
    tol: float
    algo: str
    t_total: float = 0.0
    t_pricing: float = 0.0
    t_risk_eval: float = 0.0
    n_bisect_calls: int = 0
    avg_bisect_iters: float = 0.0
    early_commit: int = 0
    early_prune: int = 0
    n_routes_gen: int = 0
    obj_lp: float = 0.0
def write_csv_row(path, m: Metrics):
    exists = os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(asdict(m).keys()))
        if not exists: w.writeheader()
        w.writerow(asdict(m))
def now_ts(): return time.strftime("%Y%m%d-%H%M%S", time.localtime())
