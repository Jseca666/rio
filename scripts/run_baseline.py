# --- add: make project root importable ---
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
# --- end add ---

import json
import numpy as np
from pathlib import Path
from src.utils.config import load_config
from src.utils.logging import timer
from src.utils.metrics import Metrics, write_csv_row, now_ts
from src.utils.seed import set_seed
from src.core.mp_highs import MasterProblem
from src.pricing.espprc import pricing_round
from src.api.risk_api import COUNTERS
from src.pricing.espprc_real import pricing_round_espprc
def _risk_warmup():
    import numpy as np
    from src.risk.sri_bounds_onepass import one_pass_stats
    from src.risk.sri_bisect import f_alpha
    x = np.array([0.0, -1.0, 0.5, -0.2, 0.3], dtype=np.float64)
    try: one_pass_stats(x)
    except: pass
    try: f_alpha(x, 1.0 - 0.2, 0.1)
    except: pass
def main():
    cfg = load_config(); set_seed(cfg.get('seed', 42))
    _risk_warmup()
    data = {}
    # Optional: load Solomon + samples
    if cfg.get('data', {}).get('solomon_txt'):
        from src.data.solomon_reader import load_solomon_base
        from src.data.time_sampler import sample_for_instance
        inst = load_solomon_base(cfg['data']['solomon_txt'],
                                 n_customers=cfg['data'].get('n_customers', 25),
                                 speed=cfg['data'].get('speed',1.0),
                                 round_down=cfg['data'].get('round_down', True),
                                 order_by_id=cfg['data'].get('order_by_id', False))
        samples = sample_for_instance(inst,
                                     N=cfg.get('samples',16),
                                     dist=cfg.get('dist','two_point'),
                                     lam_arc=tuple(cfg.get('lam_arc',(0.1,0.5))),
                                     lam_dep=tuple(cfg.get('lam_dep',(0.1,0.5))),
                                     seed=cfg.get('seed',42),
                                     round_down=cfg.get('round_down_samples', False),
                                     symmetrize=cfg.get('symmetrize', False),
                                     zero_mean=cfg.get('zero_mean', False))
        data['inst'] = inst; data['samples'] = samples
        n = int(inst.n_customers)
    else:
        with open(cfg['instance'], 'r', encoding='utf-8') as f:
            toy = json.load(f)
        n = toy['n_customers']; data['n_customers'] = n

    mp = MasterProblem(n)
    # Feasible start: identity columns
    for i in range(n):
        incidence = [0]*n; incidence[i] = 1
        mp.add_column(route={'customers':[i]}, cost=10.0, incidence=incidence)

    metrics = {}
    with timer(metrics, 't_total'):
        for it in range(cfg.get('max_rounds', 10)):
            mp.solve_lp(time_limit=cfg['solver'].get('time_limit', None))
            if cfg.get('data', {}).get('solomon_txt') and cfg.get('pricing', {}).get('mode')=='espprc':
                added = pricing_round_espprc(mp, data, cfg, metrics, max_new=cfg.get('max_new',10))
            else:
                added = pricing_round(mp, data, cfg, np.random.default_rng(cfg.get('seed',42)+it), metrics, max_new=cfg.get('max_new',10))
            if added == 0: break

    m = Metrics(instance=Path(cfg['instance']).name,
                eta=float(cfg['risk']['eta']), tol=float(cfg['risk']['tol']),
                algo='baseline' if not cfg['rio']['enabled'] else 'rio',
                t_total=float(metrics.get('t_total',0.0)),
                t_pricing=float(metrics.get('t_pricing',0.0)),
                t_risk_eval=float(COUNTERS.t_eval),
                n_bisect_calls=int(COUNTERS.n_bisect_calls),
                avg_bisect_iters=(COUNTERS.total_iters/COUNTERS.n_bisect_calls if COUNTERS.n_bisect_calls else 0.0),
                early_commit=int(metrics.get('early_commit',0)),
                early_prune=int(metrics.get('early_prune',0)),
                n_routes_gen=int(len(mp.col_ids)),
                obj_lp=float(mp.get_obj()))
    out_dir = Path(cfg['paths']['out_dir']); out_dir.mkdir(parents=True, exist_ok=True)
    from src.utils.metrics import now_ts
    csv_path = out_dir / f"metrics_{'rio' if cfg['rio']['enabled'] else 'baseline'}_{now_ts()}.csv"
    write_csv_row(str(csv_path), m)
    print(f"Done. LP obj={m.obj_lp:.4f}. Metrics written to: {csv_path}")

if __name__ == '__main__':
    main()
