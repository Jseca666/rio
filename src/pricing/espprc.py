from dataclasses import dataclass
from typing import List
import numpy as np
from ..api.risk_api import sri_eval_bounds, sri_eval_exact_clamped, COUNTERS, RiskBounds
from ..data.xeff_builder import xeff_for_route_last

@dataclass
class Route:
    customers: List[int]
    cost_base: float
    x_eff: np.ndarray

def build_x_eff_for_extension(rng, k_samp: int=16):
    return rng.normal(loc=0.0, scale=1.0, size=k_samp).astype(float)

def reduced_cost_using(alpha: float, incidence, duals, cost_base: float) -> float:
    return float(cost_base + alpha - float(np.dot(duals, incidence)))

def pricing_round(mp, data, cfg, rng, metrics, max_new=10):
    added = 0
    n = data['n_customers'] if 'n_customers' in data else int(data['inst'].n_customers)
    duals = mp.get_duals()
    for _ in range(max_new):
        k = rng.integers(low=max(1, n//3), high=n, endpoint=True)
        chosen = sorted(rng.choice(n, size=int(k), replace=False).tolist())
        incidence = [1 if i in chosen else 0 for i in range(n)]
        cost_base = float(5.0 + 0.1*len(chosen))

        if 'inst' in data and 'samples' in data:
            x_eff = xeff_for_route_last(data['inst'], data['samples'], chosen,
                                        mode=cfg.get('xeff_mode','start_minus_due'))
        else:
            x_eff = build_x_eff_for_extension(rng, k_samp=cfg.get('samples',16))

        B: RiskBounds = sri_eval_bounds(x_eff, cfg['risk']['eta'], cfg['risk']['tol'])

        if cfg['rio']['enabled'] and not B.is_infinite:
            rc_ub = reduced_cost_using(B.ub, incidence, duals, cost_base)
            if rc_ub < -cfg['rio'].get('commit_eps', 1e-6):
                mp.add_column(route={'customers': chosen},
                              cost=cost_base + B.ub,
                              incidence=incidence)
                added += 1
                metrics['early_commit'] = metrics.get('early_commit',0)+1
                continue

        alpha = sri_eval_exact_clamped(x_eff, cfg['risk']['eta'], cfg['risk']['tol'], clamp=B)
        rc = reduced_cost_using(alpha, incidence, duals, cost_base)
        if rc < -cfg.get('eps',1e-9):
            mp.add_column(route={'customers': chosen},
                          cost=cost_base + alpha,
                          incidence=incidence)
            added += 1
    return added
