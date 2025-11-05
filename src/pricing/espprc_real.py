from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional, Set
import heapq
import numpy as np

from ..api.risk_api import sri_eval_bounds, sri_eval_exact_clamped, RiskBounds
from .graph import mean_travel, ng_sets

@dataclass(order=True)
class PQItem:
    key: float
    label_id: int

@dataclass
class Label:
    node: int                      # last customer index (0..n-1)
    rc_det: float                  # deterministic cost so far (sum of mean travel times)
    risk_sum: float                # accumulated SRI (sum per-visit; approximation)
    dual_sum: float                # sum of duals of visited customers
    start: np.ndarray              # (N,) scenario start time at last node
    depart: np.ndarray             # (N,) scenario depart time at last node
    route: List[int]               # visited customers in order
    M: Set[int]                    # NG-history set (for ng-route relaxation)
    key: float = field(default=0.0)  # for priority ordering

def espprc_generate_routes(inst, samples, duals, cfg, max_new=10) -> List[Tuple[List[int], float]]:
    """Generate up to max_new improving routes (reduced cost < 0).
    Returns list of (route_customers, full_cost) where full_cost = rc_det + risk_sum.
    """
    N = int(samples.N); n = int(inst.n_customers)
    mu0, mu = mean_travel(inst)
    NG = ng_sets(inst, K=int(cfg.get('ng_size', 20)))
    eps = float(cfg.get('eps', 1e-9))
    commit_eps = float(cfg['rio'].get('commit_eps', 1e-6))
    xeff_mode = cfg.get('xeff_mode', 'start_minus_due')

    # priority queue by current UB of reduced cost
    labels: List[Label] = []
    pq: List[PQItem] = []
    all_labels: List[Label] = []  # storage by id
    label_id_seq = 0

    def push_label(L: Label):
        nonlocal label_id_seq
        # simple key: rc_det + risk_sum - dual_sum  (lower is better)
        L.key = L.rc_det + L.risk_sum - L.dual_sum
        all_labels.append(L)
        heapq.heappush(pq, PQItem(L.key, label_id_seq))
        label_id_seq += 1

    # seed labels: visit each single customer j from depot
    for j in range(n):
        arr = samples.z0[:, j]                    # (N,)
        start = np.maximum(arr, inst.e[j])
        depart = start + inst.s[j]
        # risk for visiting j
        x_eff = (start - inst.l[j]) if xeff_mode == 'start_minus_due' else (start + inst.s[j] - inst.l[j])
        B: RiskBounds = sri_eval_bounds(x_eff, cfg['risk']['eta'], cfg['risk']['tol'])
        # early commit check: UB reduced cost
        rc_det = float(mu0[j])
        dual_sum = float(duals[j])
        rc_ub = rc_det + B.ub - dual_sum
        if cfg['rio']['enabled'] and (not B.is_infinite) and (rc_ub < -commit_eps):
            # use UB to commit a route of [j]
            return [([j], rc_det + B.ub)]
        # else refine exact and create label
        alpha = sri_eval_exact_clamped(x_eff, cfg['risk']['eta'], cfg['risk']['tol'], clamp=B)
        L = Label(node=j, rc_det=rc_det, risk_sum=float(alpha), dual_sum=dual_sum,
                  start=start, depart=depart, route=[j], M={j})
        push_label(L)

    improving: List[Tuple[List[int], float]] = []
    # main loop
    while pq and len(improving) < max_new:
        item = heapq.heappop(pq)
        L = all_labels[item.label_id]

        # try to extend to each feasible next customer j
        for j in range(n):
            if j in L.M:   # NG-route elementary check
                continue
            # NG-history update candidate
            M_next = (L.M & NG.get(j, set())) | {j}

            # propagate scenario times
            arr = L.depart + samples.z[:, L.node, j]
            start = np.maximum(arr, inst.e[j])
            depart = start + inst.s[j]

            # per-visit risk for j
            x_eff = (start - inst.l[j]) if xeff_mode == 'start_minus_due' else (start + inst.s[j] - inst.l[j])
            B: RiskBounds = sri_eval_bounds(x_eff, cfg['risk']['eta'], cfg['risk']['tol'])

            # deterministic increment
            rc_det_next = L.rc_det + float(mu[L.node, j])
            dual_sum_next = L.dual_sum + float(duals[j])

            # early commit (UB-based) on the full route up to j
            rc_ub = rc_det_next + (L.risk_sum + (B.ub if not B.is_infinite else 0.0)) - dual_sum_next
            if cfg['rio']['enabled'] and (not B.is_infinite) and rc_ub < -commit_eps:
                improving.append( (L.route + [j], rc_det_next + (L.risk_sum + B.ub)) )
                if len(improving) >= max_new:
                    break
                # do not push the label; we already committed a route
                continue

            # else refine exact alpha_j
            alpha_j = sri_eval_exact_clamped(x_eff, cfg['risk']['eta'], cfg['risk']['tol'], clamp=B)
            risk_sum_next = L.risk_sum + float(alpha_j)
            rc_exact = rc_det_next + risk_sum_next - dual_sum_next

            # if exact reduced cost negative, emit route and continue exploring
            if rc_exact < -eps:
                improving.append( (L.route + [j], rc_det_next + risk_sum_next) )
                if len(improving) >= max_new:
                    break

            # push new label for further extension
            Lnext = Label(node=j, rc_det=rc_det_next, risk_sum=risk_sum_next, dual_sum=dual_sum_next,
                          start=start, depart=depart, route=L.route + [j], M=M_next)
            push_label(Lnext)

    return improving

def pricing_round_espprc(mp, data, cfg, metrics, max_new=10):
    """Real pricing using ESPPRC with NG-route relaxation and RIO early commit.
    Adds columns to MP and returns number of columns added.
    """
    duals = mp.get_duals()
    inst = data['inst']; samples = data['samples']
    improving = espprc_generate_routes(inst, samples, duals, cfg, max_new=max_new)
    added = 0
    for route, full_cost in improving:
        n = int(inst.n_customers)
        incidence = [0]*n
        for i in route: incidence[i]=1
        mp.add_column(route={'customers': route},
                      cost=float(full_cost),
                      incidence=incidence)
        added += 1
    return added
