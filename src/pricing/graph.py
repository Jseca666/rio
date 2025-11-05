from __future__ import annotations
from typing import List, Dict, Set
import numpy as np

def mean_travel(inst):
    """Return (mu0, mu) where:
    mu0: (n,) depot->i mean travel
    mu : (n,n) i->j mean travel
    """
    # inst.tt0, inst.tt are deterministic means from solver reader.
    mu0 = np.array(inst.tt0, dtype=float)  # shape (n,)
    mu  = np.array(inst.tt, dtype=float)   # shape (n,n)
    return mu0, mu

def ng_sets(inst, K: int = 20) -> Dict[int, Set[int]]:
    """Compute NG sets by K nearest neighbors in mean travel matrix mu."""
    n = int(inst.n_customers)
    _, mu = mean_travel(inst)
    ng = {}
    for i in range(n):
        # exclude self
        order = np.argsort(mu[i])
        picked = []
        for j in order:
            if int(j) == int(i): 
                continue
            picked.append(int(j))
            if len(picked) >= K:
                break
        ng[i] = set(picked)
    return ng
