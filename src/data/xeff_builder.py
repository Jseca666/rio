from __future__ import annotations
from typing import List, Literal
import numpy as np

def xeff_for_route_last(inst, samples, route: List[int],
                        mode: Literal['start_minus_due','finish_minus_due']='start_minus_due'):
    """Build x_eff for the last customer in the route using arc-level samples.
    route: 0-based customer indices (no depot). depot->first leg uses samples.z0
    """
    assert len(route) >= 1, "route must have >=1 customer"
    N = samples.N
    e, l, s = inst.e, inst.l, inst.s
    z0, z = samples.z0, samples.z  # shapes: (N,n), (N,n,n)

    i1 = route[0]
    arr = z0[:, i1].copy()
    start = np.maximum(arr, e[i1])
    depart = start + s[i1]

    for i_prev, i_cur in zip(route[:-1], route[1:]):
        arr = depart + z[:, i_prev, i_cur]
        start = np.maximum(arr, e[i_cur])
        depart = start + s[i_cur]

    j = route[-1]
    if mode == 'finish_minus_due':
        x_eff = (start + s[j]) - l[j]
    else:
        x_eff = start - l[j]
    return x_eff.astype(float)
