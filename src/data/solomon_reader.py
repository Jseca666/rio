# solomon_reader.py
"""
Solomon VRPTW reader (deterministic part only).

This module only **reads** a Solomon instance (classic TXT format) and builds
deterministic travel-time matrices using Euclidean distance. No stochastic
sampling is included here.

Usage
-----
from solomon_reader import load_solomon_base

inst = load_solomon_base("r101.txt", n_customers=25, round_down=True)
print(inst.n_customers, inst.Q)
print(inst.tt.shape)      # (n, n)
print(inst.tt0.shape)     # (n,)
print(inst.tt_back.shape) # (n,)

Design notes
------------
- The depot is assumed to be the first row (id 0) in the TXT file.
- We optionally "round down to 1 decimal place" (as used in several papers)
  to match deterministic baselines more closely.
- Customer selection is by file order (id 1..n_customers). If you prefer to
  sort by the explicit ID column, set `order_by_id=True`.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple, Optional
import numpy as np
import re
import io
import os


@dataclass
class SolomonBase:
    # Problem size
    n_customers: int

    # Capacity & customer attributes
    Q: float
    q: np.ndarray            # (n,)   demand
    e: np.ndarray            # (n,)   ready time
    l: np.ndarray            # (n,)   due time
    s: np.ndarray            # (n,)   service time

    # Deterministic travel times (Euclidean; speed scaling applied)
    tt0: np.ndarray          # (n,)   depot -> i
    tt: np.ndarray           # (n,n)  i -> j
    tt_back: np.ndarray      # (n,)   i -> depot

    # Coordinates (optional, useful for visualization/region logic)
    coords_all: np.ndarray   # (n+1, 2), including depot as row 0


def _round_down_1_dec(x: np.ndarray) -> np.ndarray:
    """Round **down** to 1 decimal place (vectorized)."""
    return np.floor(x * 10.0) / 10.0


def _parse_solomon_txt(path: str) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Parse classic Solomon TXT files.

    Expected layout (robust to small variations / extra spaces):
    - VEHICLE / CAPACITY section (Q)
    - CUSTOMER table with columns:
        id, x, y, demand, ready_time (e), due_date (l), service_time (s)

    Returns
    -------
    Q : float
    id_arr : (m,) int       # includes depot id (usually 0) + n customers
    xy : (m, 2) float       # coordinates (depot first)
    demand : (m,) float
    ready  : (m,) float
    due    : (m,) float
    service: (m,) float
    """
    ids, xs, ys, dem, ready, due, serv = [], [], [], [], [], [], []
    Q = None

    # Read all non-empty lines (strip trailing newlines/spaces)
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        lines = [ln.strip() for ln in f if ln.strip()]

    # Extract CAPACITY (robust: may appear on same line or next lines)
    for i, ln in enumerate(lines):
        if re.search(r"CAPACITY", ln, re.IGNORECASE):
            nums_here = re.findall(r"[-+]?\d+\.?\d*", ln)
            if nums_here:
                Q = float(nums_here[-1])
                break
            j = i + 1
            while j < len(lines):
                nums = re.findall(r"[-+]?\d+\.?\d*", lines[j])
                if nums:
                    Q = float(nums[-1])
                    break
                j += 1
            break
    if Q is None:
        # Fallback for variants lacking an explicit capacity section
        Q = 1e9

    # Locate CUSTOMER header; otherwise fallback to scanning all numeric rows
    start = None
    for i, ln in enumerate(lines):
        if re.search(r"CUSTOMER", ln, re.IGNORECASE) and i + 1 < len(lines):
            start = i + 2  # skip the header line beneath "CUSTOMER"
            break
    if start is None:
        start = 0

    # Parse rows with at least 7 numeric tokens: id x y demand ready due service
    for ln in lines[start:]:
        toks = re.findall(r"[-+]?\d+\.?\d*", ln)
        if len(toks) < 7:
            continue
        i, x, y, d, r, du, sv = toks[:7]
        ids.append(int(float(i)))
        xs.append(float(x))
        ys.append(float(y))
        dem.append(float(d))
        ready.append(float(r))
        due.append(float(du))
        serv.append(float(sv))

    if not ids:
        raise ValueError(f"Could not parse any CUSTOMER rows from {path!r}.")

    id_arr = np.array(ids, dtype=int)
    xy = np.vstack([np.array(xs), np.array(ys)]).T.astype(np.float64)
    demand = np.array(dem, dtype=np.float64)
    ready = np.array(ready, dtype=np.float64)
    due = np.array(due, dtype=np.float64)
    service = np.array(serv, dtype=np.float64)
    return Q, id_arr, xy, demand, ready, due, service


def _euclid_times(xy: np.ndarray, speed: float = 1.0):
    """
    Build Euclidean travel times (depot->i, i->j, i->depot) with given speed.

    Parameters
    ----------
    xy : (m,2) including depot as the first row.
    speed : float, default 1.0

    Returns
    -------
    tt0 : (n,)      depot -> i
    tt  : (n, n)    i -> j (diagonal = 0)
    tt_back : (n,)  i -> depot
    """
    n_all = xy.shape[0]
    if n_all < 2:
        raise ValueError("xy must include at least depot + 1 customer")
    depot_xy = xy[0]
    cust_xy = xy[1:]
    n = n_all - 1

    # depot -> customer
    tt0 = np.hypot(cust_xy[:, 0] - depot_xy[0], cust_xy[:, 1] - depot_xy[1]) / max(1e-12, speed)

    # customer -> customer
    dx = cust_xy[:, 0, None] - cust_xy[None, :, 0]
    dy = cust_xy[:, 1, None] - cust_xy[None, :, 1]
    tt = np.hypot(dx, dy) / max(1e-12, speed)
    np.fill_diagonal(tt, 0.0)

    # customer -> depot
    tt_back = np.hypot(cust_xy[:, 0] - depot_xy[0], cust_xy[:, 1] - depot_xy[1]) / max(1e-12, speed)
    return tt0.astype(np.float64), tt.astype(np.float64), tt_back.astype(np.float64)


def load_solomon_base(path: str,
                      n_customers: Optional[int] = 25,
                      speed: float = 1.0,
                      round_down: bool = True,
                      order_by_id: bool = False) -> SolomonBase:
    """
    Load a Solomon TXT and build deterministic travel times.

    Parameters
    ----------
    path : str
        Path to the Solomon TXT file.
    n_customers : int | None
        Number of customers to take (by file order, excluding depot).
        If None, take all customers.
    speed : float
        Speed scale for Euclidean times.
    round_down : bool
        If True, round **down** times to 1 decimal place (common in literature).
    order_by_id : bool
        If True, sort rows by the parsed `id` column before truncation.

    Returns
    -------
    SolomonBase
        Deterministic instance with (tt0, tt, tt_back), time windows, demands.
    """
    Q, id_arr, xy, demand, ready, due, service = _parse_solomon_txt(path)

    # Optionally sort by id (depot is usually id 0, kept at first)
    if order_by_id:
        order = np.argsort(id_arr)
        id_arr = id_arr[order]
        xy = xy[order]
        demand = demand[order]
        ready = ready[order]
        due = due[order]
        service = service[order]

    # Determine how many customers to keep
    if n_customers is None:
        n_customers = len(id_arr) - 1
    if n_customers < 1:
        raise ValueError("n_customers must be >= 1")

    # Build a selection index: [0 (depot), 1..n_customers]
    take_idx = np.array([0] + list(range(1, 1 + n_customers)), dtype=int)

    xy_sel = xy[take_idx]
    demand_sel = demand[take_idx]
    ready_sel = ready[take_idx]
    due_sel = due[take_idx]
    service_sel = service[take_idx]

    # Deterministic times
    tt0, tt, tt_back = _euclid_times(xy_sel, speed=speed)
    if round_down:
        tt0 = _round_down_1_dec(tt0)
        tt  = _round_down_1_dec(tt)
        tt_back = _round_down_1_dec(tt_back)

    # Customer attributes (exclude depot)
    q = demand_sel[1:].astype(np.float64)
    e = ready_sel[1:].astype(np.float64)
    l = due_sel[1:].astype(np.float64)
    s = service_sel[1:].astype(np.float64)

    return SolomonBase(
        n_customers=n_customers,
        Q=float(Q),
        q=q, e=e, l=l, s=s,
        tt0=tt0, tt=tt, tt_back=tt_back,
        coords_all=xy_sel.astype(np.float64),
    )

# tt0.shape -> (2,)
# tt.shape  -> (2, 2)
# tt_back.shape -> (2,)
