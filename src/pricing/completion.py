

# src/pricing/completion.py
from __future__ import annotations
import numpy as np

def completion_lb(inst, mu, node_j: int, unvisited: set[int], duals: np.ndarray) -> float:
    """
    极简安全完成界（下界）：回仓均值 + 未访点的“最小入弧均值” – 未访点对偶
    风险下界取 0（保守）；如有更强 SRI-LB 可在此叠加。
    """
    # 1) j -> depot 的最小均值回程
    back = float(np.min(inst.tt_back[node_j])) if hasattr(inst, "tt_back") else 0.0
    # 2) 未访点引入的最小入弧均值（非常乐观的 LB，但安全）
    rem = 0.0
    if unvisited:
        m_in = np.min(mu[:, list(unvisited)], axis=0)  # (|U|,)
        rem = float(np.sum(m_in))
    # 3) 风险未来下界：0（或你可替换为更强 LB）
    risk_lb_future = 0.0
    # 4) 未访对偶要扣：将来都要“覆盖”
    duals_future = float(np.sum(duals[list(unvisited)])) if unvisited else 0.0
    return back + rem - duals_future + risk_lb_future
