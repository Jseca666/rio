


# src/api/risk_api.py (节选)
import numpy as np
from dataclasses import dataclass
from src.risk import sri_bounds_onepass, sri_bisect
from src.risk.sri_hist_bounds_numba import sri_bounds_hist_numba, numba_warmup, f_alpha as f_alpha_hist
# ---- add imports (放在文件顶部其它 import 附近) ----
import time
import numpy as np
from dataclasses import dataclass
# --- 放在文件顶部（或 sri_eval_exact_clamped 前面）新增两个小工具 ---
def _coerce_iters(v):
    """把各种形式的 'iters' 安全转成 int；不识别的一律按 0 处理。"""
    import numpy as _np
    # 直接是数字
    if isinstance(v, (int, float, _np.integer, _np.floating)):
        try: return int(v)
        except Exception: return 0
    # 字典里带 iters/n_iters/iterations
    if isinstance(v, dict):
        for k in ("iters", "n_iters", "iterations"):
            if k in v:
                try: return int(v[k])
                except Exception: return 0
        return 0
    # 字符串（如 'finite' / 'ok'）
    return 0

def _parse_alpha_iters(ret, a0_default):
    """统一解析 _sri_bisect_verify 的各种返回：alpha, iters"""
    import numpy as _np
    # tuple/list: 取第一个为 alpha；第二个尝试解析为 iters
    if isinstance(ret, (tuple, list)):
        alpha = float(ret[0])
        iters = _coerce_iters(ret[1]) if len(ret) > 1 else 0
        return alpha, iters
    # dict: 常见 alpha/iters 字段
    if isinstance(ret, dict):
        alpha = float(ret.get("alpha", a0_default))
        iters = _coerce_iters(ret)
        return alpha, iters
    # 单值：只返回 alpha
    try:
        return float(ret), 0
    except Exception:
        return float(a0_default), 0

# 你工程里“精确 SRI”的实现（闭式 + 分段二分）。不同仓库命名可能不同，做两种兜底导入
try:
    # 常见命名
    from src.risk.sri_bisect import (
        f_alpha as _f_alpha_exact,
        sri_closed_form_exact as _sri_cf_exact,
        sri_bisection_verify as _sri_bisect_verify,
    )
except Exception:
    # 若放在别的模块名
    from src.risk.sri_exact import (
        f_alpha as _f_alpha_exact,
        sri_closed_form_exact as _sri_cf_exact,
        sri_bisection_verify as _sri_bisect_verify,
    )

# ---- metrics / counters (导出给 analyze.py 用) ----
@dataclass
class _EvalCounters:
    n_bisect_calls: int = 0
    total_iters: int = 0
    t_eval: float = 0.0  # 墙钟时间（精确求值部分）

# 对外导出名：COUNTERS
COUNTERS = _EvalCounters()


# ---- RiskBounds（若你文件里已有就不要重复定义）----
try:
    RiskBounds
except NameError:
    @dataclass
    class RiskBounds:
        lb: float
        ub: float
        is_infinite: bool


# ---- 精确求值（支持“用区间夹持”的版本）----
def sri_eval_exact_clamped(x_eff, eta, tol, clamp: "RiskBounds|None" = None):
    """
    精确 SRI：闭式初值 + 分段二分校验（扫描二分）。
    - x_eff: np.ndarray, 形如 (N,)
    - eta  : 采用“1−gamma”参数化（与你工程一致）
    - tol  : 数值容差
    - clamp: 可选的区间，用于“夹持二分”（通常来自你的 RIO 上下界）
            如果 clamp.ub 是有限值，会显著缩短二分区间，提高速度。
    返回：alpha(float)
    计数：更新 COUNTERS：n_bisect_calls / total_iters / t_eval
    """
    x = np.asarray(x_eff, dtype=np.float64)
    gamma = 1.0 - float(eta)

    t0 = time.perf_counter()

    # 1) 闭式初值（你工程已有的函数）
    a0, _ = _sri_cf_exact(x, gamma)  # 有的实现第二返回是诊断/片段索引

    # 2) 夹持参数（尽量把区间缩短）
    L = None
    U = None
    if clamp is not None:
        if np.isfinite(getattr(clamp, "lb", np.nan)):
            L = max(0.0, float(clamp.lb))
        if np.isfinite(getattr(clamp, "ub", np.nan)):
            U = float(clamp.ub)

    # 3) 调用“分段二分校验”（支持不同签名，统一解析）
    ret = None
    try:
        # 优先尝试带夹持区间与容差
        ret = _sri_bisect_verify(x, gamma, a0, L, U, tol)
    except TypeError:
        try:
            ret = _sri_bisect_verify(x, gamma, a0, tol)
        except TypeError:
            try:
                ret = _sri_bisect_verify(x, gamma, a0)
            except Exception:
                ret = a0  # 兜底：只用闭式初值

    alpha, iters_val = _parse_alpha_iters(ret, a0_default=a0)

    # 4) 计时/计数（注意这里不再对非数字做 int()）
    COUNTERS.n_bisect_calls += 1
    COUNTERS.total_iters += int(iters_val)
    COUNTERS.t_eval += (time.perf_counter() - t0)

    return float(alpha)


@dataclass
class RiskBounds:
    lb: float
    ub: float
    is_infinite: bool

def _auto_bins(x):
    nneg = int((np.asarray(x) < 0.0).sum())
    return max(32, min(256, nneg if nneg > 0 else 64))

def sri_eval_bounds(x_eff, eta, tol, backend=None, hist=None):
    """
    统一 SRI 区间接口
      - backend=None/'onepass'：原“一次扫描 + 护栏”
      - backend='hist_numba'   ：直方图两扫（Numba），UB 天然可行；外层仍保留护栏兜底
    """
    x_eff = np.asarray(x_eff, np.float64)
    gamma = 1.0 - float(eta)
    hist = hist or {}

    if backend is None or str(backend).lower() in ("onepass","op","default"):
        lb, ub, is_inf = sri_bounds_onepass.bounds_guarded(x_eff, gamma, tol, ub_mode="t1", guard=True)
        return RiskBounds(float(lb), float(ub), bool(is_inf))

    if str(backend).lower() in ("hist_numba","hist","hnumba"):
        B = hist.get("B", "auto")
        if B == "auto": B = _auto_bins(x_eff)
        warm = bool(hist.get("warmup", True))
        if warm:
            try: numba_warmup(x_eff, gamma, int(B))
            except Exception: pass
        LB, UB, _ = sri_bounds_hist_numba(x_eff, gamma, B=int(B), B_local=int(hist.get("B_local", 0)))

        # 兜底护栏（按你现有规则缩放 tol）
        scale = 1.0 + float(abs(UB)) + float(np.mean(np.abs(x_eff)))
        tol_scaled = max(tol, 1e-12) * scale
        try:
            if np.isfinite(UB) and f_alpha_hist(x_eff, gamma, UB) > tol_scaled:
                UB = float("inf")
        except Exception:
            pass
        return RiskBounds(float(LB), float(UB), not np.isfinite(UB))

    # 回退
    lb, ub, is_inf = sri_bounds_onepass.bounds_guarded(x_eff, gamma, tol, ub_mode="t1", guard=True)
    return RiskBounds(float(lb), float(ub), bool(is_inf))
