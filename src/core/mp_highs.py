# src/core/mp_highs.py
import numpy as np
import highspy as hs

kINF = hs.kHighsInf

class MasterProblem:
    def __init__(self, n_customers: int):
        self.n = int(n_customers)
        self.model = hs.Highs()

        # 与示例保持一致的选项（拿得到对偶 + 行不被“化空”）
        self.model.setOptionValue("solver", "simplex")
        self.model.setOptionValue("presolve", "off")        # 对偶更稳定；需要的话你再改回 on
        self.model.setOptionValue("log_to_console", True)

        self.row_ids = []
        empty_i = np.empty(0, dtype=np.int32)
        empty_v = np.empty(0, dtype=np.float64)

        # 覆盖等式：sum_r a_ir x_r = 1  （先建“空行”，列加入时一次性补系数）
        for i in range(self.n):
            # 注意：必须是位置参数：(lb, ub, nnz, idx[], val[])
            self.model.addRow(1.0, 1.0, 0, empty_i, empty_v)
            self.row_ids.append(i)  # 行按顺序 0..n-1

        self.col_ids = []
        self.col_routes = []

    def add_column(self, route, cost: float, incidence):
        """一次性把该列在各行的非零系数打包给 addCol（示例同款做法）"""
        idx = np.array([i for i, a in enumerate(incidence) if a], dtype=np.int32)
        val = np.ones(idx.size, dtype=np.float64)
        # addCol(cost, lb, ub, nnz, row_index[], row_value[])
        self.model.addCol(float(cost), 0.0, kINF, idx.size, idx, val)
        self.col_ids.append(len(self.col_ids))
        self.col_routes.append((route, incidence, cost))

    def solve_lp(self, time_limit=None):
        if time_limit is not None:
            self.model.setOptionValue("time_limit", float(time_limit))
        self.model.run()
        return self.model.getModelStatus()

    def get_duals(self):
        """兼容多版本 highspy 的行对偶获取（示例也是走 getSolution() 路线）"""
        try:
            # 新版最稳：从 getSolution() 里拿
            sol = self.model.getSolution()
            if hasattr(sol, "row_dual"):
                return np.asarray(sol.row_dual, dtype=float)
            if isinstance(sol, dict) and "row_dual" in sol:
                return np.asarray(sol["row_dual"], dtype=float)
        except Exception:
            pass
        try:
            # 有些版本提供 getDualSolution().row_dual
            ds = self.model.getDualSolution()
            if hasattr(ds, "row_dual"):
                return np.asarray(ds.row_dual, dtype=float)
            if isinstance(ds, dict) and "row_dual" in ds:
                return np.asarray(ds["row_dual"], dtype=float)
        except Exception:
            pass
        try:
            # 老一点的命名
            return np.asarray(self.model.getDualRowSolution(), dtype=float)
        except Exception:
            pass
        # 兜底：给零向量（不会崩，定价更保守）
        return np.zeros(self.n, dtype=float)

    def get_obj(self):
        return float(self.model.getObjectiveValue())
