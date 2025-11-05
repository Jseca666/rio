import numpy as np
import matplotlib.pyplot as plt
import math


# --- 1. 数据生成与核心函数 ---

def generate_case3_data(N=200, p_pos=0.6, eta=0.4, root_loc=0.5, seed=0):
    """
    生成一组符合 Case III 特征的样本数据
    - eta > p (初始下降)
    - alpha1 > delta (根不在首段)
    """
    rng = np.random.default_rng(seed)

    # 确保 eta > p
    p_actual = p_pos if p_pos < eta else eta - 0.1
    n_pos = int(N * p_actual)
    n_neg = N - n_pos

    # 生成负样本 Y = -x > 0
    delta = rng.uniform(0.5, 1.5)
    A = delta + rng.uniform(3.0, 8.0)

    y_samples = delta + (A - delta) * rng.beta(2, 5, size=n_neg)

    # 为了让根大致落在 root_loc * (A-delta) 的位置，反推正样本均值 mu_pos
    target_alpha = delta + root_loc * (A - delta)
    temp_f = np.mean(np.maximum(target_alpha - y_samples, 0.0)) * (n_neg / N) - eta * target_alpha
    mu_pos_target = -temp_f

    x_pos = rng.gamma(2, mu_pos_target / 2, size=n_pos)

    x = np.concatenate([-y_samples, x_pos])
    rng.shuffle(x)
    return x, 1 - eta


# --- 修正后的 f_alpha 函数 ---
def f_alpha(x, gamma, alpha):
    """计算真实的 f(alpha) 值，能够正确处理 alpha 是标量或数组的情况"""
    eta = 1.0 - gamma

    # 确保 x 是一个列向量，alpha 是一个行向量，以便正确广播
    x_col = x[:, np.newaxis]

    # np.maximum 会广播 (N, 1) + (k,) => (N, k)
    # np.mean(axis=0) 会沿着 N 个样本的维度求均值，得到 (k,) 的结果
    f_vals = np.mean(np.maximum(x_col + alpha, 0.0), axis=0) - eta * alpha

    return f_vals


def find_root_bisection(x, gamma, low, high, tol=1e-12):
    """用二分法精确求解根"""
    fl, fh = f_alpha(x, gamma, low), f_alpha(x, gamma, high)
    if fl * fh > 0:
        return (low + high) / 2

    for _ in range(100):
        mid = (low + high) / 2
        fm = f_alpha(x, gamma, mid)
        if abs(fm) < tol or (high - low) / 2 < tol:
            return mid
        if fl * fm < 0:
            high = mid
        else:
            low, fl = mid, fm
    return (low + high) / 2


# --- 2. 绘图主函数 (无需修改) ---

def plot_sri_function(x, gamma):
    """绘制 f(alpha) 的图像并标注关键点"""

    eta = 1.0 - gamma
    y_samples = -x[x < 0]
    y_samples = y_samples[y_samples > 0]

    if y_samples.size == 0:
        print("数据中没有负样本，无法绘制 Case III 图像。")
        return

    delta = np.min(y_samples)
    A = np.max(y_samples)

    p = (x > 0).mean()
    mu_pos = x[x > 0].mean() if p > 0 else 0.0

    alpha_star = find_root_bisection(x, gamma, delta, A)

    q = eta - p
    if q > 0 and q < y_samples.size / x.size:
        target_rank = math.ceil(x.size * q - (x >= 0).sum())
        if target_rank > 0 and target_rank <= y_samples.size:
            alpha_min = np.partition(y_samples, target_rank - 1)[target_rank - 1]
        else:
            alpha_min = A
    else:
        alpha_min = 0 if q <= 0 else A

    f_delta = f_alpha(x, gamma, delta)
    pi_delta = np.mean(np.isclose(y_samples, delta))
    s_delta = p + pi_delta - eta

    alpha_range = np.linspace(0, A * 1.1, 500)
    f_values = f_alpha(x, gamma, alpha_range)

    plt.figure(figsize=(14, 8))
    plt.plot(alpha_range, f_values, label='$f(\\alpha)$', linewidth=2.5, color='blue')
    plt.axhline(0, color='black', linestyle='--', linewidth=1, label='$y=0$')
    plt.plot(y_samples, f_alpha(x, gamma, y_samples), 'o', color='gray', markersize=4, alpha=0.6,
             label='Kinks ($-x_i$)')

    tangent_x_range = np.linspace(delta, A * 1.1, 100)
    tangent_y = f_delta + s_delta * (tangent_x_range - delta)
    tangent_root = delta - f_delta / s_delta if s_delta < 0 else -1
    plot_limit_idx = int(np.searchsorted(tangent_x_range, tangent_root)) if tangent_root > delta else len(
        tangent_x_range)
    plt.plot(tangent_x_range[:plot_limit_idx + 1], tangent_y[:plot_limit_idx + 1], 'r--', linewidth=1.5,
             label=f'Tangent at $\\delta$ (slope={s_delta:.2f})')

    plt.plot(alpha_star, 0, '*', color='red', markersize=15, markeredgecolor='black',
             label=f'True Root $\\alpha^* \\approx$ {alpha_star:.4f}')
    plt.plot(alpha_min, f_alpha(x, gamma, alpha_min), 'X', color='green', markersize=12, markeredgecolor='black',
             label=f'Min Point $\\alpha_{{min}} \\approx$ {alpha_min:.4f}')
    plt.plot(delta, f_delta, 'D', color='purple', markersize=10, markeredgecolor='black',
             label=f'First Kink $\\delta \\approx$ {delta:.4f}')

    plt.title('$f(\\alpha) = \\frac{1}{N}\\sum(x_i+\\alpha)^+ - \\eta\\alpha$ -- Piecewise Linear & Convex Function',
              fontsize=16)
    plt.xlabel('$\\alpha$', fontsize=14)
    plt.ylabel('$f(\\alpha)$', fontsize=14)
    plt.grid(True, which='both', linestyle=':', linewidth=0.5)
    plt.legend(fontsize=12)
    plt.ylim(min(f_values) - 0.1 * abs(min(f_values)), max(f_values) * 1.1)
    plt.xlim(-0.05 * A, A * 1.1)

    plt.show()


# --- 3. 主程序入口 (无需修改) ---
if __name__ == '__main__':
    N_SAMPLES = 500
    P_POSITIVE = 0.7
    ETA = 0.4
    ROOT_LOCATION = 0.6
    SEED = 42

    sample_x, sample_gamma = generate_case3_data(
        N=N_SAMPLES,
        p_pos=P_POSITIVE,
        eta=ETA,
        root_loc=ROOT_LOCATION,
        seed=SEED
    )

    plot_sri_function(sample_x, sample_gamma)