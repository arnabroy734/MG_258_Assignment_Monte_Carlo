import numpy as np
from numba import njit, prange
from utils import plot_beta_hist, plot_mu_hist, plot_beta_hist_small, plot_mu_hist_small


@njit
def f(x):
    return x**(-0.5) + x

@njit
def h(x):
    return x**(-0.5)


@njit(parallel=True)
def simulate_control_variate(R, n):
    beta_hat  = np.zeros(R)
    mu_beta   = np.zeros(R)
    mu_1      = np.zeros(R)

    for i in prange(R):
        X      = np.random.uniform(1e-6, 1, n)
        f_vals = np.empty(n)
        h_vals = np.empty(n)

        for j in range(n):
            f_vals[j] = f(X[j])
            h_vals[j] = h(X[j])

        f_bar  = np.mean(f_vals)
        h_bar  = np.mean(h_vals)

        num    = np.sum((f_vals - f_bar) * (h_vals - h_bar))
        denom  = np.sum((h_vals - h_bar)**2)
        b_hat  = num / denom

        beta_hat[i] = b_hat
        mu_beta[i]  = np.mean(f_vals - b_hat  * (h_vals - 2))
        mu_1[i]     = np.mean(f_vals - 1.0    * (h_vals - 2))

    return beta_hat, mu_beta, mu_1


def report(beta_hat, mu_beta, mu_1, n, R):
    true_mu = 2.5
    print(f"  n={n}, R={R}")
    print(f"  --- beta_hat ---")
    print(f"  Mean     : {np.mean(beta_hat):.6f}  (true beta=1)")
    print(f"  Variance : {np.var(beta_hat):.6f}")
    print(f"  --- mu_beta_hat ---")
    print(f"  Mean     : {np.mean(mu_beta):.6f}  (true mu=2.5)")
    print(f"  Variance : {np.var(mu_beta):.6f}")
    print(f"  MSE      : {np.mean((mu_beta - true_mu)**2):.6f}")
    print(f"  --- mu_1 ---")
    print(f"  Mean     : {np.mean(mu_1):.6f}  (true mu=2.5)")
    print(f"  Variance : {np.var(mu_1):.6f}")
    print(f"  MSE      : {np.mean((mu_1 - true_mu)**2):.6f}")


def run_part_b_c(R=10000, n=1000):
    beta_hat, mu_beta, mu_1 = simulate_control_variate(R, n)

    print("=" * 50)
    print("Parts (b) and (c): n=1000, R=10000")
    print("=" * 50)
    report(beta_hat, mu_beta, mu_1, n, R)

    plot_beta_hist(beta_hat, n, R)
    plot_mu_hist(mu_beta, mu_1, n, R)


def run_part_d(R=10000, n=50):
    beta_hat, mu_beta, mu_1 = simulate_control_variate(R, n)

    print("\n" + "=" * 50)
    print("Part (d): n=50, R=10000")
    print("=" * 50)
    report(beta_hat, mu_beta, mu_1, n, R)

    plot_beta_hist_small(beta_hat, n, R)
    plot_mu_hist_small(mu_beta, mu_1, n, R)


if __name__ == "__main__":
    run_part_b_c(R=10000, n=1000)
    run_part_d(R=10000, n=50)