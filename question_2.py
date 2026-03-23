import numpy as np
from numba import njit, prange
from utils import plot_single_simulation, plot_repeated_simulations


@njit
def simulate_single(n, seed):
    np.random.seed(seed)
    X1 = np.random.uniform(0, 1, n)
    X2 = np.random.uniform(0, 1, n)
    Y  = (X1**2 + X2**2 <= 1).astype(np.float64)

    Y_bar  = np.mean(Y)
    s_hat  = np.std(Y) * np.sqrt(n / (n - 1))
    margin = 1.96 * s_hat / np.sqrt(n)

    ci_mu  = (Y_bar - margin, Y_bar + margin)
    ci_pi  = (4 * ci_mu[0], 4 * ci_mu[1])
    pi_est = 4 * Y_bar

    return X1, X2, Y, pi_est, ci_mu, ci_pi


@njit(parallel=True)
def simulate_repeated(R, n):
    pi_estimates = np.zeros(R)
    ci_lower     = np.zeros(R)
    ci_upper     = np.zeros(R)

    for i in prange(R):
        X1 = np.random.uniform(0, 1, n)
        X2 = np.random.uniform(0, 1, n)
        Y  = (X1**2 + X2**2 <= 1).astype(np.float64)

        Y_bar  = np.mean(Y)
        s_hat  = np.std(Y) * np.sqrt(n / (n - 1))
        margin = 1.96 * s_hat / np.sqrt(n)

        pi_estimates[i] = 4 * Y_bar
        ci_lower[i]     = 4 * (Y_bar - margin)
        ci_upper[i]     = 4 * (Y_bar + margin)

    return pi_estimates, ci_lower, ci_upper


def run_part_a(n=1000, seed=42):
    X1, X2, Y, pi_est, ci_mu, ci_pi = simulate_single(n, seed)
    inside = (X1**2 + X2**2 <= 1)

    print("=" * 45)
    print("Part (a): Single simulation  (n=1000)")
    print("=" * 45)
    print(f"  pi estimate     : {pi_est:.6f}")
    print(f"  True pi         : {np.pi:.6f}")
    print(f"  95% CI for mu   : ({ci_mu[0]:.6f}, {ci_mu[1]:.6f})")
    print(f"  95% CI for pi   : ({ci_pi[0]:.6f}, {ci_pi[1]:.6f})")
    print(f"  pi in CI        : {ci_pi[0] <= np.pi <= ci_pi[1]}")

    plot_single_simulation(X1, X2, inside, pi_est, ci_pi)


def run_part_b(R=1000, n=1000):
    pi_estimates, ci_lower, ci_upper = simulate_repeated(R, n)
    contains_pi = (ci_lower <= np.pi) & (ci_upper >= np.pi)

    print("\n" + "=" * 45)
    print("Part (b): Repeated simulations (R=1000)")
    print("=" * 45)
    print(f"  Simulations run          : {R}")
    print(f"  CIs containing true pi   : {np.sum(contains_pi)} / {R}")
    print(f"  Empirical coverage       : {np.sum(contains_pi) / R * 100:.2f}%")
    print(f"  Mean pi estimate         : {np.mean(pi_estimates):.6f}")
    print(f"  Std of pi estimates      : {np.std(pi_estimates):.6f}")

    plot_repeated_simulations(pi_estimates, ci_lower, ci_upper, R)


if __name__ == "__main__":
    run_part_a(n=1000, seed=42)
    run_part_b(R=1000, n=1000)