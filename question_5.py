import numpy as np
from numba import njit, prange
from utils import plot_envelope, plot_samples_q5


@njit
def log_accept_prob(x):
    return -x**4 / 12 + x**2 / 2 - 3/4


@njit
def acceptance_rejection(n_samples, seed=42):
    np.random.seed(seed)
    samples  = np.empty(n_samples)
    accepted = 0
    total    = 0

    while accepted < n_samples:
        x_star = np.random.normal(0, 1)
        u      = np.random.uniform(0, 1)
        if np.log(u) <= log_accept_prob(x_star):
            samples[accepted] = x_star
            accepted += 1
        total += 1

    return samples, accepted, total


def run_q5(n_samples=10000, seed=42):
    samples, accepted, total = acceptance_rejection(n_samples, seed)

    print("=" * 45)
    print("Question 5: Acceptance-Rejection Sampling")
    print("=" * 45)
    print(f"  Samples generated        : {n_samples}")
    print(f"  Total proposals          : {total}")
    print(f"  Empirical acceptance rate: {accepted / total * 100:.2f}%")
    print(f"  Theoretical accept rate  : {np.exp(-3/4) * 100:.2f}%")

    plot_envelope()
    plot_samples_q5(samples, n_samples)


if __name__ == "__main__":
    run_q5(n_samples=10000, seed=42)