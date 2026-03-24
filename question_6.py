import numpy as np
from numba import njit
from utils import plot_truncated_exponential

@njit
def sample_truncated_exp(n, mu, a, b, seed=42):
    np.random.seed(seed)
    U = np.random.uniform(0, 1, n)
    X = -mu * np.log(np.exp(-a/mu) - U * (np.exp(-a/mu) - np.exp(-b/mu)))
    return X

def run_q6(n=10000, mu=1.0, a=0.5, b=1.5, seed=42):
    X = sample_truncated_exp(n, mu, a, b, seed)
    print("=" * 45)
    print("Question 6: Truncated Exponential Sampling")
    print("=" * 45)
    print(f"  mu={mu}, a={a}, b={b}, n={n}")
    print(f"  Sample mean : {np.mean(X):.6f}")
    print(f"  Sample min  : {np.min(X):.6f}")
    print(f"  Sample max  : {np.max(X):.6f}")
    plot_truncated_exponential(X, mu, a, b, n)

if __name__ == "__main__":
    run_q6()