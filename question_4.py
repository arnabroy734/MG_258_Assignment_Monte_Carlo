# question_4.py
import numpy as np
from scipy.stats import kstest
from numba import njit
from utils import plot_inverse_transform

@njit
def generate_samples(n, seed=42):
    np.random.seed(seed)
    U = np.random.uniform(0, 1, n)
    X = np.sqrt(U)
    return X

def run_part_b(n=10000, seed=42):
    X = generate_samples(n, seed)

    ks_stat, ks_pvalue = kstest(X, lambda x: x**2)

    print("=" * 45)
    print("Part (b): Inverse Transform Sampling")
    print("=" * 45)
    print(f"  Sample size        : {n}")
    print(f"  Sample mean        : {np.mean(X):.6f}")
    print(f"  Theoretical mean   : {2/3:.6f}")
    print(f"  Sample variance    : {np.var(X):.6f}")
    print(f"  Theoretical var    : {1/18:.6f}")
    print(f"  KS statistic       : {ks_stat:.6f}")
    print(f"  KS p-value         : {ks_pvalue:.6f}")

    counts, bin_edges = np.histogram(X, bins=60, density=True)
    bin_widths = np.diff(bin_edges)
    numerical_integral = np.sum(counts * bin_widths)

    print(f"  Numerical integral of histogram : {numerical_integral:.6f}")
    print(f"  Theoretical integral            : 1.000000")

    plot_inverse_transform(X, n, numerical_integral)

if __name__ == "__main__":
    run_part_b(n=10000, seed=42)