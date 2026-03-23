import numpy as np
import matplotlib.pyplot as plt
import os

os.makedirs("plots", exist_ok=True)


def plot_single_simulation(X1, X2, inside, pi_est, ci_pi):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].scatter(X1[inside],  X2[inside],  s=3, color='steelblue', label='Inside')
    axes[0].scatter(X1[~inside], X2[~inside], s=3, color='tomato',    label='Outside')
    theta = np.linspace(0, np.pi / 2, 300)
    axes[0].plot(np.cos(theta), np.sin(theta), 'k-', linewidth=1.5, label='Quarter circle')
    axes[0].set_xlim(0, 1); axes[0].set_ylim(0, 1)
    axes[0].set_aspect('equal')
    axes[0].set_title(f'Monte Carlo Sampling  (n={len(X1)})')
    axes[0].set_xlabel('$X_1$'); axes[0].set_ylabel('$X_2$')
    axes[0].legend(markerscale=3, fontsize=9)

    axes[1].axvline(np.pi,   color='black',     linewidth=1.5, linestyle='--', label=r'True $\pi$')
    axes[1].axvline(pi_est,  color='steelblue', linewidth=1.5, linestyle='-',  label=r'$\hat{\pi}$')
    axes[1].axvspan(ci_pi[0], ci_pi[1], alpha=0.3, color='steelblue', label='95% CI for $\\pi$')
    axes[1].set_xlim(ci_pi[0] - 0.1, ci_pi[1] + 0.1)
    axes[1].set_yticks([])
    axes[1].set_title('95% Confidence Interval for $\\pi$')
    axes[1].set_xlabel('Value')
    axes[1].legend(fontsize=9)

    plt.tight_layout()
    plt.savefig('plots/q2a_simulation.png', dpi=150, bbox_inches='tight')
    plt.show()


def plot_repeated_simulations(pi_estimates, ci_lower, ci_upper, R):
    contains_pi = (ci_lower <= np.pi) & (ci_upper >= np.pi)
    display_n   = 100

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    idx     = np.arange(display_n)
    covered = contains_pi[:display_n]
    axes[0].hlines(idx[covered],  ci_lower[:display_n][covered],
                   ci_upper[:display_n][covered],
                   colors='steelblue', linewidth=0.9, label='Contains $\\pi$')
    axes[0].hlines(idx[~covered], ci_lower[:display_n][~covered],
                   ci_upper[:display_n][~covered],
                   colors='tomato', linewidth=0.9, label='Misses $\\pi$')
    axes[0].axvline(np.pi, color='black', linewidth=1.2, linestyle='--', label='True $\\pi$')
    axes[0].set_title(f'First {display_n} of {R} Confidence Intervals')
    axes[0].set_xlabel('Value'); axes[0].set_ylabel('Simulation index')
    axes[0].legend(fontsize=9)

    axes[1].hist(pi_estimates, bins=40, color='steelblue',
                 edgecolor='white', linewidth=0.4, density=True)
    axes[1].axvline(np.pi, color='black', linewidth=1.5,
                    linestyle='--', label='True $\\pi$')
    axes[1].axvline(np.mean(pi_estimates), color='tomato', linewidth=1.5,
                    linestyle='-', label=r'Mean $\hat{\pi}$')
    axes[1].set_title(r'Distribution of $\hat{\pi}$ over 1000 Simulations')
    axes[1].set_xlabel(r'$\hat{\pi}$'); axes[1].set_ylabel('Density')
    axes[1].legend(fontsize=9)

    plt.tight_layout()
    plt.savefig('plots/q2b_repeated.png', dpi=150, bbox_inches='tight')
    plt.show()


def plot_inverse_transform(X, n, numerical_integral):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Plot 1: Histogram vs theoretical PDF f(x) = 2x
    x_vals = np.linspace(0, 1, 300)
    axes[0].hist(X, bins=60, density=True, color='steelblue',
                 edgecolor='white', linewidth=0.4, label='Generated samples')
    axes[0].plot(x_vals, 2 * x_vals, 'r-', linewidth=2, label='$f(x) = 2x$')
    axes[0].set_title(f'Histogram vs Theoretical PDF  (n={n})')
    axes[0].set_xlabel('$x$'); axes[0].set_ylabel('Density')
    axes[0].legend(fontsize=9)

    axes[0].annotate(
        f'$\int \hat{{f}}(x)\,dx = {numerical_integral:.6f}$',
        xy=(0.05, 0.90), xycoords='axes fraction',
        fontsize=9,
        bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', edgecolor='gray')
    )

    # Plot 2: Empirical CDF vs theoretical CDF F(x) = x^2
    x_sorted = np.sort(X)
    ecdf     = np.arange(1, n + 1) / n
    axes[1].plot(x_sorted, ecdf, color='steelblue',
                 linewidth=1.2, label='Empirical CDF')
    axes[1].plot(x_vals, x_vals**2, 'r-', linewidth=2,
                 label='$F(x) = x^2$')
    axes[1].set_title('Empirical CDF vs Theoretical CDF')
    axes[1].set_xlabel('$x$'); axes[1].set_ylabel('$F(x)$')
    axes[1].legend(fontsize=9)

    plt.tight_layout()
    plt.savefig('plots/q4b_inverse_transform.png', dpi=150, bbox_inches='tight')
    plt.show()