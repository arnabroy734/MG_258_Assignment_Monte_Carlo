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

def plot_envelope():
    x     = np.linspace(-4, 4, 500)
    sigma = 1.0
    M     = np.sqrt(2 * np.pi) * sigma * np.exp(3/4)
 
    p_x   = np.exp(-x**4 / 12)
    Mg_x  = M * (1 / (np.sqrt(2 * np.pi) * sigma)) * np.exp(-x**2 / (2 * sigma**2))
 
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(x, p_x,  color='steelblue', linewidth=2,   label=r'$p(x) \propto \exp(-x^4/12)$')
    ax.plot(x, Mg_x, color='tomato',    linewidth=2,
            linestyle='--', label=r'$M \cdot g(x),\ M = \sqrt{2\pi}\,e^{3/4}$')
    ax.fill_between(x, p_x, Mg_x, alpha=0.15, color='tomato', label='Gap $M g(x) - p(x)$')
    ax.set_title(r'Envelope condition: $p(x) \leq M\cdot g(x)$ for all $x$')
    ax.set_xlabel('$x$'); ax.set_ylabel('Density (unnormalised)')
    ax.legend(fontsize=9)
 
    plt.tight_layout()
    plt.savefig('plots/q5_envelope.png', dpi=150, bbox_inches='tight')
    plt.show()
 
 
def plot_samples_q5(samples, n_samples):
    x      = np.linspace(-4, 4, 500)
    p_x    = np.exp(-x**4 / 12)
    norm_c = np.trapz(p_x, x)
 
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(samples, bins=60, density=True, color='steelblue',
            edgecolor='white', linewidth=0.4, label='Generated samples')
    ax.plot(x, p_x / norm_c, color='tomato', linewidth=2,
            label=r'True $p(x)$ (normalised)')
    ax.set_title(f'Acceptance-Rejection Samples vs Target Density  (n={n_samples})')
    ax.set_xlabel('$x$'); ax.set_ylabel('Density')
    ax.legend(fontsize=9)
 
    plt.tight_layout()
    plt.savefig('plots/q5_samples.png', dpi=150, bbox_inches='tight')
    plt.show()

def plot_truncated_exponential(X, mu, a, b, n):
    x_vals  = np.linspace(a, b, 500)
    
    # Truncated exponential PDF: f(x) = (1/mu)e^{-x/mu} / (e^{-a/mu} - e^{-b/mu})
    pdf     = (1/mu) * np.exp(-x_vals/mu) / (np.exp(-a/mu) - np.exp(-b/mu))

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(X, bins=60, density=True, color='steelblue',
            edgecolor='white', linewidth=0.4, label='Generated samples')
    ax.plot(x_vals, pdf, color='tomato', linewidth=2,
            label=r'True truncated PDF')
    ax.axvline(a, color='gray', linewidth=1.2, linestyle='--', label=f'$a={a}$')
    ax.axvline(b, color='gray', linewidth=1.2, linestyle=':',  label=f'$b={b}$')
    ax.set_title(f'Truncated Exponential$(\\mu={mu})$ on $[{a}, {b}]$  (n={n})')
    ax.set_xlabel('$x$'); ax.set_ylabel('Density')
    ax.legend(fontsize=9)

    plt.tight_layout()
    plt.savefig('plots/q6_truncated_exp.png', dpi=150, bbox_inches='tight')
    plt.show()

def _plot_beta(ax, beta_hat, n, R):
    ax.hist(beta_hat, bins=60, density=True, color='steelblue',
            edgecolor='white', linewidth=0.4)
    ax.axvline(1.0,               color='black', linewidth=1.5,
               linestyle='--', label=r'True $\beta=1$')
    ax.axvline(np.mean(beta_hat), color='tomato', linewidth=1.5,
               linestyle='-',  label=r'Mean $\hat{\beta}$')
    # ax.set_xlim(0.25, 1.25)  
    ax.set_title(f'Distribution of $\\hat{{\\beta}}$  (n={n}, R={R})')
    ax.set_xlabel(r'$\hat{\beta}$'); ax.set_ylabel('Density')
    ax.legend(fontsize=9)
 
 
def _plot_mu(ax, mu_beta, mu_1, n, R):
    bins = 60
    ax.hist(mu_beta, bins=bins, density=True, color='steelblue',
            edgecolor='white', linewidth=0.4, alpha=0.7, label=r'$\hat{\mu}_{\hat{\beta}}$')
    ax.hist(mu_1,    bins=bins, density=True, color='tomato',
            edgecolor='white', linewidth=0.4, alpha=0.7, label=r'$\hat{\mu}_1$')
    # ax.set_xlim(2.0, 3.0)   
    ax.axvline(2.5, color='black', linewidth=1.5, linestyle='--', label=r'True $\mu=2.5$')
    ax.set_title(f'$\\hat{{\\mu}}_{{\\hat{{\\beta}}}}$ vs $\\hat{{\\mu}}_1$  (n={n}, R={R})')
    ax.set_xlabel('Estimate'); ax.set_ylabel('Density')
    ax.legend(fontsize=9)
 
 
def plot_beta_hist(beta_hat, n, R):
    fig, ax = plt.subplots(figsize=(8, 5))
    _plot_beta(ax, beta_hat, n, R)
    plt.tight_layout()
    plt.savefig('plots/q8b_beta_n1000.png', dpi=150, bbox_inches='tight')
    plt.show()
 
 
def plot_mu_hist(mu_beta, mu_1, n, R):
    fig, ax = plt.subplots(figsize=(8, 5))
    _plot_mu(ax, mu_beta, mu_1, n, R)
    plt.tight_layout()
    plt.savefig('plots/q8c_mu_n1000.png', dpi=150, bbox_inches='tight')
    plt.show()
 
 
def plot_beta_hist_small(beta_hat, n, R):
    fig, ax = plt.subplots(figsize=(8, 5))
    _plot_beta(ax, beta_hat, n, R)
    plt.tight_layout()
    plt.savefig('plots/q8d_beta_n50.png', dpi=150, bbox_inches='tight')
    plt.show()
 
 
def plot_mu_hist_small(mu_beta, mu_1, n, R):
    fig, ax = plt.subplots(figsize=(8, 5))
    _plot_mu(ax, mu_beta, mu_1, n, R)
    plt.tight_layout()
    plt.savefig('plots/q8d_mu_n50.png', dpi=150, bbox_inches='tight')
    plt.show()