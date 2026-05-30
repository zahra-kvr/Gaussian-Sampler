import os
import matplotlib.pyplot as plt
import numpy as np

def ensure_report_dir():
    if not os.path.exists("report_results"):
        os.makedirs("report_results")

def plot_exp1(samples, theoretical, support):
    ensure_report_dir()
    plt.figure(figsize=(7, 4.5))
    weights = np.ones_like(samples) / len(samples)
    plt.hist(samples, bins=np.arange(min(support)-0.5, max(support)+1.5, 1), 
             weights=weights, alpha=0.6, label='Empirical', color='skyblue', edgecolor='black')
    plt.plot(support, [theoretical.get(x, 0.0) for x in support], 'ro-', label='Theoretical')
    plt.title("Exp 1: Base Sampler (Empirical vs Theoretical)")
    plt.xlabel("Support Value (x)")
    plt.ylabel("Probability")
    plt.legend()
    plt.grid(True, linestyle=':')
    plt.savefig("report_results/exp1_histogram.png")
    plt.close()

def plot_exp2(depths, empirical, theoretical):
    ensure_report_dir()
    plt.figure(figsize=(7, 4.5))
    plt.plot(depths, empirical, 'bo--', label='Empirical Variance')
    plt.plot(depths, theoretical, 'r^-', label='Theoretical ($s_i^2 / 2\\pi$)')
    plt.title("Exp 2: Variance Growth vs Recursion Depth")
    plt.xlabel("Recursion Depth (i)")
    plt.ylabel("Variance")
    plt.legend()
    plt.grid(True, linestyle=':')
    plt.savefig("report_results/exp2_variance_growth.png")
    plt.close()

def plot_exp3(depths, mlds):
    ensure_report_dir()
    plt.figure(figsize=(7, 4.5))
    plt.plot(depths, mlds, 'mo-', linewidth=2)
    plt.title("Exp 3: Max-Log Distance vs Recursion Depth")
    plt.xlabel("Recursion Depth (i)")
    plt.ylabel("Max-Log Distance")
    plt.grid(True, linestyle=':')
    plt.savefig("report_results/exp3_max_log_distance.png")
    plt.close()

def plot_exp4(centers_data):
    ensure_report_dir()
    plt.figure(figsize=(8, 5))
    for center, samples in centers_data.items():
        weights = np.ones_like(samples) / len(samples)
        unique = np.unique(samples)
        bins = np.arange(min(unique)-0.5, max(unique)+1.5, 1)
        plt.hist(samples, bins=bins, weights=weights, alpha=0.5, label=f"Center = {center}", edgecolor='black')
    plt.title("Exp 4: Shifted Histograms (SampleC)")
    plt.xlabel("Sample Value (x)")
    plt.ylabel("Probability")
    plt.legend()
    plt.grid(True, linestyle=':')
    plt.savefig("report_results/exp4_different_centers.png")
    plt.close()

def plot_exp5(runtimes):
    ensure_report_dir()
    plt.figure(figsize=(7, 4.5))
    plt.hist(runtimes, bins=50, color='grey', alpha=0.7, edgecolor='black')
    plt.title("Exp 5: Execution Runtimes (Constant-Time Verification)")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Frequency")
    plt.grid(True, linestyle=':')
    plt.savefig("report_results/exp5_timing.png")
    plt.close()

def plot_exp6(bounds, tvs, max_logs):
    ensure_report_dir()
    fig, ax1 = plt.subplots(figsize=(7, 4.5))

    color = 'tab:blue'
    ax1.set_xlabel('Truncation Bound (B)')
    ax1.set_ylabel('TV Distance', color=color)
    ax1.plot(bounds, tvs, color=color, marker='o')
    ax1.tick_params(axis='y', labelcolor=color)

    ax2 = ax1.twinx()  
    color = 'tab:red'
    ax2.set_ylabel('Max-Log Distance', color=color)
    ax2.plot(bounds, max_logs, color=color, marker='s', linestyle='--')
    ax2.tick_params(axis='y', labelcolor=color)

    plt.title("Exp 6: Effect of Truncation Bound B on Error")
    fig.tight_layout()
    plt.grid(True, linestyle=':')
    plt.savefig("report_results/exp6_truncation_effect.png")
    plt.close()