"""
Plot validation accuracy per epoch for all 4 experiments.

Usage:
    python scripts/plot_results.py
    python scripts/plot_results.py --save  # save to results/accuracy_curves.png
"""

import os
import glob
import argparse
import numpy as np
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")

EXPERIMENTS = {
    "Experiment 1 (scratch)": "exp1",
    "Experiment 2 (freeze all)": "exp2",
    "Experiment 3 (replace first 2 conv)": "exp3",
    "Experiment 4 (replace last 2 conv)": "exp4",
}


def load_val_acc(exp_log_name):
    """Load and merge validation accuracy across all runs for a given experiment."""
    pattern = os.path.join(RESULTS_DIR, "run_*", "logs", exp_log_name, "validation")
    dirs = sorted(glob.glob(pattern))

    if not dirs:
        print(f"  No logs found for {exp_log_name}")
        return [], []

    steps, values = [], []
    for log_dir in dirs:
        ea = EventAccumulator(log_dir)
        ea.Reload()
        tensors = ea.Tensors("epoch_acc")
        for event in tensors:
            steps.append(event.step)
            values.append(float(np.frombuffer(event.tensor_proto.tensor_content, dtype=np.float32)[0]))

    # Sort by step and deduplicate (keep last value for each step)
    combined = sorted(dict(zip(steps, values)).items())
    if not combined:
        return [], []
    steps, values = zip(*combined)
    return list(steps), list(values)


def save_plot(title, filename, experiments_subset):
    """Plot and save a subset of experiments."""
    plt.figure(figsize=(10, 6))
    for label, exp_name in experiments_subset.items():
        steps, values = load_val_acc(exp_name)
        if steps:
            plt.plot(steps, values, label=label, marker="o", markersize=2)
            print(f"  {label}: {len(steps)} epochs, final val_acc: {values[-1]:.4f}")
    plt.xlabel("Epoch")
    plt.ylabel("Validation Accuracy")
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, filename)
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved → {out_path}")


def main():
    # One plot per experiment (individual curves)
    for label, exp_name in EXPERIMENTS.items():
        print(f"\nPlotting {label}...")
        save_plot(
            title=f"Validation Accuracy — {label}",
            filename=f"accuracy_{exp_name}.png",
            experiments_subset={label: exp_name},
        )

    # One combined plot with all 4 experiments
    print("\nPlotting all experiments combined...")
    save_plot(
        title="Validation Accuracy per Epoch — All Experiments",
        filename="accuracy_all.png",
        experiments_subset=EXPERIMENTS,
    )


if __name__ == "__main__":
    main()
