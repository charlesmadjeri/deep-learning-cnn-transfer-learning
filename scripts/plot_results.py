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

G = "\033[92m"; Y = "\033[93m"; R = "\033[91m"; B = "\033[96m"; C = "\033[96m"
BOLD = "\033[1m"; DIM = "\033[2m"; RESET = "\033[0m"
def ok(s):      return f"{G}{BOLD}✔ {s}{RESET}"
def info(s):    return f"{B}{s}{RESET}"
def section(s): return f"\n{BOLD}{C}── {s}{RESET}"
def warn(s):    return f"{Y}⚠ {s}{RESET}"

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")

EXPERIMENTS = {
    "Experiment 1 (scratch)": "exp1",
    "Experiment 2 (freeze all)": "exp2",
    "Experiment 3 (replace first 2 conv)": "exp3",
    "Experiment 4 (replace last 2 conv)": "exp4",
    "Experiment 5 (unfreeze all, warm start)": "exp5",
}


def load_acc(exp_log_name, split="validation"):
    """Load and merge accuracy across all runs for a given experiment and split."""
    pattern = os.path.join(RESULTS_DIR, "run_*", "logs", exp_log_name, split)
    dirs = sorted(glob.glob(pattern))

    if not dirs:
        return [], []

    steps, values = [], []
    for log_dir in dirs:
        ea = EventAccumulator(log_dir, size_guidance={"tensors": 0})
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


def load_val_acc(exp_log_name):
    steps, values = load_acc(exp_log_name, "validation")
    if not steps:
        print(warn(f"  No logs found for {exp_log_name}"))
    return steps, values


def save_plot(title, filename, experiments_subset):
    plt.figure(figsize=(10, 6))
    for label, exp_name in experiments_subset.items():
        steps, values = load_val_acc(exp_name)
        if steps:
            plt.plot(steps, values, label=label, marker="o", markersize=2)
            print(f"  {DIM}{label}{RESET}: {len(steps)} epochs, "
                  f"final val_acc: {G}{BOLD}{values[-1]:.4f}{RESET}")
    plt.xlabel("Epoch")
    plt.ylabel("Validation Accuracy")
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, filename)
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(ok(f"Saved → {out_path}"))


def plot_pretrain():
    print(section("Pretrain (train vs val)"))
    train_steps, train_vals = load_acc("pretrain", "train")
    val_steps, val_vals = load_acc("pretrain", "validation")

    plt.figure(figsize=(10, 6))
    if train_steps:
        plt.plot(train_steps, train_vals, label="Train accuracy", marker="o", markersize=2)
        print(f"  Train: {len(train_steps)} epochs, final acc: {G}{BOLD}{train_vals[-1]:.4f}{RESET}")
    if val_steps:
        plt.plot(val_steps, val_vals, label="Validation accuracy", marker="o", markersize=2)
        print(f"  Val:   {len(val_steps)} epochs, final acc: {G}{BOLD}{val_vals[-1]:.4f}{RESET}")

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Pretrain on Stanford Dogs — Train vs Validation Accuracy")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, "accuracy_pretrain.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(ok(f"Saved → {out_path}"))


def main():
    plot_pretrain()

    for label, exp_name in EXPERIMENTS.items():
        print(section(label))
        save_plot(
            title=f"Validation Accuracy — {label}",
            filename=f"accuracy_{exp_name}.png",
            experiments_subset={label: exp_name},
        )

    print(section("All experiments combined"))
    save_plot(
        title="Validation Accuracy per Epoch — All Experiments",
        filename="accuracy_all.png",
        experiments_subset=EXPERIMENTS,
    )


if __name__ == "__main__":
    main()
