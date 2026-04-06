"""
Check Slurm job status and pull results locally if complete.

Usage:
    python scripts/check.py --server <ssh-alias>

The --server argument must match a Host entry in your ~/.ssh/config.
"""

import argparse
import subprocess
import sys
import os

parser = argparse.ArgumentParser()
parser.add_argument("--server", required=True, help="SSH host alias from ~/.ssh/config")
args = parser.parse_args()

SERVER = args.server
REMOTE_DIR = "~/DL-Assignment-1"
LOCAL_RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")

# --- Check running jobs ---
print("=== Current jobs ===")
result = subprocess.run(["ssh", SERVER, "squeue --me"], capture_output=True, text=True)
print(result.stdout.strip() or "No jobs currently running.")

# --- Check recent completed jobs ---
print("\n=== Recent job history ===")
result = subprocess.run(["ssh", SERVER, "sacct --format=JobID,JobName,State,Elapsed,End -X"], capture_output=True, text=True)
print(result.stdout.strip())

# --- Always pull output logs and slurm files ---
log_check = subprocess.run(
    ["ssh", SERVER, f"ls -t {REMOTE_DIR}/output_*.txt {REMOTE_DIR}/slurm-*.out 2>/dev/null"],
    capture_output=True, text=True
)
log_files = [l.strip() for l in log_check.stdout.strip().splitlines() if l.strip()]

if log_files:
    print("\nPulling job logs ...")
    os.makedirs(LOCAL_RESULTS_DIR, exist_ok=True)
    # Pull files individually to avoid wildcard expansion issues
    for f in log_files:
        subprocess.run(["scp", "-q", f"{SERVER}:{f}", f"{LOCAL_RESULTS_DIR}/"])

    # Print last 10 epoch summary lines (lines containing val_acc)
    latest_log = log_files[0]
    print(f"\n=== Latest log: {os.path.basename(latest_log)} (last 10 epoch summaries) ===")
    result = subprocess.run(
        ["ssh", SERVER, f"cat {latest_log} | tr '\\r' '\\n' | grep 'val_acc' | tail -10"],
        capture_output=True, text=True
    )
    print(result.stdout.strip())
else:
    print("\nNo job logs found on server.")

# --- Pull results directory if it exists ---
check_results = subprocess.run(
    ["ssh", SERVER, f"test -d {REMOTE_DIR}/results && echo exists"],
    capture_output=True, text=True
)
if "exists" not in check_results.stdout:
    print("\nNo results directory on server yet.")
    sys.exit(0)

answer = input("\nPull results and models from server? (y/n): ").strip().lower()
if answer == "y":
    LOCAL_PROJECT_DIR = os.path.dirname(LOCAL_RESULTS_DIR)

    print(f"Pulling results → {LOCAL_RESULTS_DIR} ...")
    os.makedirs(LOCAL_RESULTS_DIR, exist_ok=True)
    result = subprocess.run([
        "rsync", "-avz", "--progress",
        f"{SERVER}:{REMOTE_DIR}/results/",
        f"{LOCAL_RESULTS_DIR}/",
    ])
    print("Done." if result.returncode == 0 else "rsync failed.")

    # Pull models if they exist
    models_check = subprocess.run(
        ["ssh", SERVER, f"test -d {REMOTE_DIR}/models && echo exists"],
        capture_output=True, text=True
    )
    if "exists" in models_check.stdout:
        LOCAL_MODELS_DIR = os.path.join(LOCAL_PROJECT_DIR, "models")
        os.makedirs(LOCAL_MODELS_DIR, exist_ok=True)
        print(f"Pulling models → {LOCAL_MODELS_DIR} ...")
        subprocess.run([
            "rsync", "-avz", "--progress",
            f"{SERVER}:{REMOTE_DIR}/models/",
            f"{LOCAL_MODELS_DIR}/",
        ])
