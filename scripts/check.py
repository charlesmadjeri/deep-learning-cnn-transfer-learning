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

G = "\033[92m"; Y = "\033[93m"; R = "\033[91m"; B = "\033[96m"; C = "\033[96m"
BOLD = "\033[1m"; DIM = "\033[2m"; RESET = "\033[0m"
def ok(s):      return f"{G}{BOLD}✔ {s}{RESET}"
def info(s):    return f"{B}{s}{RESET}"
def section(s): return f"\n{BOLD}{C}{'─'*4} {s} {'─'*4}{RESET}"
def warn(s):    return f"{Y}{BOLD}⚠ {s}{RESET}"
def err(s):     return f"{R}{BOLD}✘ {s}{RESET}"

parser = argparse.ArgumentParser()
parser.add_argument("--server", required=True, help="SSH host alias from ~/.ssh/config")
args = parser.parse_args()

SERVER = args.server
REMOTE_DIR = "~/DL-Assignment-1"
LOCAL_RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")

# --- Check running jobs ---
print(section("Current jobs"))
result = subprocess.run(["ssh", SERVER, "squeue --me"], capture_output=True, text=True)
print(result.stdout.strip() or warn("No jobs currently running."))

# --- Check recent completed jobs ---
print(section("Recent job history"))
result = subprocess.run(["ssh", SERVER, "sacct --format=JobID,JobName,State,Elapsed,End -X"], capture_output=True, text=True)
# Colorize state column
for line in result.stdout.strip().splitlines():
    if "RUNNING" in line:   print(f"{G}{line}{RESET}")
    elif "FAILED" in line:  print(f"{R}{line}{RESET}")
    elif "TIMEOUT" in line: print(f"{Y}{line}{RESET}")
    elif "COMPLETED" in line: print(f"{G}{DIM}{line}{RESET}")
    else:                   print(line)

# --- Always pull output logs and slurm files ---
log_check = subprocess.run(
    ["ssh", SERVER, f"ls -t {REMOTE_DIR}/output_*.txt {REMOTE_DIR}/slurm-*.out 2>/dev/null"],
    capture_output=True, text=True
)
log_files = [l.strip() for l in log_check.stdout.strip().splitlines() if l.strip()]

if log_files:
    print(info("\nPulling job logs ..."))
    os.makedirs(LOCAL_RESULTS_DIR, exist_ok=True)
    for f in log_files:
        subprocess.run(["scp", "-q", f"{SERVER}:{f}", f"{LOCAL_RESULTS_DIR}/"])

    latest_log = log_files[0]
    print(section(f"Latest log: {os.path.basename(latest_log)}"))
    result = subprocess.run(
        ["ssh", SERVER, f"cat {latest_log} | tr '\\r' '\\n' | grep 'val_acc' | tail -10"],
        capture_output=True, text=True
    )
    print(f"{DIM}{result.stdout.strip()}{RESET}")
else:
    print(warn("No job logs found on server."))

# --- Pull results directory if it exists ---
check_results = subprocess.run(
    ["ssh", SERVER, f"test -d {REMOTE_DIR}/results && echo exists"],
    capture_output=True, text=True
)
if "exists" not in check_results.stdout:
    print(warn("No results directory on server yet."))
    sys.exit(0)

answer = input(f"\n{BOLD}Pull results and models from server? (y/n):{RESET} ").strip().lower()
if answer == "y":
    LOCAL_PROJECT_DIR = os.path.dirname(LOCAL_RESULTS_DIR)

    print(info(f"Pulling results → {LOCAL_RESULTS_DIR} ..."))
    os.makedirs(LOCAL_RESULTS_DIR, exist_ok=True)
    result = subprocess.run([
        "rsync", "-avz", "--progress",
        f"{SERVER}:{REMOTE_DIR}/results/",
        f"{LOCAL_RESULTS_DIR}/",
    ])
    print(ok("Done.") if result.returncode == 0 else err("rsync failed."))

    models_check = subprocess.run(
        ["ssh", SERVER, f"test -d {REMOTE_DIR}/models && echo exists"],
        capture_output=True, text=True
    )
    if "exists" in models_check.stdout:
        LOCAL_MODELS_DIR = os.path.join(LOCAL_PROJECT_DIR, "models")
        os.makedirs(LOCAL_MODELS_DIR, exist_ok=True)
        print(info(f"Pulling models → {LOCAL_MODELS_DIR} ..."))
        subprocess.run([
            "rsync", "-avz", "--progress",
            f"{SERVER}:{REMOTE_DIR}/models/",
            f"{LOCAL_MODELS_DIR}/",
        ])
