"""
Push project to the compute server and submit a Slurm job.

Usage:
    python scripts/push.py experiment1 --server <ssh-alias>
    python scripts/push.py pretrain    --server <ssh-alias>

The --server argument must match a Host entry in your ~/.ssh/config.
"""

import argparse
import subprocess
import sys
import os

G = "\033[92m"; Y = "\033[93m"; R = "\033[91m"; B = "\033[96m"
BOLD = "\033[1m"; DIM = "\033[2m"; RESET = "\033[0m"
def ok(s):   return f"{G}{BOLD}✔ {s}{RESET}"
def info(s): return f"{B}{s}{RESET}"
def warn(s): return f"{Y}{BOLD}⚠ {s}{RESET}"
def err(s):  return f"{R}{BOLD}✘ {s}{RESET}"

parser = argparse.ArgumentParser()
parser.add_argument("experiment", help="Experiment to run (e.g. experiment1, pretrain)")
parser.add_argument("--server", required=True, help="SSH host alias from ~/.ssh/config")
args = parser.parse_args()

SERVER = args.server
REMOTE_DIR = "~/DL-Assignment-1"
LOCAL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOCAL_ZIP = os.path.join(LOCAL_DIR, "dataset", "kagglecatsanddogs_3367a.zip")

EXPERIMENT = args.experiment
PYTHON_SCRIPT = f"experiments/{EXPERIMENT}.py"

EXCLUDE = [
    "--exclude=dataset/",
    "--exclude=results/",
    "--exclude=pictures/",
    "--exclude=models/",
    "--exclude=__pycache__/",
    "--exclude=*.pyc",
    "--exclude=.git/",
    "--exclude=*.ipynb",
    "--exclude=report.md",
    "--exclude=README.md",
    "--exclude=scripts/",
]

# --- Sync code ---
print(info(f"Syncing code {LOCAL_DIR} → {SERVER}:{REMOTE_DIR} ..."))
rsync_cmd = ["rsync", "-avz", "--progress"] + EXCLUDE + [f"{LOCAL_DIR}/", f"{SERVER}:{REMOTE_DIR}/"]
result = subprocess.run(rsync_cmd)
if result.returncode != 0:
    print(err("rsync failed.")); sys.exit(1)
print(ok("Code synced."))

# --- Upload and extract dataset if not already present on server ---
check_cmd = ["ssh", SERVER, f"test -d {REMOTE_DIR}/dataset/PetImages && echo exists"]
result = subprocess.run(check_cmd, capture_output=True, text=True)
if "exists" in result.stdout:
    print(warn("Dataset already extracted on server, skipping upload."))
else:
    print(info(f"Uploading dataset zip → {SERVER}:{REMOTE_DIR}/dataset/ ..."))
    subprocess.run(["ssh", SERVER, f"mkdir -p {REMOTE_DIR}/dataset"])
    scp_cmd = ["scp", LOCAL_ZIP, f"{SERVER}:{REMOTE_DIR}/dataset/"]
    result = subprocess.run(scp_cmd)
    if result.returncode != 0:
        print(err("Dataset upload failed.")); sys.exit(1)
    print(info("Extracting zip on server ..."))
    unzip_cmd = ["ssh", SERVER, f"cd {REMOTE_DIR}/dataset && unzip -q kagglecatsanddogs_3367a.zip"]
    result = subprocess.run(unzip_cmd)
    if result.returncode != 0:
        print(err("Unzip failed.")); sys.exit(1)
    print(ok("Dataset ready."))

# --- Submit job via inline sbatch ---
print(info(f"\nSubmitting {PYTHON_SCRIPT} on {SERVER} ..."))
sbatch_inline = (
    f"cd {REMOTE_DIR} && sbatch --job-name=dl_{EXPERIMENT} "
    f"--time=0-05:00:00 --ntasks=1 --gres=gpu:1 --cpus-per-task=4 "
    f"--partition=priority --requeue "
    f"--output=output_{EXPERIMENT}_%j.txt "
    f"--wrap='python {PYTHON_SCRIPT} --run-id $SLURM_JOB_ID'"
)
result = subprocess.run(["ssh", SERVER, sbatch_inline], capture_output=True, text=True)
if result.returncode != 0:
    print(err(result.stderr.strip())); sys.exit(1)
print(ok(result.stdout.strip()))
