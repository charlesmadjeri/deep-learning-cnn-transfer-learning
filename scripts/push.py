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
    "--exclude=__pycache__/",
    "--exclude=*.pyc",
    "--exclude=.git/",
    "--exclude=*.ipynb",
    "--exclude=report.md",
    "--exclude=README.md",
    "--exclude=scripts/",
]

# --- Sync code ---
print(f"Syncing code {LOCAL_DIR} → {SERVER}:{REMOTE_DIR} ...")
rsync_cmd = ["rsync", "-avz", "--progress"] + EXCLUDE + [f"{LOCAL_DIR}/", f"{SERVER}:{REMOTE_DIR}/"]
result = subprocess.run(rsync_cmd)
if result.returncode != 0:
    print("rsync failed.")
    sys.exit(1)

# --- Upload and extract dataset if not already present on server ---
check_cmd = ["ssh", SERVER, f"test -d {REMOTE_DIR}/dataset/PetImages && echo exists"]
result = subprocess.run(check_cmd, capture_output=True, text=True)
if "exists" in result.stdout:
    print("\nDataset already extracted on server, skipping upload.")
else:
    print(f"\nCreating dataset directory and uploading zip → {SERVER}:{REMOTE_DIR}/dataset/ ...")
    subprocess.run(["ssh", SERVER, f"mkdir -p {REMOTE_DIR}/dataset"])
    scp_cmd = ["scp", LOCAL_ZIP, f"{SERVER}:{REMOTE_DIR}/dataset/"]
    result = subprocess.run(scp_cmd)
    if result.returncode != 0:
        print("Dataset upload failed.")
        sys.exit(1)
    print("Extracting zip on server ...")
    unzip_cmd = ["ssh", SERVER, f"cd {REMOTE_DIR}/dataset && unzip -q kagglecatsanddogs_3367a.zip"]
    result = subprocess.run(unzip_cmd)
    if result.returncode != 0:
        print("Unzip failed.")
        sys.exit(1)
    print("Dataset ready.")

# --- Submit job via inline sbatch ---
print(f"\nSubmitting {PYTHON_SCRIPT} on {SERVER} ...")
sbatch_inline = (
    f"cd {REMOTE_DIR} && sbatch --job-name=dl_{EXPERIMENT} "
    f"--time=0-05:00:00 --ntasks=1 --gres=gpu:1 --cpus-per-task=4 "
    f"--partition=priority --requeue "
    f"--output=output_{EXPERIMENT}_%j.txt "
    f"--wrap='python {PYTHON_SCRIPT} --run-id $SLURM_JOB_ID'"
)
result = subprocess.run(["ssh", SERVER, sbatch_inline], capture_output=True, text=True)
print(result.stdout.strip())
if result.returncode != 0:
    print(f"Error: {result.stderr.strip()}")
    sys.exit(1)
