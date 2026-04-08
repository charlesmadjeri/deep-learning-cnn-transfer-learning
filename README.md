# DL Assignment 1 — Transfer Learning with CNNs

## Project Structure

```
.
├── shared/
│   ├── model.py          # CNN architecture (mini-Xception)
│   ├── preprocessing.py  # Data loading (cats/dogs + Stanford Dogs)
│   ├── checkpoint.py     # Checkpoint save/resume utilities
│   └── train_utils.py    # Shared argparse + run directory setup
├── experiments/
│   ├── experiment1.py    # Train from scratch on cats/dogs
│   ├── pretrain.py       # Train on Stanford Dogs, save model
│   ├── experiment2.py    # Transfer: freeze all conv, replace output
│   ├── experiment3.py    # Transfer: replace first 2 conv + output
│   ├── experiment4.py    # Transfer: replace last 2 conv + output
│   └── experiment5.py    # Transfer: replace output, unfreeze all (warm start)
├── scripts/
│   ├── push.py           # Sync code to server and submit Slurm job
│   └── check.py          # Check job status and pull results locally
├── dataset/
│   ├── kagglecatsanddogs_3367a.zip  # Cats vs Dogs zip (uploaded once by push.py)
│   └── PetImages/                   # Extracted dataset (Cat/ and Dog/)
├── results/              # Created at runtime — checkpoints, logs, models
└── report.md             # Assignment report
```

## Requirements

### Local — full training environment (`dl` env, Python 3.11)
Use this if you want to run training scripts locally (e.g. for debugging):
```bash
conda create -n dl python=3.11
conda activate dl
pip install tensorflow tensorboard matplotlib numpy tensorflow-datasets "setuptools<81"
```

### Server (training)
System Python is used (`/usr/bin/python`, TF 2.14 pre-installed).  
Only missing package:
```bash
pip install tensorflow-datasets --user
```

## Setup

### SSH config (`~/.ssh/config`)
Add an entry for your compute server:
```
Host <your-ssh-alias>
    User <your-username>
    HostName <server-hostname>
    IdentityFile ~/.ssh/<your-key>
    IdentitiesOnly yes
    AddKeysToAgent yes
```

Copy your key to the server once (no more password prompts after this):
```bash
ssh-copy-id -i ~/.ssh/<your-key> <your-username>@<server-hostname>
```

## Workflow

### Submit a job
```bash
python scripts/push.py experiment1 --server <your-ssh-alias>
python scripts/push.py pretrain     --server <your-ssh-alias>
python scripts/push.py experiment2  --server <your-ssh-alias>
```

On first run, `push.py` also uploads and extracts the dataset zip on the server automatically.

### Check status and pull results
```bash
python scripts/check.py --server <your-ssh-alias>
```

### Predict on your own images (bonus)
Runs each image through **Exp1** (scratch), **Exp4** (transfer, last convs replaced), and **Exp5** (full fine-tune) when `exp5_model.keras` is present—useful to compare generalization (e.g. casual photos vs. dataset-style images). Image border and title follow **Exp1**’s prediction.

```bash
python scripts/predict.py path/to/image.jpg          # single image, display plot
python scripts/predict.py path/to/folder/            # all images in folder
python scripts/predict.py path/to/folder/ --save     # save plot to results/predictions.png
```

Requires `results/run_*/exp1_model.keras` and `exp4_model.keras`. After **experiment5** completes and you pull results, `exp5_model.keras` is picked up automatically (newest file by modification time).

### Plot validation accuracy curves
```bash
python scripts/plot_results.py
```
Generates individual plots (`results/accuracy_exp1.png`, etc.) and a combined plot (`results/accuracy_all.png`).

### View training curves (TensorBoard)
```bash
tensorboard --logdir results/
```

## Results

![Validation accuracy per epoch — all experiments](figures/accuracy_all.png)

| Experiment | Strategy | Peak Val. Accuracy |
|---|---|---|
| Experiment 1 | Train from scratch | 95.6% |
| Experiment 2 | Freeze all conv, tune output only | 79.4% |
| Experiment 3 | Replace first 2 conv + output | 82.4% |
| Experiment 4 | Replace last 2 conv + output | 91.5% |

## Experiment Order

1. **`experiment1`** and **`pretrain`** are independent — submit both simultaneously
2. **`experiment2`, `experiment3`, `experiment4`** depend on the pretrained model — submit after `pretrain` completes

```bash
# Step 1 — run in parallel
python scripts/push.py experiment1 --server <your-ssh-alias>
python scripts/push.py pretrain    --server <your-ssh-alias>

# Step 2 — after pretrain completes
python scripts/push.py experiment2 --server <your-ssh-alias>
python scripts/push.py experiment3 --server <your-ssh-alias>
python scripts/push.py experiment4 --server <your-ssh-alias>
```
