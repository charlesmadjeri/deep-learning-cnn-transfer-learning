import os
import glob
import keras


def find_latest_checkpoint(checkpoint_dir):
    """Returns (path, epoch) of the latest checkpoint, or (None, 0) if none exist."""
    checkpoints = glob.glob(os.path.join(checkpoint_dir, "checkpoint_epoch_*.keras"))
    if not checkpoints:
        return None, 0
    epochs_found = [
        int(os.path.basename(p).replace("checkpoint_epoch_", "").replace(".keras", ""))
        for p in checkpoints
    ]
    latest_epoch = max(epochs_found)
    latest_path = os.path.join(checkpoint_dir, f"checkpoint_epoch_{latest_epoch}.keras")
    return latest_path, latest_epoch


def make_checkpoint_callback(checkpoint_dir):
    """Returns a Keras callback that saves a checkpoint after every epoch."""
    os.makedirs(checkpoint_dir, exist_ok=True)
    return keras.callbacks.ModelCheckpoint(
        filepath=os.path.join(checkpoint_dir, "checkpoint_epoch_{epoch}.keras"),
        save_freq="epoch",
    )
