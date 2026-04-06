import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import keras

from shared.train_utils import setup, transfer_from_pretrained
from shared.checkpoint import find_latest_checkpoint, make_checkpoint_callback
from shared.preprocessing import load_catdog_dataset, IMAGE_SIZE


args, RUN_DIR = setup()

PRETRAINED_MODEL_PATH = "./models/stanford_dogs.keras"
CP_DIR = "./results/checkpoints/exp3"
MODEL_DIR = f"{RUN_DIR}/exp3_model.keras"
LOG_DIR = f"{RUN_DIR}/logs/exp3"

SHAPE = IMAGE_SIZE + (3,)
SKIP_LAYERS = {"entry_conv", "block1_sepconv1", "output"}

EPOCHS = 50
LR = 0.0001

train_set, val_set = load_catdog_dataset("./dataset/PetImages")
path, epoch = find_latest_checkpoint(CP_DIR)

if not path:
    model = transfer_from_pretrained(PRETRAINED_MODEL_PATH, SHAPE, SKIP_LAYERS, LR)
else:
    model = keras.models.load_model(path)

model.fit(
    train_set,
    epochs=EPOCHS,
    initial_epoch=epoch,
    validation_data=val_set,
    callbacks=[
        make_checkpoint_callback(CP_DIR),
        keras.callbacks.TensorBoard(log_dir=LOG_DIR)
    ]
)

model.save(MODEL_DIR)
