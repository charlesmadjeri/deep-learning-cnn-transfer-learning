import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import keras

from shared.train_utils import setup
from shared.model import make_model
from shared.checkpoint import find_latest_checkpoint, make_checkpoint_callback
from shared.preprocessing import load_catdog_dataset, IMAGE_SIZE

args, RUN_DIR = setup()

DATA_DIR = "./dataset/PetImages"
CP_DIR = "./results/checkpoints/exp1"
MODEL_DIR = f"{RUN_DIR}/exp1_model.keras"
LOG_DIR = f"{RUN_DIR}/logs/exp1"

EPOCHS = 50
LR = 0.0001
SHAPE = IMAGE_SIZE + (3,)
CLASSES = 2

train_set, val_set = load_catdog_dataset(DATA_DIR)
path, epoch = find_latest_checkpoint(CP_DIR)

if (not path):
    model = make_model(SHAPE, CLASSES)
    model.compile(
        optimizer=keras.optimizers.Adam(LR),
        loss=keras.losses.BinaryCrossentropy(from_logits=True),
        metrics=[keras.metrics.BinaryAccuracy(name="acc")]
    )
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