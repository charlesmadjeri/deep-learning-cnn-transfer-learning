import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import keras

from shared.train_utils import setup
from shared.model import make_model
from shared.checkpoint import find_latest_checkpoint, make_checkpoint_callback
from shared.preprocessing import load_stanford_dogs_dataset, IMAGE_SIZE

args, RUN_DIR = setup()

CP_DIR = "./results/checkpoints/pretrain"
MODEL_DIR = "./models/stanford_dogs.keras"
LOG_DIR = f"{RUN_DIR}/logs/pretrain"

os.makedirs("./models", exist_ok=True)

EPOCHS = 50
LR = 0.0001
SHAPE = IMAGE_SIZE + (3,)

train_set, val_set, n_classes = load_stanford_dogs_dataset()
path, epoch = find_latest_checkpoint(CP_DIR)

if (not path):
    model = make_model(SHAPE, n_classes)
    model.compile(
        optimizer=keras.optimizers.Adam(LR),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=[keras.metrics.SparseCategoricalAccuracy(name="acc")]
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