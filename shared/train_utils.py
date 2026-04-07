import os
import argparse

import keras

from shared.model import make_model


def setup():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="local", help="Unique run identifier (use SLURM_JOB_ID)")
    args = parser.parse_args()

    RUN_DIR = f"./results/run_{args.run_id}"
    os.makedirs(RUN_DIR, exist_ok=True)

    return args, RUN_DIR

def transfer_from_pretrained(pretrained_path, shape, skip_layers, lr, freeze=True):
    model = make_model(shape, 2)
    pretrained_model = keras.models.load_model(pretrained_path)

    # copy weights to all layers not being replaced
    for layer in pretrained_model.layers:
        if layer.name not in skip_layers and layer.get_weights():
            fresh_layer = model.get_layer(layer.name)
            fresh_layer.set_weights(layer.get_weights())

    # optionally freeze layers that received pretrained weights
    if freeze:
        for layer in model.layers:
            if layer.name not in skip_layers:
                layer.trainable = False

    model.compile(
        optimizer=keras.optimizers.Adam(lr),
        loss=keras.losses.BinaryCrossentropy(from_logits=True),
        metrics=[keras.metrics.BinaryAccuracy(name="acc")]
    )

    return model