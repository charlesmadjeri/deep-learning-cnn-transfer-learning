import os
import keras
import tensorflow as tf
from keras import layers
from tensorflow import data as tf_data


IMAGE_SIZE = (180, 180)
BATCH_SIZE = 64


def load_catdog_dataset(data_dir):
    num_skipped = 0
    for folder_name in ("Cat", "Dog"):
        folder_path = os.path.join(data_dir, folder_name)
        for fname in os.listdir(folder_path):
            fpath = os.path.join(folder_path, fname)
            try:
                fobj = open(fpath, "rb")
                is_jfif = b"JFIF" in fobj.peek(10)
            finally:
                fobj.close()
            if not is_jfif:
                num_skipped += 1
                os.remove(fpath)
    print(f"Deleted {num_skipped} corrupted images.")

    augmentation = [layers.RandomFlip("horizontal"), layers.RandomRotation(0.1)]

    def augment(images):
        for layer in augmentation:
            images = layer(images)
        return images

    train_ds, val_ds = keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=0.2,
        subset="both",
        seed=1337,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
    )
    train_ds = train_ds.map(
        lambda img, label: (augment(img), label),
        num_parallel_calls=tf_data.AUTOTUNE,
    ).prefetch(tf_data.AUTOTUNE)
    val_ds = val_ds.prefetch(tf_data.AUTOTUNE)
    return train_ds, val_ds


def load_stanford_dogs_dataset():
    import tensorflow_datasets as tfds

    def preprocess(sample):
        image = tf.image.resize(sample["image"], IMAGE_SIZE)
        label = sample["label"]
        return image, label


    (train_raw, val_raw), info = tfds.load(
        "stanford_dogs",
        split=["train", "test"],
        with_info=True,
        as_supervised=False,
    )
    num_classes = info.features["label"].num_classes

    augmentation = [layers.RandomFlip("horizontal"), layers.RandomRotation(0.1)]

    def augment(images):
        for layer in augmentation:
            images = layer(images)
        return images

    train_ds = (
        train_raw.map(preprocess, num_parallel_calls=tf_data.AUTOTUNE)
        .map(lambda img, label: (augment(img), label), num_parallel_calls=tf_data.AUTOTUNE)
        .batch(BATCH_SIZE)
        .prefetch(tf_data.AUTOTUNE)
    )
    val_ds = (
        val_raw.map(preprocess, num_parallel_calls=tf_data.AUTOTUNE)
        .batch(BATCH_SIZE)
        .prefetch(tf_data.AUTOTUNE)
    )
    return train_ds, val_ds, num_classes
