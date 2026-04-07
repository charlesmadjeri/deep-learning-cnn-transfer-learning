"""
Run images through the pretrain model (breed prediction)
and the Experiment 4 model (cat vs dog), with visual output.

Usage:
    python scripts/predict.py path/to/image.jpg
    python scripts/predict.py path/to/folder/
    python scripts/predict.py path/to/folder/ --save  # save plot to results/
"""

import sys
import os
import glob
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import keras
from shared.preprocessing import IMAGE_SIZE

# Label order verified against the server with:
#   tfds.builder('stanford_dogs').info.features['label'].names
# Format: synset-breed_name → index matches training labels exactly.
_TFDS_LABELS = [
    "n02085620-chihuahua", "n02085782-japanese_spaniel", "n02085936-maltese_dog",
    "n02086079-pekinese", "n02086240-shih-tzu", "n02086646-blenheim_spaniel",
    "n02086910-papillon", "n02087046-toy_terrier", "n02087394-rhodesian_ridgeback",
    "n02088094-afghan_hound", "n02088238-basset", "n02088364-beagle",
    "n02088466-bloodhound", "n02088632-bluetick", "n02089078-black-and-tan_coonhound",
    "n02089867-walker_hound", "n02089973-english_foxhound", "n02090379-redbone",
    "n02090622-borzoi", "n02090721-irish_wolfhound", "n02091032-italian_greyhound",
    "n02091134-whippet", "n02091244-ibizan_hound", "n02091467-norwegian_elkhound",
    "n02091635-otterhound", "n02091831-saluki", "n02092002-scottish_deerhound",
    "n02092339-weimaraner", "n02093256-staffordshire_bullterrier",
    "n02093428-american_staffordshire_terrier", "n02093647-bedlington_terrier",
    "n02093754-border_terrier", "n02093859-kerry_blue_terrier",
    "n02093991-irish_terrier", "n02094114-norfolk_terrier",
    "n02094258-norwich_terrier", "n02094433-yorkshire_terrier",
    "n02095314-wire-haired_fox_terrier", "n02095570-lakeland_terrier",
    "n02095889-sealyham_terrier", "n02096051-airedale", "n02096177-cairn",
    "n02096294-australian_terrier", "n02096437-dandie_dinmont",
    "n02096585-boston_bull", "n02097047-miniature_schnauzer",
    "n02097130-giant_schnauzer", "n02097209-standard_schnauzer",
    "n02097298-scotch_terrier", "n02097474-tibetan_terrier",
    "n02097658-silky_terrier", "n02098105-soft-coated_wheaten_terrier",
    "n02098286-west_highland_white_terrier", "n02098413-lhasa",
    "n02099267-flat-coated_retriever", "n02099429-curly-coated_retriever",
    "n02099601-golden_retriever", "n02099712-labrador_retriever",
    "n02099849-chesapeake_bay_retriever", "n02100236-german_short-haired_pointer",
    "n02100583-vizsla", "n02100735-english_setter", "n02100877-irish_setter",
    "n02101006-gordon_setter", "n02101388-brittany_spaniel", "n02101556-clumber",
    "n02102040-english_springer", "n02102177-welsh_springer_spaniel",
    "n02102318-cocker_spaniel", "n02102480-sussex_spaniel",
    "n02102973-irish_water_spaniel", "n02104029-kuvasz", "n02104365-schipperke",
    "n02105056-groenendael", "n02105162-malinois", "n02105251-briard",
    "n02105412-kelpie", "n02105505-komondor", "n02105641-old_english_sheepdog",
    "n02105855-shetland_sheepdog", "n02106030-collie", "n02106166-border_collie",
    "n02106382-bouvier_des_flandres", "n02106550-rottweiler",
    "n02106662-german_shepherd", "n02107142-doberman",
    "n02107312-miniature_pinscher", "n02107574-greater_swiss_mountain_dog",
    "n02107683-bernese_mountain_dog", "n02107908-appenzeller",
    "n02108000-entlebucher", "n02108089-boxer", "n02108422-bull_mastiff",
    "n02108551-tibetan_mastiff", "n02108915-french_bulldog",
    "n02109047-great_dane", "n02109525-saint_bernard", "n02109961-eskimo_dog",
    "n02110063-malamute", "n02110185-siberian_husky", "n02110627-affenpinscher",
    "n02110806-basenji", "n02110958-pug", "n02111129-leonberg",
    "n02111277-newfoundland", "n02111500-great_pyrenees", "n02111889-samoyed",
    "n02112018-pomeranian", "n02112137-chow", "n02112350-keeshond",
    "n02112706-brabancon_griffon", "n02113023-pembroke", "n02113186-cardigan",
    "n02113624-toy_poodle", "n02113712-miniature_poodle",
    "n02113799-standard_poodle", "n02113978-mexican_hairless",
    "n02115641-dingo", "n02115913-dhole", "n02116738-african_hunting_dog",
]

# Strip synset prefix (e.g. "n02085620-chihuahua" → "Chihuahua") for display
BREED_NAMES = [s.split("-", 1)[1].replace("_", " ").title() for s in _TFDS_LABELS]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

PRETRAIN_MODEL = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "models", "stanford_dogs.keras"
)
EXP4_MODEL_PATTERN = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "results", "run_*", "exp4_model.keras"
)
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def collect_images(path):
    if os.path.isfile(path):
        return [path]
    return sorted([
        os.path.join(path, f) for f in os.listdir(path)
        if os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS
    ])


def load_image(path):
    img = keras.utils.load_img(path, target_size=IMAGE_SIZE)
    arr = keras.utils.img_to_array(img)  # keep 0-255, model has Rescaling layer
    return np.expand_dims(arr, axis=0)


def load_display_image(path, size=(300, 300)):
    """Load image, resize preserving aspect ratio, pad to square with white."""
    img = keras.utils.load_img(path)
    arr = keras.utils.img_to_array(img).astype("uint8")
    h, w = arr.shape[:2]
    scale = min(size[0] / h, size[1] / w)
    new_h, new_w = int(h * scale), int(w * scale)
    img_resized = keras.utils.load_img(path, target_size=(new_h, new_w))
    arr_resized = keras.utils.img_to_array(img_resized).astype("uint8")
    canvas = np.full((size[0], size[1], 3), 255, dtype="uint8")
    pad_y = (size[0] - new_h) // 2
    pad_x = (size[1] - new_w) // 2
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = arr_resized
    return canvas


def find_exp4_model():
    matches = sorted(glob.glob(EXP4_MODEL_PATTERN))
    return matches[-1] if matches else None


def load_model_with_weights(path, num_classes):
    from shared.model import make_model
    model = make_model(IMAGE_SIZE + (3,), num_classes)
    model.load_weights(path)
    return model


def run_predictions(images_arr, catdog_model, breed_model, top_k=5):
    results = []
    for arr in images_arr:
        # Cat vs Dog
        logit = catdog_model.predict(arr, verbose=0)[0][0]
        prob_dog = float(keras.activations.sigmoid(keras.ops.convert_to_tensor(logit)).numpy())
        prob_cat = 1.0 - prob_dog
        label = "Dog" if prob_dog > 0.5 else "Cat"
        confidence = max(prob_dog, prob_cat)

        # Breed
        logits = breed_model.predict(arr, verbose=0)[0]
        probs = keras.activations.softmax(keras.ops.convert_to_tensor(logits)).numpy()
        top_indices = np.argsort(probs)[::-1][:top_k]
        breeds = [(BREED_NAMES[i] if i < len(BREED_NAMES) else f"Breed {i}", float(probs[i])) for i in top_indices]

        results.append({
            "label": label, "confidence": confidence,
            "prob_cat": prob_cat, "prob_dog": prob_dog,
            "breeds": breeds,
        })
    return results


def plot_results(image_paths, display_images, predictions, save_path=None):
    n = len(image_paths)
    fig, axes = plt.subplots(n, 2, figsize=(12, 4 * n))
    if n == 1:
        axes = [axes]

    for i, (path, display_img, pred) in enumerate(zip(image_paths, display_images, predictions)):
        ax_img, ax_text = axes[i]

        # Left: image with colored border box
        ax_img.imshow(display_img)
        color = "#2ecc71" if pred["label"] == "Dog" else "#e74c3c"
        for spine in ax_img.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(6)
        ax_img.set_xticks([])
        ax_img.set_yticks([])
        ax_img.set_title(
            f"{os.path.basename(path)}\n"
            f"{pred['label']} — {pred['confidence']*100:.1f}%",
            fontsize=10, color=color, fontweight="bold"
        )

        # Right: bar chart of breed probabilities
        breed_names = [b[0] for b in pred["breeds"]]
        breed_probs = [b[1] * 100 for b in pred["breeds"]]
        bars = ax_text.barh(breed_names[::-1], breed_probs[::-1], color="#3498db")
        ax_text.set_xlabel("Probability (%)")
        ax_text.set_title(
            f"Cat: {pred['prob_cat']*100:.1f}%   Dog: {pred['prob_dog']*100:.1f}%",
            fontsize=9
        )
        ax_text.set_xlim(0, 100)
        for bar, val in zip(bars, breed_probs[::-1]):
            ax_text.text(val + 1, bar.get_y() + bar.get_height() / 2,
                         f"{val:.1f}%", va="center", fontsize=8)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved → {save_path}")
    else:
        plt.show()
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path", help="Image file or folder of images")
    parser.add_argument("--save", action="store_true", help="Save plot to results/ instead of displaying")
    args = parser.parse_args()

    image_paths = collect_images(args.path)
    if not image_paths:
        print(f"No images found at: {args.path}")
        sys.exit(1)

    print(f"Found {len(image_paths)} image(s). Loading models...")

    exp4_path = find_exp4_model()
    if not exp4_path:
        print("Experiment 4 model not found.")
        sys.exit(1)
    if not os.path.exists(PRETRAIN_MODEL):
        print(f"Pretrain model not found at {PRETRAIN_MODEL}")
        sys.exit(1)

    catdog_model = load_model_with_weights(exp4_path, num_classes=2)
    breed_model = load_model_with_weights(PRETRAIN_MODEL, num_classes=120)

    print("Running predictions...")
    arrays = [load_image(p) for p in image_paths]
    display_imgs = [load_display_image(p) for p in image_paths]
    predictions = run_predictions(arrays, catdog_model, breed_model)

    for path, pred in zip(image_paths, predictions):
        print(f"\n{os.path.basename(path)}")
        print(f"  Cat vs Dog : {pred['label']} ({pred['confidence']*100:.1f}%)")
        print(f"  Top breed  : {pred['breeds'][0][0]} ({pred['breeds'][0][1]*100:.1f}%)")

    save_path = os.path.join(RESULTS_DIR, "predictions.png") if args.save else None
    plot_results(image_paths, display_imgs, predictions, save_path=save_path)


if __name__ == "__main__":
    main()
