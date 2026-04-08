"""
Run images through Experiment 1 (scratch), Experiment 4 (transfer), and
Experiment 5 (full fine-tune) cat/dog heads side by side.

If `results/run_*/exp5_model.keras` is present after training, the plot and
terminal output include Exp5; otherwise only Exp1 and Exp4 are shown.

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

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import keras
from shared.preprocessing import IMAGE_SIZE

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

Y = "\033[93m"
BOLD = "\033[1m"
RESET = "\033[0m"


def warn(s):
    return f"{Y}{BOLD}⚠ {s}{RESET}"

PRETRAIN_MODEL = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "models", "stanford_dogs.keras"
)
EXP1_MODEL_PATTERN = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "results", "run_*", "exp1_model.keras"
)
EXP4_MODEL_PATTERN = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "results", "run_*", "exp4_model.keras"
)
EXP5_MODEL_PATTERN = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "results", "run_*", "exp5_model.keras"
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


def find_model(pattern):
    matches = glob.glob(pattern)
    if not matches:
        return None
    return max(matches, key=os.path.getmtime)


def load_model_with_weights(path, num_classes):
    from shared.model import make_model
    model = make_model(IMAGE_SIZE + (3,), num_classes)
    model.load_weights(path)
    return model


def catdog_predict(arr, model):
    logit = model.predict(arr, verbose=0)[0][0]
    prob_dog = float(keras.activations.sigmoid(keras.ops.convert_to_tensor(logit)).numpy())
    prob_cat = 1.0 - prob_dog
    label = "Dog" if prob_dog > 0.5 else "Cat"
    return {"label": label, "confidence": max(prob_cat, prob_dog),
            "prob_cat": prob_cat, "prob_dog": prob_dog}


def run_predictions(images_arr, exp1_model, exp4_model, exp5_model=None):
    results = []
    for arr in images_arr:
        exp1 = catdog_predict(arr, exp1_model)
        exp4 = catdog_predict(arr, exp4_model)
        exp5 = catdog_predict(arr, exp5_model) if exp5_model else None
        results.append({"exp1": exp1, "exp4": exp4, "exp5": exp5})
    return results


def _catdog_bar(ax, pred, title):
    colors = ["#e74c3c", "#2ecc71"]
    bars = ax.barh(["Cat", "Dog"], [pred["prob_cat"] * 100, pred["prob_dog"] * 100],
                   color=colors)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Probability (%)")
    label_color = "#2ecc71" if pred["label"] == "Dog" else "#e74c3c"
    ax.set_title(f"{title}\n{pred['label']} — {pred['confidence']*100:.1f}%",
                 fontsize=9, color=label_color, fontweight="bold")
    for bar, val in zip(bars, [pred["prob_cat"] * 100, pred["prob_dog"] * 100]):
        ax.text(val + 1, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%", va="center", fontsize=8)


def plot_results(image_paths, display_images, predictions, save_path=None):
    n = len(image_paths)
    has_exp5 = any(p["exp5"] is not None for p in predictions)
    ncols = 4 if has_exp5 else 3
    width_ratios = [2, 1, 1, 1] if has_exp5 else [2, 1, 1]
    fig, axes = plt.subplots(n, ncols, figsize=(4 * ncols + 2, 4 * n),
                             gridspec_kw={"width_ratios": width_ratios})
    if n == 1:
        axes = [axes]

    for i, (path, display_img, pred) in enumerate(zip(image_paths, display_images, predictions)):
        ax_img  = axes[i][0]
        ax_exp1 = axes[i][1]
        ax_exp4 = axes[i][2]
        ax_exp5 = axes[i][3] if has_exp5 else None

        # Col 1: image with border colored by exp1
        color = "#2ecc71" if pred["exp1"]["label"] == "Dog" else "#e74c3c"
        ax_img.imshow(display_img)
        for spine in ax_img.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(6)
        ax_img.set_xticks([])
        ax_img.set_yticks([])
        label_color = color
        ax_img.set_title(
            f"{os.path.basename(path)}\n{pred['exp1']['label']} — {pred['exp1']['confidence']*100:.1f}%",
            fontsize=8, color=label_color, fontweight="bold"
        )

        _catdog_bar(ax_exp1, pred["exp1"], "Exp1 (scratch)")
        _catdog_bar(ax_exp4, pred["exp4"], "Exp4 (transfer)")
        if has_exp5 and pred["exp5"]:
            _catdog_bar(ax_exp5, pred["exp5"], "Exp5 (warm start)")

    title = "Predictions — Exp1 vs Exp4 vs Exp5" if has_exp5 else "Predictions — Exp1 vs Exp4"
    plt.suptitle(title, fontsize=13, fontweight="bold", y=1.0)
    plt.tight_layout(rect=[0, 0, 1, 0.98])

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

    exp1_path = find_model(EXP1_MODEL_PATTERN)
    exp4_path = find_model(EXP4_MODEL_PATTERN)
    if not exp1_path:
        print("Experiment 1 model not found.")
        sys.exit(1)
    if not exp4_path:
        print("Experiment 4 model not found.")
        sys.exit(1)

    exp1_model = load_model_with_weights(exp1_path, num_classes=2)
    exp4_model = load_model_with_weights(exp4_path, num_classes=2)

    exp5_path = find_model(EXP5_MODEL_PATTERN)
    exp5_model = load_model_with_weights(exp5_path, num_classes=2) if exp5_path else None
    if exp5_model:
        print("Exp5 model found — comparing with Exp1 and Exp4.")
    else:
        print(warn(
            "No exp5_model.keras under results/run_*/ — run `check.py` to pull "
            "results after experiment5 finishes."
        ))

    print("Running predictions...")
    arrays = [load_image(p) for p in image_paths]
    display_imgs = [load_display_image(p) for p in image_paths]
    predictions = run_predictions(arrays, exp1_model, exp4_model, exp5_model)

    GREEN = "\033[32m"; RED = "\033[31m"; BOLD = "\033[1m"
    DIM = "\033[2m"; RESET = "\033[0m"

    def fmt(p):
        color = GREEN if p["label"] == "Dog" else RED
        return f"{color}{BOLD}{p['label']}{RESET} {DIM}({p['confidence']*100:.1f}%){RESET}"

    print()
    for path, pred in zip(image_paths, predictions):
        print(f"{BOLD}{os.path.basename(path)}{RESET}")
        print(f"  Exp1 (scratch)   : {fmt(pred['exp1'])}")
        print(f"  Exp4 (transfer)  : {fmt(pred['exp4'])}")
        if pred["exp5"]:
            print(f"  Exp5 (warm start): {fmt(pred['exp5'])}")
        print()

    if exp5_model and predictions:
        n = len(predictions)
        with_exp1_4 = sum(
            1 for p in predictions if p["exp4"]["label"] == p["exp1"]["label"]
        )
        with_exp1_5 = sum(
            1 for p in predictions if p["exp5"]["label"] == p["exp1"]["label"]
        )
        exp4_exp5_same = sum(
            1 for p in predictions if p["exp4"]["label"] == p["exp5"]["label"]
        )
        print(f"{BOLD}Summary ({n} image(s)){RESET}")
        print(
            f"  Same label as Exp1 — Exp4: {with_exp1_4}/{n}, "
            f"Exp5: {with_exp1_5}/{n}  |  Exp4 vs Exp5 agree: {exp4_exp5_same}/{n}"
        )
        print()

    save_path = os.path.join(RESULTS_DIR, "predictions.png") if args.save else None
    plot_results(image_paths, display_imgs, predictions, save_path=save_path)


if __name__ == "__main__":
    main()
