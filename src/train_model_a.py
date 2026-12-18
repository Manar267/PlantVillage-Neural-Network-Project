#!/usr/bin/env python3
"""Train Model A: a custom CNN built from scratch on the PlantVillage split.

Sized so one run finishes well under 30 minutes on a free Colab GPU:

    Conv2D(32) -> BN -> ReLU -> MaxPool   (224 -> 112)
    Conv2D(64) -> BN -> ReLU -> MaxPool   (112 -> 56)
    Conv2D(128) -> BN -> ReLU -> MaxPool  (56 -> 28)
    Conv2D(256) -> BN -> ReLU -> MaxPool  (28 -> 14)
    GlobalAveragePooling -> Dropout(0.4) -> Dense(classes, softmax)

Data comes from the existing processed split (``data/processed/train.csv`` and
``validation.csv``) through the same preprocessing code the rest of the project
uses: ``preprocess_image`` and ``create_dataset`` from ``src/data.py``, which
decode, cast to float32 (0-1) and resize to the size recorded in
``preprocessing_info.json``. Nothing here invents a resize or a rescale.

Training only: the two augmentations from ``src/data.py`` (random rotation and
random zoom), the class weights from ``class_weights.json`` as sample weights,
and early stopping on ``val_loss`` with ``restore_best_weights``.

Outputs: ``models/model_a.keras``, ``experiments/model_a_history.csv`` and
``results/figures/model_a_curves.png``.

Usage
-----
    python src/train_model_a.py --dataset-root /content/PlantVillage
    python src/train_model_a.py --dataset-root data/raw/PlantVillage --epochs 20
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import tensorflow as tf  # noqa: E402

tf.get_logger().setLevel("ERROR")

DEFAULT_TRAIN_CSV = "data/processed/train.csv"
DEFAULT_VAL_CSV = "data/processed/validation.csv"
DEFAULT_LABEL_CLASSES = "data/processed/label_classes.json"
DEFAULT_CLASS_WEIGHTS = "data/processed/class_weights.json"
DEFAULT_PREPROCESSING_INFO = "data/processed/preprocessing_info.json"
DEFAULT_DATASET_ROOT = "data/raw/PlantVillage"
DEFAULT_MODEL_OUT = "models/model_a.keras"
DEFAULT_HISTORY_OUT = "experiments/model_a_history.csv"
DEFAULT_CURVES_OUT = "results/figures/model_a_curves.png"
DEFAULT_SEED = 42


def abspath(path: str) -> str:
    path = os.path.expanduser(str(path))
    return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)


def load_training_pipeline():
    """Load the real preprocessing module from ``src/data.py``.

    ``src/data/`` is a stub package that shadows ``src/data.py``, so the file is
    loaded by path. Training and evaluation therefore share one definition of
    decoding, scaling and resizing.
    """
    import importlib.util

    candidates = [
        os.path.join(PROJECT_ROOT, "src", "data.py"),
        os.path.join(PROJECT_ROOT, "src", "data", "preprocessing.py"),
    ]
    required = (
        "preprocess_image",
        "create_dataset",
        "create_augmented_weighted_train_dataset",
        "IMG_SIZE",
        "BATCH_SIZE",
    )
    problems = []
    for candidate in candidates:
        if not os.path.isfile(candidate):
            problems.append(f"{candidate}: not found")
            continue
        spec = importlib.util.spec_from_file_location("plantvillage_training_data", candidate)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        try:
            spec.loader.exec_module(module)
        except Exception as error:  # noqa: BLE001
            problems.append(f"{candidate}: {type(error).__name__}: {error}")
            continue
        missing = [name for name in required if not hasattr(module, name)]
        if missing:
            problems.append(f"{candidate}: missing {missing}")
            continue
        return module
    raise SystemExit(
        "Could not load the training pipeline from src/data.py:\n  " + "\n  ".join(problems)
    )


TRAINING_DATA = load_training_pipeline()
IMG_SIZE = TRAINING_DATA.IMG_SIZE
BATCH_SIZE = TRAINING_DATA.BATCH_SIZE


def read_json(path: str, what: str):
    full = abspath(path)
    if not os.path.isfile(full):
        raise SystemExit(f"Missing {what}: {path} (looked for {full})")
    with open(full, encoding="utf-8") as handle:
        return json.load(handle)


def load_preprocessing_info(path: str) -> dict:
    info = read_json(path, "preprocessing metadata")
    size = tuple(int(value) for value in info.get("image_size", []))
    if size != (IMG_SIZE, IMG_SIZE):
        raise SystemExit(
            f"{path} says image_size={list(size)} but src/data.py uses IMG_SIZE={IMG_SIZE}. "
            "Training would not match the recorded preprocessing."
        )
    normalization = str(info.get("normalization", "")).strip().lower()
    if normalization not in {"0-1", "[0,1]", "0-1 scaling"}:
        raise SystemExit(
            f"{path} says normalization={info.get('normalization')!r}, but src/data.py "
            "rescales with tf.image.convert_image_dtype (0-1)."
        )
    return info


def load_split(csv_path: str, dataset_root: str, class_names: list[str], what: str):
    full = abspath(csv_path)
    if not os.path.isfile(full):
        raise SystemExit(f"Missing {what} split: {csv_path} (looked for {full})")
    frame = pd.read_csv(full)
    missing_columns = {"image_path", "label"} - set(frame.columns)
    if missing_columns:
        raise SystemExit(f"{csv_path} is missing column(s): {sorted(missing_columns)}")
    if frame.empty:
        raise SystemExit(f"{csv_path} has no rows.")

    unknown = sorted(set(frame["label"].astype(str)) - set(class_names))
    if unknown:
        raise SystemExit(f"{csv_path} has labels absent from label_classes.json: {unknown[:5]}")

    root = abspath(dataset_root)
    if not os.path.isdir(root):
        raise SystemExit(
            f"Image root not found: {dataset_root} (looked for {root}). "
            "Pass --dataset-root pointing at the folder that holds the class folders."
        )
    frame["image_path"] = [
        str(path) if os.path.isabs(str(path)) else os.path.join(root, str(path))
        for path in frame["image_path"]
    ]
    missing_images = [path for path in frame["image_path"] if not os.path.isfile(path)]
    if missing_images:
        raise SystemExit(
            f"{len(missing_images)} of {len(frame)} {what} images were not found under {root}.\n"
            f"First missing: {missing_images[0]}"
        )
    return frame


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def build_model_a(num_classes: int, learning_rate: float) -> tf.keras.Model:
    """Four BatchNorm conv blocks, global average pooling, dropout, softmax."""
    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="image")
    x = inputs
    for filters in (32, 64, 128, 256):
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", use_bias=False,
                                   kernel_initializer="he_normal",
                                   name=f"conv_{filters}")(x)
        x = tf.keras.layers.BatchNormalization(name=f"bn_{filters}")(x)
        x = tf.keras.layers.Activation("relu", name=f"relu_{filters}")(x)
        x = tf.keras.layers.MaxPooling2D(pool_size=2, name=f"pool_{filters}")(x)
    x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = tf.keras.layers.Dropout(0.4, name="dropout")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    model = tf.keras.Model(inputs, outputs, name="model_a_custom_cnn")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def hand_params(layer):
    """Textbook parameter count for one layer: Conv (F*F*C_in)*K, Dense in*out, BN 4*C."""
    name = type(layer).__name__
    if name == "Conv2D":
        kh, kw = layer.kernel_size
        channels_in = layer.input.shape[-1]
        bias = 1 if layer.use_bias else 0
        total = (kh * kw * channels_in + bias) * layer.filters
        return total, f"({kh}x{kw}x{channels_in}+{bias})x{layer.filters}"
    if name == "Dense":
        units_in = layer.input.shape[-1]
        total = units_in * layer.units + layer.units
        return total, f"{units_in}x{layer.units}+{layer.units}"
    if name == "BatchNormalization":
        channels = layer.input.shape[-1]
        return 4 * channels, f"4x{channels}"
    return 0, "0"


def check_parameters(model: tf.keras.Model) -> None:
    """Compare hand-computed counts with Keras, printing the first Conv2D and Dense."""
    first_conv = first_dense = None
    hand_total = 0
    for layer in model.layers:
        total, formula = hand_params(layer)
        hand_total += total
        keras_total = layer.count_params()
        if keras_total != total:
            raise SystemExit(
                f"Parameter check failed on {layer.name}: hand {total} ({formula}) vs Keras {keras_total}"
            )
        if first_conv is None and type(layer).__name__ == "Conv2D":
            first_conv = (layer.name, total, formula, keras_total)
        if first_dense is None and type(layer).__name__ == "Dense":
            first_dense = (layer.name, total, formula, keras_total)

    for label, item in (("first Conv2D", first_conv), ("first Dense", first_dense)):
        if item is None:
            raise SystemExit(f"Model has no {label} to check.")
        name, total, formula, keras_total = item
        print(f"[params] {label} {name}: hand {formula} = {total:,} | Keras {keras_total:,} | match")

    keras_total = model.count_params()
    print(f"[params] total: hand {hand_total:,} | Keras {keras_total:,} | "
          f"{'match' if hand_total == keras_total else 'MISMATCH'}")
    if hand_total != keras_total:
        raise SystemExit("Total parameter count does not match the hand computation.")


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------
def save_history(history, path: str) -> pd.DataFrame:
    frame = pd.DataFrame(history.history)
    frame.index.name = "epoch"
    frame = frame.reset_index()
    frame["epoch"] = frame["epoch"] + 1
    os.makedirs(os.path.dirname(path), exist_ok=True)
    frame.to_csv(path, index=False, float_format="%.6f")
    return frame


def save_curves(frame: pd.DataFrame, path: str, title: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(frame["epoch"], frame["loss"], marker="o", label="train")
    axes[0].plot(frame["epoch"], frame["val_loss"], marker="o", label="validation")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Categorical cross-entropy")
    axes[0].set_title("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(frame["epoch"], frame["accuracy"], marker="o", label="train")
    axes[1].plot(frame["epoch"], frame["val_accuracy"], marker="o", label="validation")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    fig.suptitle(title)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def build_parser():
    parser = argparse.ArgumentParser(
        description="Train Model A (custom CNN) on the PlantVillage split.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--train-csv", default=DEFAULT_TRAIN_CSV)
    parser.add_argument("--val-csv", default=DEFAULT_VAL_CSV)
    parser.add_argument("--dataset-root", default=DEFAULT_DATASET_ROOT,
                        help=f"Folder holding the class folders; default: {DEFAULT_DATASET_ROOT}")
    parser.add_argument("--label-classes", default=DEFAULT_LABEL_CLASSES)
    parser.add_argument("--class-weights", default=DEFAULT_CLASS_WEIGHTS)
    parser.add_argument("--preprocessing-info", default=DEFAULT_PREPROCESSING_INFO)
    parser.add_argument("--model-out", default=DEFAULT_MODEL_OUT)
    parser.add_argument("--history-out", default=DEFAULT_HISTORY_OUT)
    parser.add_argument("--curves-out", default=DEFAULT_CURVES_OUT)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)

    info = load_preprocessing_info(args.preprocessing_info)
    class_names = read_json(args.label_classes, "class list")
    if not isinstance(class_names, list) or not class_names:
        raise SystemExit(f"{args.label_classes} must be a non-empty JSON list of class names.")
    class_names = [str(name) for name in class_names]

    weights_by_name = read_json(args.class_weights, "class weights")
    missing_weights = [name for name in class_names if name not in weights_by_name]
    if missing_weights:
        raise SystemExit(f"{args.class_weights} has no weight for {len(missing_weights)} classes, "
                         f"for example {missing_weights[:3]}")

    train_df = load_split(args.train_csv, args.dataset_root, class_names, "training")
    val_df = load_split(args.val_csv, args.dataset_root, class_names, "validation")

    index = {name: position for position, name in enumerate(class_names)}
    y_train_int = train_df["label"].map(index).to_numpy(dtype=np.int32)
    y_val_int = val_df["label"].map(index).to_numpy(dtype=np.int32)
    y_train = tf.keras.utils.to_categorical(y_train_int, num_classes=len(class_names))
    y_val = tf.keras.utils.to_categorical(y_val_int, num_classes=len(class_names))
    class_weights = {index[name]: float(weights_by_name[name]) for name in class_names}

    tf.keras.utils.set_random_seed(args.seed)
    np.random.seed(args.seed)

    train_paths = pd.DataFrame({"image_path": train_df["image_path"].to_numpy()})
    val_paths = pd.DataFrame({"image_path": val_df["image_path"].to_numpy()})
    train_ds = TRAINING_DATA.create_augmented_weighted_train_dataset(
        train_paths, y_train, class_weights, batch_size=args.batch_size
    )
    val_ds = TRAINING_DATA.create_dataset(val_paths, y_val, batch_size=args.batch_size, shuffle=False)

    model = build_model_a(len(class_names), args.learning_rate)
    check_parameters(model)

    model_path = abspath(args.model_out)
    history_path = abspath(args.history_out)
    curves_path = abspath(args.curves_out)
    os.makedirs(os.path.dirname(model_path), exist_ok=True)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=args.patience, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(model_path, monitor="val_loss", save_best_only=True, verbose=0),
    ]

    print(
        f"Training on {len(train_df):,} images, validating on {len(val_df):,}, "
        f"{len(class_names)} classes, {IMG_SIZE}x{IMG_SIZE}, batch {args.batch_size}, "
        f"seed {args.seed}, up to {args.epochs} epochs"
    )
    print(f"Preprocessing: {info.get('normalization')} scaling, augmentations from src/data.py "
          "(RandomRotation, RandomZoom), class weights from " + args.class_weights)

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
        verbose=2,
    )

    model.save(model_path)
    frame = save_history(history, history_path)
    save_curves(frame, curves_path, f"Model A (custom CNN) - seed {args.seed}")

    best_epoch = int(frame.loc[frame["val_loss"].idxmin(), "epoch"])
    best_val_loss = float(frame["val_loss"].min())
    best_val_accuracy = float(frame.loc[frame["val_loss"].idxmin(), "val_accuracy"])
    print(f"\nBest epoch {best_epoch}: val_loss {best_val_loss:.4f}, val_accuracy {best_val_accuracy:.4f}")
    print(f"Model saved to {args.model_out}")
    print(f"History saved to {args.history_out} ({len(frame)} epochs)")
    print(f"Curves saved to {args.curves_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
