#!/usr/bin/env python3
"""Final evaluation of the PlantVillage models on the held-out test split.

Covers what the AIE231 spec asks for in section 3.6:

* one shared test set (``data/processed/test.csv``), read once, in file order,
  so Model A, Model B and Model C are directly comparable;
* exactly the preprocessing the training pipeline used, imported from
  ``src/data.py`` (``preprocess_image`` / ``create_dataset``) instead of being
  re-implemented here, so training and inference cannot drift apart;
* overall accuracy, top-3 accuracy, macro and weighted precision/recall/F1,
  per-class precision/recall/F1/support;
* one-vs-rest ROC curves with AUC for the multi-class problem;
* per-model artefacts under ``evaluation/results/<model_name>/``, a
  ``summary.csv`` comparing the models, and the worst-error list the spec's
  error-analysis section asks for.

Usage
-----
    python src/evaluate.py                        # all three default models
    python src/evaluate.py --model models/model_a.keras --name model_a
    python src/evaluate.py --model a=models/model_a.keras --model b=models/model_b.keras

The script exits non-zero when a model file is missing, listing every
path it looked for. It never skips a model silently and never writes
placeholder numbers.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime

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


def _load_training_pipeline():
    """Import the real training preprocessing instead of re-implementing it.

    ``src/data.py`` holds the pipeline (load/clean/split/preprocess), but the
    stub package ``src/data/`` shadows it, so a plain ``import src.data``
    resolves to the empty stub. The file is therefore loaded by path, and the
    stub package is only used as a fallback. The module that was used is
    recorded in metrics.json so the provenance is visible.
    """
    import importlib.util

    candidates = [
        os.path.join(PROJECT_ROOT, "src", "data.py"),
        os.path.join(PROJECT_ROOT, "src", "data", "preprocessing.py"),
    ]
    required = ("preprocess_image", "create_dataset", "IMG_SIZE", "BATCH_SIZE")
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
        except Exception as error:  # noqa: BLE001 - reported, not hidden
            problems.append(f"{candidate}: {type(error).__name__}: {error}")
            continue
        missing = [name for name in required if not hasattr(module, name)]
        if missing:
            problems.append(f"{candidate}: missing {missing}")
            continue
        return module, os.path.relpath(candidate, PROJECT_ROOT)
    raise SystemExit(
        "Could not load the training preprocessing pipeline. Tried:\n  "
        + "\n  ".join(problems)
        + "\nEvaluation must reuse the training preprocessing; fix src/data.py first."
    )


TRAINING_DATA, PREPROCESSING_MODULE = _load_training_pipeline()
IMG_SIZE = TRAINING_DATA.IMG_SIZE
BATCH_SIZE = TRAINING_DATA.BATCH_SIZE
preprocess_image = TRAINING_DATA.preprocess_image
create_dataset = TRAINING_DATA.create_dataset

DEFAULT_MODELS = (
    ("model_a", "models/model_a_best.keras"),
    ("model_b", "models/model_b_seed42.keras"),
    ("model_c", "models/model_c_224px_lr1e-05_seed42.keras"),
)
DEFAULT_TEST_CSV = "data/processed/test.csv"
DEFAULT_LABEL_CLASSES = "data/processed/label_classes.json"
DEFAULT_PREPROCESSING_INFO = "data/processed/preprocessing_info.json"
DEFAULT_DATASET_ROOT = "data/raw/PlantVillage"
DEFAULT_RESULTS_DIR = "evaluation/results"
DEFAULT_CONFIG = "configs/config.yaml"
DEFAULT_SEED = 42
DEFAULT_WORST_K = 20
MODEL_ORDER = [name for name, _ in DEFAULT_MODELS]


# ---------------------------------------------------------------------------
# Paths, metadata and the shared test set
# ---------------------------------------------------------------------------
def abspath(path: str) -> str:
    """Resolve a path against the repository root (never the caller's cwd)."""
    path = os.path.expanduser(str(path))
    return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)


def read_json(path: str, what: str):
    full = abspath(path)
    if not os.path.isfile(full):
        raise SystemExit(f"Missing {what}: {path} (looked for {full})")
    with open(full, encoding="utf-8") as handle:
        return json.load(handle)


def load_class_names(path: str = DEFAULT_LABEL_CLASSES) -> list[str]:
    """Class order written by ``src/data.py`` (``LabelEncoder.classes_``)."""
    names = read_json(path, "class list")
    if not isinstance(names, list) or not names:
        raise SystemExit(f"{path} must contain a non-empty JSON list of class names.")
    return [str(name) for name in names]


def load_preprocessing_info(path: str = DEFAULT_PREPROCESSING_INFO) -> dict:
    """Read the recorded preprocessing and refuse to run if it disagrees with src/data.py."""
    info = read_json(path, "preprocessing metadata")
    size = tuple(int(v) for v in info.get("image_size", []))
    if size != (IMG_SIZE, IMG_SIZE):
        raise SystemExit(
            f"{path} says image_size={list(size)} but src/data.py uses IMG_SIZE={IMG_SIZE}. "
            "Evaluation would not match training; fix the metadata or data.py before running."
        )
    normalization = str(info.get("normalization", "")).strip().lower()
    if normalization not in {"0-1", "[0,1]", "0-1 scaling"}:
        raise SystemExit(
            f"{path} says normalization={info.get('normalization')!r}; "
            "src/data.py rescales with tf.image.convert_image_dtype (0-1). Fix the metadata."
        )
    return info


def read_seed(config_path: str = DEFAULT_CONFIG) -> tuple[int, str]:
    """Training seed, from configs/config.yaml when it is readable."""
    full = abspath(config_path)
    if os.path.isfile(full):
        try:
            import yaml  # optional dependency

            with open(full, encoding="utf-8") as handle:
                config = yaml.safe_load(handle) or {}
            seed = (config.get("training") or {}).get("seed")
            if seed is not None:
                return int(seed), f"{config_path}: training.seed"
        except Exception:
            pass
    return DEFAULT_SEED, "default"


def load_test_frame(test_csv: str, class_names: list[str], dataset_root: str):
    """Load the shared test CSV once, in file order, and resolve image paths."""
    full = abspath(test_csv)
    if not os.path.isfile(full):
        raise SystemExit(f"Missing test CSV: {test_csv} (looked for {full})")

    frame = pd.read_csv(full)
    missing_columns = {"image_path", "label"} - set(frame.columns)
    if missing_columns:
        raise SystemExit(f"{test_csv} is missing column(s): {sorted(missing_columns)}")

    frame = frame.reset_index(drop=True)  # file order is kept: same rows, same order for every model
    if frame.empty:
        raise SystemExit(f"{test_csv} has no rows.")

    unknown = sorted(set(frame["label"].astype(str)) - set(class_names))
    if unknown:
        raise SystemExit(
            f"{test_csv} contains {len(unknown)} label(s) absent from label_classes.json: {unknown[:5]}"
        )

    class_index = {name: index for index, name in enumerate(class_names)}
    frame["label"] = frame["label"].astype(str)
    frame["label_index"] = frame["label"].map(class_index).astype(int)

    root = abspath(dataset_root)
    frame["resolved_path"] = [
        str(path) if os.path.isabs(str(path)) else os.path.join(root, str(path))
        for path in frame["image_path"]
    ]

    missing_images = [path for path in frame["resolved_path"] if not os.path.isfile(path)]
    if missing_images:
        raise SystemExit(
            f"{len(missing_images)} of {len(frame)} test images were not found under {root}.\n"
            f"First missing: {missing_images[0]}\n"
            "Pass --dataset-root pointing at the folder that contains the class folders."
        )
    return frame, root


def resolve_models(model_args, names, default_models=DEFAULT_MODELS):
    """Turn CLI model arguments into [(name, path)] and fail loudly on anything missing."""
    if not model_args:
        wanted = [{"name": name, "path": path} for name, path in default_models]
    else:
        wanted = []
        for spec in model_args:
            if "=" in spec:
                name, path = spec.split("=", 1)
                name, path = name.strip(), path.strip()
            else:
                name, path = os.path.splitext(os.path.basename(spec))[0], spec
            wanted.append({"name": name, "path": path})
        if names and len(wanted) == 1 and "=" not in model_args[0]:
            wanted[0]["name"] = names[0]

    for item in wanted:
        if not item["name"]:
            raise SystemExit(f"Could not work out a model name for {item['path']!r}; pass --name or name=path.")
        item["abs_path"] = abspath(item["path"])

    duplicated = {item["name"] for item in wanted if [w["name"] for w in wanted].count(item["name"]) > 1}
    if duplicated:
        raise SystemExit(f"Model name(s) used more than once: {sorted(duplicated)}")

    for item in wanted:
        if item["abs_path"].endswith(".weights.h5"):
            raise SystemExit(
                f"{item['name']}: {item['path']} is a weights-only checkpoint (.weights.h5).\n"
                "Evaluation needs a full saved model (architecture + weights). Load the checkpoint into its "
                "architecture and save it with model.save('models/<name>.keras'), then pass that file.\n"
                "Nothing was written."
            )

    missing = [item for item in wanted if not os.path.isfile(item["abs_path"])]
    if missing:
        listed = "\n".join(f"  - {item['name']}: {item['path']}  ->  {item['abs_path']}" for item in missing)
        hints = []
        if any(item["name"] == "model_a" for item in missing):
            hints.append(
                "Model A has no saved file: models/ holds only .gitkeep and a markdown file, and the "
                "shared Drive folder has no Model A either. It cannot be evaluated until it is trained and "
                "saved, and this script will not quietly evaluate two models in its place. To score the "
                "models that do exist, name them explicitly, for example:\n"
                "  python src/evaluate.py --model model_b=models/model_b_seed42.keras "
                "--model model_c=models/model_c_224px_lr1e-05_seed42.keras"
            )
        raise SystemExit(
            "Cannot evaluate: trained model file(s) missing.\n"
            f"{listed}\n\n"
            "Looked for exactly these paths:\n"
            + "\n".join(f"  {item['abs_path']}" for item in missing)
            + "\n\nPut the saved .keras files there, or pass --model name=path. Nothing was written."
            + ("\n\n" + "\n\n".join(hints) if hints else "")
        )
    return [(item["name"], item["path"], item["abs_path"]) for item in wanted]


# ---------------------------------------------------------------------------
# Inference with the training preprocessing
# ---------------------------------------------------------------------------
def pretty_class_name(name: str) -> str:
    """``Tomato___Bacterial_spot`` -> ``Tomato: Bacterial spot`` for readable plots."""
    return " ".join(str(name).replace("___", ": ").replace("_", " ").split())


def build_test_dataset(frame: pd.DataFrame, batch_size: int, image_size: int = IMG_SIZE):
    """One tf.data pipeline over the shared test rows, in file order, no shuffle.

    The decode and the 0-1 scaling always come from src/data.py, so training and
    inference cannot drift apart. The final resize follows the saved model: Model
    C was built for 224x224, Model A and Model B for 128x128, and a model fed the
    wrong size would be scored on garbage.
    """
    labels = frame["label_index"].to_numpy(dtype=np.int32)
    paths = pd.DataFrame({"image_path": frame["resolved_path"].to_numpy()})

    if int(image_size) == IMG_SIZE:
        dataset = create_dataset(paths, labels, batch_size=batch_size, shuffle=False)
        return dataset, labels

    def to_model_size(image, label):
        image = tf.image.resize(image, [int(image_size), int(image_size)])
        image = tf.ensure_shape(image, [int(image_size), int(image_size), 3])
        return image, label

    dataset = tf.data.Dataset.from_tensor_slices((paths["image_path"].to_numpy(), labels))
    dataset = dataset.map(
        lambda path, label: (preprocess_image(path), label),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    dataset = dataset.map(to_model_size, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return dataset, labels


def model_input_size(model, name: str) -> int:
    """The H x W the saved model was built for, read from the model itself."""
    shape = model.input_shape
    if isinstance(shape, list):
        shape = shape[0]
    if len(shape) != 4:
        raise SystemExit(f"{name}: expected an image input, got shape {shape}.")
    height, width = int(shape[1]), int(shape[2])
    if height != width:
        raise SystemExit(f"{name}: non-square input {shape}; this script assumes square images.")
    return height


def predict_probabilities(model, dataset, n_classes: int, model_name: str, n_samples: int,
                          image_size: int = IMG_SIZE):
    """Run the model over the test dataset and return (probabilities, was_softmaxed)."""
        input_shape = model.input_shape
    if isinstance(input_shape, list):
        raise SystemExit(f"{model_name}: only single-input image models are supported.")
    if len(input_shape) != 4 or input_shape[-1] != 3:
        raise SystemExit(f"{model_name}: expected an RGB image input, got {input_shape}.")
    height, width = input_shape[1:3]
    if height is None or width is None:
        raise SystemExit(f"{model_name}: fixed image dimensions are required, got {input_shape}.")
    if (height, width) != (IMG_SIZE, IMG_SIZE):
        dataset = dataset.map(
            lambda images, labels: (tf.image.resize(images, (height, width)), labels),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
    print(f"[{model_name}] input size: {height}x{width}")

probabilities = np.asarray(model.predict(dataset, verbose=0), dtype=np.float64)
    if probabilities.ndim != 2:
        raise SystemExit(f"{model_name}: expected 2-D probabilities, got shape {probabilities.shape}.")
    if probabilities.shape[0] != n_samples:
        raise SystemExit(
            f"{model_name}: predicted {probabilities.shape[0]} rows but the test set has {n_samples}."
        )
    if probabilities.shape[1] != n_classes:
        raise SystemExit(
            f"{model_name}: model outputs {probabilities.shape[1]} classes but label_classes.json "
            f"lists {n_classes}."
        )

    was_softmaxed = False
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-3):
        shifted = np.exp(probabilities - probabilities.max(axis=1, keepdims=True))
        probabilities = shifted / shifted.sum(axis=1, keepdims=True)
        was_softmaxed = True
    return probabilities, was_softmaxed


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def compute_metrics(y_true: np.ndarray, probabilities: np.ndarray, class_names: list[str]):
    """Scalar metrics, the per-class table and the confusion matrix.

    Returns ``(metrics, curves)``: ``metrics`` is JSON-serialisable, ``curves``
    holds the ROC points used for plotting.
    """
    from sklearn.metrics import auc, confusion_matrix, precision_recall_fscore_support, roc_curve

    n_classes = len(class_names)
    y_true = np.asarray(y_true, dtype=int)
    y_pred = probabilities.argmax(axis=1)
    labels = list(range(n_classes))

    accuracy = float((y_pred == y_true).mean())
    top3 = np.argsort(-probabilities, axis=1)[:, :3]
    top3_accuracy = float((top3 == y_true[:, None]).any(axis=1).mean())

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )
    matrix = confusion_matrix(y_true, y_pred, labels=labels)

    # One-vs-rest ROC for the multi-class problem.
    onehot = np.zeros((len(y_true), n_classes), dtype=bool)
    onehot[np.arange(len(y_true)), y_true] = True
    per_class_auc, curves, finite_aucs, finite_support = [], {}, [], []
    for index, name in enumerate(class_names):
        positives = int(onehot[:, index].sum())
        if 0 < positives < len(y_true):
            fpr, tpr, _ = roc_curve(onehot[:, index], probabilities[:, index])
            class_auc = float(auc(fpr, tpr))
            curves[name] = (fpr, tpr, class_auc)
            finite_aucs.append(class_auc)
            finite_support.append(positives)
        else:
            class_auc = float("nan")
        per_class_auc.append(class_auc)

    if finite_aucs:
        macro_auc = float(np.mean(finite_aucs))
        weighted_auc = float(np.average(finite_aucs, weights=finite_support))
        micro_fpr, micro_tpr, _ = roc_curve(onehot.ravel(), probabilities.ravel())
        micro_auc = float(auc(micro_fpr, micro_tpr))
    else:
        macro_auc = weighted_auc = micro_auc = float("nan")
        micro_fpr = micro_tpr = np.array([0.0, 1.0])

    per_class = [
        {
            "index": index,
            "label": name,
            "readable_name": pretty_class_name(name),
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
            "roc_auc": per_class_auc[index],
        }
        for index, name in enumerate(class_names)
    ]

    metrics = {
        "accuracy": accuracy,
        "top3_accuracy": top3_accuracy,
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(weighted_p),
        "weighted_recall": float(weighted_r),
        "weighted_f1": float(weighted_f1),
        "roc_auc_macro_ovr": macro_auc,
        "roc_auc_weighted_ovr": weighted_auc,
        "roc_auc_micro_ovr": micro_auc,
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
    }
    roc_curves = {"per_class": curves, "micro": (micro_fpr, micro_tpr, micro_auc)}
    return metrics, roc_curves


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def plot_confusion_matrix(matrix, class_names, path, title, normalize=False):
    """Save a labelled confusion matrix; ``normalize`` gives row-normalised rates."""
    counts = np.asarray(matrix, dtype=np.float64)
    if normalize:
        row_sums = counts.sum(axis=1, keepdims=True)
        values = np.divide(counts, row_sums, out=np.zeros_like(counts), where=row_sums > 0)
    else:
        values = counts

    n_classes = len(class_names)
    side = max(8.0, 0.33 * n_classes + 3.0)
    tick_size = 7 if n_classes <= 20 else 5
    fig, ax = plt.subplots(figsize=(side, side))
    image = ax.imshow(values, cmap="Blues", interpolation="nearest", vmin=0)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03)

    ticks = np.arange(n_classes)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels([pretty_class_name(c) for c in class_names], rotation=90, fontsize=tick_size)
    ax.set_yticklabels([pretty_class_name(c) for c in class_names], fontsize=tick_size)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(title)

    if n_classes <= 40:
        threshold = values.max() / 2.0 if values.size else 0.0
        annot_size = 4.5 if n_classes > 20 else 6
        for row in range(n_classes):
            for col in range(n_classes):
                value = values[row, col]
                if normalize:
                    text = f"{value * 100:.0f}" if value else ""
                else:
                    text = f"{int(value)}" if value else ""
                if text:
                    ax.text(
                        col,
                        row,
                        text,
                        ha="center",
                        va="center",
                        fontsize=annot_size,
                        color="white" if value > threshold else "black",
                    )
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_roc_curves(roc_curves, metrics, path, title):
    """One-vs-rest ROC: every class curve, the macro average, and per-class AUC."""
    per_class = metrics["per_class"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(16, 6.5))

    for name, (fpr, tpr, class_auc) in roc_curves["per_class"].items():
        left.plot(fpr, tpr, lw=0.8, alpha=0.35, label=None)

    macro_fpr = np.unique(np.concatenate([c[0] for c in roc_curves["per_class"].values()] + [[0.0, 1.0]]))
    macro_tpr = np.zeros_like(macro_fpr)
    for fpr, tpr, _ in roc_curves["per_class"].values():
        macro_tpr += np.interp(macro_fpr, fpr, tpr)
    if roc_curves["per_class"]:
        macro_tpr /= len(roc_curves["per_class"])
    left.plot(
        macro_fpr,
        macro_tpr,
        color="black",
        lw=2,
        label=f"macro-average ROC (AUC = {metrics['roc_auc_macro_ovr']:.4f})",
    )
    micro_fpr, micro_tpr, micro_auc = roc_curves["micro"]
    left.plot(
        micro_fpr,
        micro_tpr,
        color="tab:orange",
        lw=1.6,
        linestyle="--",
        label=f"micro-average ROC (AUC = {micro_auc:.4f})",
    )
    left.plot([0, 1], [0, 1], color="grey", lw=0.8, linestyle=":")
    left.set_xlabel("False positive rate")
    left.set_ylabel("True positive rate")
    left.set_title("One-vs-rest ROC (thin lines: individual classes)")
    left.legend(loc="lower right", fontsize=9)
    left.grid(alpha=0.25)

    labels = [item["readable_name"] for item in per_class]
    aucs = [item["roc_auc"] for item in per_class]
    positions = np.arange(len(labels))
    right.barh(positions, [0.0 if np.isnan(v) else v for v in aucs], color="tab:blue", height=0.7)
    right.set_yticks(positions)
    right.set_yticklabels(labels, fontsize=6.5)
    right.invert_yaxis()
    right.set_xlim(0.0, 1.02)
    right.set_xlabel("ROC AUC (one-vs-rest)")
    right.set_title("Per-class AUC")
    right.grid(axis="x", alpha=0.25)

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Artefacts written per model
# ---------------------------------------------------------------------------
SUMMARY_COLUMNS = [
    "model_name", "model_path", "accuracy", "top3_accuracy",
    "macro_precision", "macro_recall", "macro_f1",
    "weighted_precision", "weighted_recall", "weighted_f1",
    "roc_auc_macro_ovr", "roc_auc_weighted_ovr", "roc_auc_micro_ovr",
    "n_samples", "n_classes", "timestamp",
]


def load_keras_model(path, name):
    """Load a saved .keras model, passing any project CUSTOM_OBJECTS we can find."""
    import importlib

    custom_objects = {}
    try:  # layers registered in this process (e.g. the Colab session that built the model)
        custom_objects.update(tf.keras.saving.get_custom_objects())
    except Exception:
        pass
        for module_name in ("src.models.preprocessing", "src.models.architectures", "src.models", "models"):
        try:
            module = importlib.import_module(module_name)
        except Exception:
            continue
        found = getattr(module, "CUSTOM_OBJECTS", None)
        if isinstance(found, dict):
            custom_objects.update(found)

    try:
        return tf.keras.models.load_model(path, compile=False, custom_objects=custom_objects or None)
    except Exception as error:  # noqa: BLE001 - re-raised with an actionable message
        raise SystemExit(
            f"{name}: could not load {path}\n{type(error).__name__}: {error}\n"
            "If the message names a custom layer (for example VGGPreprocess), the class has to exist "
            "before the model can be rebuilt: export it from src/models/architectures.py as "
            "CUSTOM_OBJECTS, or run this script in the same session that built the model. This script "
            "passes every CUSTOM_OBJECTS it finds to load_model."
        )


def write_predictions(frame, probabilities, class_names, path):
    """One row per test image so error analysis never needs a re-run."""
    predicted = probabilities.argmax(axis=1)
    top3 = np.argsort(-probabilities, axis=1)[:, :3]
    predictions = pd.DataFrame(
        {
            "image_path": frame["image_path"].to_numpy(),
            "true_label": frame["label"].to_numpy(),
            "predicted_label": [class_names[index] for index in predicted],
            "confidence": np.round(probabilities.max(axis=1), 6),
            "correct": predicted == frame["label_index"].to_numpy(),
            "top3_labels": ["|".join(class_names[index] for index in row) for row in top3],
        }
    )
    predictions.to_csv(path, index=False)
    return predictions


def write_classification_report(metrics, path):
    rows = [
        {
            "class": item["label"],
            "readable_name": item["readable_name"],
            "precision": item["precision"],
            "recall": item["recall"],
            "f1": item["f1"],
            "support": item["support"],
        }
        for item in metrics["per_class"]
    ]
    total = sum(item["support"] for item in metrics["per_class"])
    rows.append(
        {
            "class": "macro avg",
            "readable_name": "macro avg",
            "precision": metrics["macro_precision"],
            "recall": metrics["macro_recall"],
            "f1": metrics["macro_f1"],
            "support": total,
        }
    )
    rows.append(
        {
            "class": "weighted avg",
            "readable_name": "weighted avg",
            "precision": metrics["weighted_precision"],
            "recall": metrics["weighted_recall"],
            "f1": metrics["weighted_f1"],
            "support": total,
        }
    )
    pd.DataFrame(rows).to_csv(path, index=False, float_format="%.6f")


def write_worst_errors(predictions, path, k):
    """The k misclassified test images with the lowest confidence."""
    wrong = predictions[~predictions["correct"]].copy()
    wrong = wrong.sort_values(["confidence", "image_path"], kind="mergesort").head(k)
    wrong.to_csv(path, index=False)
    return len(wrong)


def build_metrics_payload(name, model_path, test_csv, dataset_root, frame, class_names,
                          info, metrics, seed, seed_source, batch_size, was_softmaxed,
                          image_size=IMG_SIZE):
    scalars = {
        key: value
        for key, value in metrics.items()
        if key not in {"per_class", "confusion_matrix"}
    }
    return {
        "model_name": name,
        "model_path": model_path,
        "model_path_resolved": abspath(model_path),
        "test_csv": test_csv,
        "test_csv_resolved": abspath(test_csv),
        "dataset_root": dataset_root,
        "n_samples": int(len(frame)),
        "n_classes": len(class_names),
        "classes": class_names,
        "class_indices": {class_name: index for index, class_name in enumerate(class_names)},
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "seed": seed,
        "seed_source": seed_source,
        "batch_size": int(batch_size),
        "preprocessing": {
            "source": "training pipeline: preprocess_image + create_dataset (decode -> float32 -> 0-1 -> resize)",
            "module": PREPROCESSING_MODULE,
            "metadata_file": DEFAULT_PREPROCESSING_INFO,
            "image_size": [int(image_size), int(image_size)],
            "metadata_image_size": [IMG_SIZE, IMG_SIZE],
            "normalization": info.get("normalization"),
        },
        "probabilities_were_softmaxed": was_softmaxed,
        "metrics": scalars,
        "per_class": metrics["per_class"],
        "confusion_matrix": metrics["confusion_matrix"],
        "confusion_matrix_labels": class_names,
    }


def evaluate_one_model(name, model_path, abs_model, frame, class_names, info, args,
                       results_dir, seed, seed_source):
    model_dir = os.path.join(results_dir, name)
    os.makedirs(model_dir, exist_ok=True)
    errors_dir = os.path.join(results_dir, "errors")
    os.makedirs(errors_dir, exist_ok=True)

    print(f"[{name}] loading model: {abs_model}")
    model = load_keras_model(abs_model, name)

    image_size = model_input_size(model, name)
    print(f"[{name}] input size {image_size}x{image_size}")

    dataset, y_true = build_test_dataset(frame, args.batch_size, image_size)
    probabilities, was_softmaxed = predict_probabilities(
        model, dataset, len(class_names), name, len(frame), image_size
    )
    metrics, roc_curves = compute_metrics(y_true, probabilities, class_names)

    predictions = write_predictions(
        frame, probabilities, class_names, os.path.join(model_dir, "predictions.csv")
    )
    write_classification_report(metrics, os.path.join(model_dir, "classification_report.csv"))
    plot_confusion_matrix(
        metrics["confusion_matrix"], class_names,
        os.path.join(model_dir, "confusion_matrix.png"),
        f"{name} - confusion matrix (counts, n={len(frame)})",
    )
    plot_confusion_matrix(
        metrics["confusion_matrix"], class_names,
        os.path.join(model_dir, "confusion_matrix_normalized.png"),
        f"{name} - confusion matrix (row-normalised, %)",
        normalize=True,
    )
    plot_roc_curves(
        roc_curves, metrics, os.path.join(model_dir, "roc_curve.png"),
        f"{name} - one-vs-rest ROC, macro AUC {metrics['roc_auc_macro_ovr']:.4f}",
    )

    payload = build_metrics_payload(
        name, model_path, args.test_csv, args.dataset_root, frame, class_names,
        info, metrics, seed, seed_source, args.batch_size, was_softmaxed, image_size,
    )
    with open(os.path.join(model_dir, "metrics.json"), "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    worst_count = write_worst_errors(
        predictions, os.path.join(errors_dir, f"{name}_worst.csv"), args.worst_k
    )

    print(
        f"[{name}] accuracy={metrics['accuracy']:.4f} top3={metrics['top3_accuracy']:.4f} "
        f"macro-F1={metrics['macro_f1']:.4f} weighted-F1={metrics['weighted_f1']:.4f} "
        f"ROC-AUC(macro)={metrics['roc_auc_macro_ovr']:.4f} | "
        f"{len(frame) - int(predictions['correct'].sum())} errors, {worst_count} in worst list"
    )

    row = {
        "model_name": name,
        "model_path": model_path,
        "accuracy": metrics["accuracy"],
        "top3_accuracy": metrics["top3_accuracy"],
        "macro_precision": metrics["macro_precision"],
        "macro_recall": metrics["macro_recall"],
        "macro_f1": metrics["macro_f1"],
        "weighted_precision": metrics["weighted_precision"],
        "weighted_recall": metrics["weighted_recall"],
        "weighted_f1": metrics["weighted_f1"],
        "roc_auc_macro_ovr": metrics["roc_auc_macro_ovr"],
        "roc_auc_weighted_ovr": metrics["roc_auc_weighted_ovr"],
        "roc_auc_micro_ovr": metrics["roc_auc_micro_ovr"],
        "n_samples": int(len(frame)),
        "n_classes": len(class_names),
        "timestamp": payload["timestamp"],
    }

    del model
    tf.keras.backend.clear_session()
    return row


def write_summary(rows, path):
    """Merge this run's rows into summary.csv, keeping one row per model name."""
    new_rows = pd.DataFrame(rows)
    if os.path.isfile(path):
        existing = pd.read_csv(path)
        existing = existing[~existing["model_name"].isin(new_rows["model_name"])]
        combined = pd.concat([existing, new_rows], ignore_index=True, sort=False)
    else:
        combined = new_rows

    order = {name: index for index, name in enumerate(MODEL_ORDER)}
    combined["_order"] = combined["model_name"].map(lambda value: order.get(value, len(order)))
    combined = combined.sort_values(["_order", "model_name"], kind="mergesort")
    combined = combined.drop(columns="_order")
    columns = [column for column in SUMMARY_COLUMNS if column in combined.columns]
    columns += [column for column in combined.columns if column not in columns]
    combined[columns].to_csv(path, index=False, float_format="%.6f")
    return combined[columns]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate saved PlantVillage models on the shared test split and write "
            "evaluation/results/<model>/ artefacts plus a summary table."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model", action="append", metavar="[NAME=]PATH",
        help="Model file to evaluate; repeat for several models. Default: the three default paths.",
    )
    parser.add_argument(
        "--name", action="append",
        help="Name for a single --model path (output folder). Ignored when NAME=PATH is used.",
    )
    parser.add_argument("--test-csv", default=DEFAULT_TEST_CSV, help=f"default: {DEFAULT_TEST_CSV}")
    parser.add_argument(
        "--dataset-root", default=DEFAULT_DATASET_ROOT,
        help=f"Folder holding the class folders the CSV paths are relative to; default: {DEFAULT_DATASET_ROOT}",
    )
    parser.add_argument("--label-classes", default=DEFAULT_LABEL_CLASSES)
    parser.add_argument("--preprocessing-info", default=DEFAULT_PREPROCESSING_INFO)
    parser.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Seed recorded in metrics.json; default: training.seed from configs/config.yaml, else 42.",
    )
    parser.add_argument("--worst-k", type=int, default=DEFAULT_WORST_K,
                        help=f"Rows in errors/<model>_worst.csv; default: {DEFAULT_WORST_K}")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)

    models = resolve_models(args.model, args.name)
    class_names = load_class_names(args.label_classes)
    info = load_preprocessing_info(args.preprocessing_info)
    frame, dataset_root = load_test_frame(args.test_csv, class_names, args.dataset_root)

    if args.seed is None:
        seed, seed_source = read_seed()
    else:
        seed, seed_source = int(args.seed), "--seed"

    results_dir = abspath(args.results_dir)
    os.makedirs(results_dir, exist_ok=True)

    print(
        f"Test set: {len(frame)} images, {len(class_names)} classes, file order preserved "
        f"({args.test_csv}); dataset root {dataset_root}"
    )
    print(
        f"Preprocessing: {PREPROCESSING_MODULE} (decode -> 0-1 -> resize to each model's own size; "
        f"src/data.py IMG_SIZE={IMG_SIZE}) | seed {seed} ({seed_source})"
    )

    rows = []
    for name, model_path, abs_model in models:
        rows.append(
            evaluate_one_model(
                name, model_path, abs_model, frame, class_names, info, args,
                results_dir, seed, seed_source,
            )
        )

    summary = write_summary(rows, os.path.join(results_dir, "summary.csv"))
    print(f"\nSummary ({os.path.join(results_dir, 'summary.csv')}):")
    view = summary[["model_name", "accuracy", "top3_accuracy", "macro_f1", "weighted_f1", "roc_auc_macro_ovr"]]
    print(view.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nArtefacts under {results_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
