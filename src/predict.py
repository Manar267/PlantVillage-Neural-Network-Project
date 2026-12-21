#!/usr/bin/env python3
"""Inference on raw leaf images with a saved PlantVillage model.

One entry point, the same preprocessing the models were trained and scored with,
and a top-3 printout that is readable from across a room.

    python src/predict.py --check                        # smoke test, no image needed
    python src/predict.py --image leaf.jpg               # Model A, the one in the repo
    python src/predict.py --model c --image leaf.jpg     # Model C, the final model
    python src/predict.py --model c --folder samples/    # every image in a folder

The decode and the 0-1 scaling come from ``src/data.py`` through
``src/evaluate.py``, so training, evaluation and inference cannot drift apart.
The image size is read from the saved model, because Model A and Model B were
built for 128x128 and Model C for 224x224.

Models are not in the repository except Model A. Model B and Model C download
from the shared Drive folder, see the README.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
import time

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import tensorflow as tf  # noqa: E402

from src.evaluate import (  # noqa: E402
    TRAINING_DATA,
    abspath,
    load_class_names,
    load_keras_model,
    model_input_size,
    pretty_class_name,
)

preprocess_image = TRAINING_DATA.preprocess_image
BASE_IMAGE_SIZE = int(TRAINING_DATA.IMG_SIZE)

MODELS = {
    "a": ("models/model_a_best.keras", "Model A: custom CNN from scratch"),
    "b": ("models/model_b_seed42.keras", "Model B: frozen VGG16 with a trained head"),
    "c": ("models/model_c_224px_lr1e-05_seed42.keras", "Model C: VGG16, block5 fine-tuned"),
}

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

DRIVE_HINT = (
    "Model B and Model C are not in the repository. Download them from the shared\n"
    "Drive folder (see the README) with:\n"
    "  gdown 1FDUMLYtyKbYbqEOVnHZmuVqPZggslaJT -O models/model_b_seed42.keras\n"
    "  gdown 1eb7hPNMIhtjZcMPhPe7zCUQrPd4S9OSW "
    "-O models/model_c_224px_lr1e-05_seed42.keras"
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Classify leaf images with a saved PlantVillage model.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--model", default="a", choices=sorted(MODELS),
                        help="which saved model to use: a, b or c (default: a)")
    parser.add_argument("--model-path", default=None,
                        help="use this .keras file instead of the named model")
    parser.add_argument("--image", default=None, help="one image file")
    parser.add_argument("--folder", default=None,
                        help="a folder of images, every image in it is classified")
    parser.add_argument("--top-k", type=int, default=3, help="how many classes to print (default: 3)")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--check", action="store_true",
                        help="load the model and run one synthetic image through it, no input needed")
    return parser


def collect_images(args) -> list:
    if args.image:
        path = abspath(args.image)
        if not os.path.isfile(path):
            raise SystemExit("No such image: %s" % path)
        return [path]
    if args.folder:
        folder = abspath(args.folder)
        if not os.path.isdir(folder):
            raise SystemExit("No such folder: %s" % folder)
        found = sorted(
            name for name in glob.glob(os.path.join(folder, "*"))
            if name.lower().endswith(IMAGE_EXTENSIONS)
        )
        if not found:
            raise SystemExit("No images in %s (looked for %s)" % (folder, ", ".join(IMAGE_EXTENSIONS)))
        return found
    raise SystemExit("Pass --image, --folder, or --check. See --help.")


def to_model_size(image, label, image_size):
    """Resize the shared 224x224 preprocessing output to the size this model expects."""
    if image_size == BASE_IMAGE_SIZE:
        return image, label
    image = tf.image.resize(image, [image_size, image_size])
    image = tf.ensure_shape(image, [image_size, image_size, 3])
    return image, label


def build_dataset(paths, image_size, batch_size):
    """Decode through src/data.py, then resize to the model's own input size."""
    dataset = tf.data.Dataset.from_tensor_slices((np.array(paths), np.zeros(len(paths), dtype=np.int32)))
    dataset = dataset.map(
        lambda path, label: (preprocess_image(path), label),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    dataset = dataset.map(
        lambda image, label: to_model_size(image, label, image_size),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def human_size(path: str) -> str:
    megabytes = os.path.getsize(path) / (1024 * 1024)
    return "%.1f MB" % megabytes


def print_header(model_label, model_path, image_size, class_names, n_params, n_trainable):
    print("")
    print("  PlantVillage leaf classifier")
    print("  " + "-" * 58)
    print("  model      : %s" % model_label)
    print("  file       : %s (%s)" % (os.path.relpath(model_path, PROJECT_ROOT), human_size(model_path)))
    print("  input size : %d x %d RGB" % (image_size, image_size))
    print("  parameters : %s total, %s trainable" % (format(n_params, ","), format(n_trainable, ",")))
    print("  classes    : %d" % len(class_names))


def print_prediction(path, probabilities, class_names, top_k, elapsed, n_images):
    order = np.argsort(-probabilities)[:max(1, top_k)]
    print("")
    print("  %s" % os.path.basename(path))
    for rank, index in enumerate(order, start=1):
        name = pretty_class_name(class_names[index])
        share = float(probabilities[index]) * 100.0
        bar = "#" * int(round(share / 2.5))
        marker = "  <-- prediction" if rank == 1 else ""
        print("    %d. %-40s %6.2f%%  %-40s%s" % (rank, name, share, bar, marker))
    if n_images:
        print("    %.3f s per image (%d image%s)" % (elapsed / n_images, n_images, "" if n_images == 1 else "s"))


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    if args.model_path:
        model_path = abspath(args.model_path)
        model_label = "custom path"
    else:
        relative, model_label = MODELS[args.model]
        model_path = abspath(relative)

    if not os.path.isfile(model_path):
        raise SystemExit("Model file not found: %s\n\n%s" % (model_path, DRIVE_HINT))

    class_names = load_class_names()
    model = load_keras_model(model_path, model_label)
    image_size = model_input_size(model, model_label)
    n_params = int(model.count_params())
    n_trainable = int(sum(np.prod(w.shape) for w in model.trainable_weights))

    print_header(model_label, model_path, image_size, class_names, n_params, n_trainable)

    if args.check:
        print("")
        print("  --check: one synthetic image through the model, no file needed")
        started = time.perf_counter()
        probabilities = model.predict(
            np.zeros((1, image_size, image_size, 3), dtype=np.float32), verbose=0
        )[0]
        elapsed = time.perf_counter() - started
        print_prediction("(synthetic zero image)", probabilities, class_names, args.top_k, elapsed, 1)
        print("")
        print("  the model loaded, ran, and returned %d class probabilities that sum to %.4f"
              % (len(probabilities), float(probabilities.sum())))
        return 0

    paths = collect_images(args)
    dataset = build_dataset(paths, image_size, args.batch_size)

    started = time.perf_counter()
    probabilities = np.asarray(model.predict(dataset, verbose=0), dtype=np.float64)
    elapsed = time.perf_counter() - started

    if probabilities.shape[0] != len(paths):
        raise SystemExit("The model returned %d rows for %d images." % (probabilities.shape[0], len(paths)))

    for index, path in enumerate(paths):
        print_prediction(path, probabilities[index], class_names, args.top_k, elapsed, len(paths))

    if len(paths) > 1:
        predicted = probabilities.argmax(axis=1)
        print("")
        print("  %d images, %d distinct predicted classes" % (len(paths), len(set(predicted.tolist()))))
    print("")
    return 0


if __name__ == "__main__":
    sys.exit(main())
