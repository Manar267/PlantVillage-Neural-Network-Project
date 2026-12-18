"""Reusable Keras experiment runner for the PlantVillage project.

The caller is responsible for building and compiling the model and preparing
the train/validation arrays. This function does not load data or build a model.
It evaluates on validation data only; it never accesses the test set.
"""

from __future__ import annotations

import json
import time
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


LOG_COLUMNS = [
    "run_id",
    "date",
    "author",
    "model",
    "seed",
    "hyperparams",
    "train_time_s",
    "params_total",
    "params_trainable",
    "train_acc",
    "val_loss",
    "val_acc",
    "val_macro_f1",
]


def _class_indices(labels):
    """Convert sparse or one-hot labels to 1-D class indices."""
    labels = np.asarray(labels)

    if labels.ndim > 1 and labels.shape[-1] > 1:
        return np.argmax(labels, axis=-1)

    return labels.reshape(-1)


def run_experiment(
    model,
    X_train,
    y_train,
    X_val,
    y_val,
    *,
    model_name,
    author,
    seed,
    hyperparams,
    epochs=40,
    batch_size=64,
    callbacks=None,
    log_path="experiments/experiment_log.csv",
    verbose=1,
):
    """Train one compiled Keras model and append its metrics to CSV."""

    if not hasattr(model, "fit") or not hasattr(model, "count_params"):
        raise TypeError(
            "model must be a compiled tf.keras.Model-like object."
        )

    y_train_idx = _class_indices(y_train)
    y_val_idx = _class_indices(y_val)

    if len(X_train) != len(y_train_idx):
        raise ValueError(
            "X_train and y_train have different sample counts."
        )

    if len(X_val) != len(y_val_idx):
        raise ValueError(
            "X_val and y_val have different sample counts."
        )

    if len(X_val) == 0:
        raise ValueError("Validation data must not be empty.")

    # Train the model
    started = time.perf_counter()

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks or [],
        verbose=verbose,
    )

    train_time_s = time.perf_counter() - started

    # Evaluate on validation data only
    val_loss, val_acc = model.evaluate(
        X_val,
        y_val,
        verbose=0
    )[:2]

    val_probabilities = model.predict(
        X_val,
        verbose=0
    )

    y_pred_idx = _class_indices(val_probabilities)

    val_macro_f1 = f1_score(
        y_val_idx,
        y_pred_idx,
        average="macro",
        zero_division=0
    )

    # Get final training accuracy
    train_acc_history = history.history.get("accuracy")

    if train_acc_history is None:
        train_acc_history = history.history.get(
            "sparse_categorical_accuracy"
        )

    train_acc = (
        float(train_acc_history[-1])
        if train_acc_history
        else float("nan")
    )

    # Parameter counts
    total_params = int(model.count_params())

    trainable_params = int(
        sum(
            np.prod(weight.shape)
            for weight in model.trainable_weights
        )
    )

    # Create experiment record
    record = {
        "run_id": uuid.uuid4().hex[:8],
        "date": datetime.now().strftime("%Y-%m-%d"),
        "author": author,
        "model": model_name,
        "seed": int(seed),
        "hyperparams": json.dumps(
            hyperparams,
            sort_keys=True,
            default=str
        ),
        "train_time_s": round(float(train_time_s), 3),
        "params_total": total_params,
        "params_trainable": trainable_params,
        "train_acc": round(float(train_acc), 6),
        "val_loss": round(float(val_loss), 6),
        "val_acc": round(float(val_acc), 6),
        "val_macro_f1": round(float(val_macro_f1), 6),
    }

    # Save results without deleting previous records
    log_file = Path(log_path)
    log_file.parent.mkdir(parents=True, exist_ok=True)

    new_row = pd.DataFrame(
        [record],
        columns=LOG_COLUMNS
    )

    if log_file.exists():
        old_log = pd.read_csv(log_file)

        for column in LOG_COLUMNS:
            if column not in old_log.columns:
                old_log[column] = np.nan

        old_log = old_log[LOG_COLUMNS]

        updated_log = pd.concat(
            [old_log, new_row],
            ignore_index=True
        )
    else:
        updated_log = new_row

    updated_log.to_csv(log_file, index=False)

    print(
        f"Run {record['run_id']} logged | "
        f"val_acc={record['val_acc']:.4f} | "
        f"val_macro_f1={record['val_macro_f1']:.4f} | "
        f"val_loss={record['val_loss']:.4f}"
    )

    return {
        "record": record,
        "history": history,
        "model": model
    }
