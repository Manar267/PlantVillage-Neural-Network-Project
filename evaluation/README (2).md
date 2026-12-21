# Evaluation

Final held-out test evaluation for the three models, following the AIE231 spec section 3.6: one shared test set, the training preprocessing reused unchanged, accuracy, macro and weighted precision/recall/F1, per-class metrics, top-3 accuracy, a one-vs-rest ROC with AUC, a confusion matrix, and an error-analysis list.

The evaluator is `src/evaluate.py`. It reads the test split once, in file order, and scores every model on exactly the same rows, so Model A, Model B and Model C are directly comparable.

## Before running

1. Install the project dependencies: `pip install -r requirements.txt`.
2. Have the processed split in place: `data/processed/test.csv`, `label_classes.json`, `preprocessing_info.json` (already committed).
3. Have the raw images. The paths in `test.csv` are relative to the folder that holds the class folders. The default root is `data/raw/PlantVillage`; pass `--dataset-root` if the images live elsewhere.
4. Put the trained models in `models/`: `model_a.keras`, `model_b.keras`, `model_c.keras`. Model files are git-ignored, so they are not in the repository. In practice Model A has no saved file yet, so the default all-three run stops and says so; name the models you do have with `--model NAME=PATH`.
5. `.weights.h5` files are checkpoints, not models. This script needs the full saved model; load a checkpoint into its architecture and `model.save(...)` a `.keras` file first.

## Commands

All three models in one run (writes the three result folders and the comparison table):

```bash
python src/evaluate.py
```

One model at a time:

```bash
python src/evaluate.py --model models/model_a.keras --name model_a
python src/evaluate.py --model models/model_b.keras --name model_b
python src/evaluate.py --model models/model_c.keras --name model_c
```

The same thing in one command with explicit names:

```bash
python src/evaluate.py \
  --model model_a=models/model_a.keras \
  --model model_b=models/model_b.keras \
  --model model_c=models/model_c.keras
```

Options:

| Option | Default | Meaning |
|---|---|---|
| `--model [NAME=]PATH` | the three paths above | Repeatable. With `NAME=PATH` the output folder is `evaluation/results/NAME/`. |
| `--name NAME` | file stem | Name for a single `--model PATH` run. |
| `--test-csv PATH` | `data/processed/test.csv` | Test split. |
| `--dataset-root PATH` | `data/raw/PlantVillage` | Folder the CSV paths are relative to. |
| `--label-classes PATH` | `data/processed/label_classes.json` | Class order, matching the training `LabelEncoder`. |
| `--preprocessing-info PATH` | `data/processed/preprocessing_info.json` | Recorded preprocessing, checked against `src/data.py`. |
| `--results-dir PATH` | `evaluation/results` | Where artefacts go. |
| `--batch-size N` | 32 | Inference batch size. |
| `--seed N` | `training.seed` from `configs/config.yaml` | Seed recorded in `metrics.json`. |
| `--worst-k N` | 20 | Rows in the worst-error list. |

`summary.csv` keeps one row per model name, so running the models one at a time still produces a single comparison table.

## Run it in Colab

The images live in Colab, not in the repository, so this is the usual way to run it. Paste this cell into a Colab notebook: it clones the evaluation branch, fetches the two saved models from the [shared Drive folder](https://drive.google.com/drive/folders/14fGn21lCo5K95fxMgC9_c9w2myMOuJpP), finds the folder that holds the 39 class folders, evaluates Model B and Model C on `data/processed/test.csv`, and zips the results for download.

```python
# PlantVillage evaluation: Model B and Model C on the shared test split.
!git clone -q -b feature/evaluation https://github.com/Manar267/PlantVillage-Neural-Network-Project.git /content/pv_eval
%cd /content/pv_eval
!pip install -q gdown scikit-learn matplotlib

# saved models from the shared Drive folder (https://drive.google.com/drive/folders/14fGn21lCo5K95fxMgC9_c9w2myMOuJpP) (skip if they are already in models/)
!gdown -q 1FDUMLYtyKbYbqEOVnHZmuVqPZggslaJT -O models/model_b_seed42.keras
!gdown -q 1eb7hPNMIhtjZcMPhPe7zCUQrPd4S9OSW -O models/model_c_224px_lr1e-05_seed42.keras

import json, os
CLASSES = json.load(open("data/processed/label_classes.json"))

def find_root():
    """The folder whose immediate subfolders are the 39 class folders."""
    for base in ("/content/PlantVillage", "/content"):
        if not os.path.isdir(base):
            continue
        for dirpath, dirnames, _ in os.walk(base):
            if set(CLASSES) <= set(dirnames):
                return dirpath
            dirnames[:] = [d for d in dirnames if d not in {"drive", "__pycache__"}]
    raise SystemExit("no folder under /content holds all 39 class folders")

ROOT = find_root()
print("dataset root:", ROOT)

!python src/evaluate.py --dataset-root "{ROOT}" \
  --model model_b=models/model_b_seed42.keras \
  --model model_c=models/model_c_224px_lr1e-05_seed42.keras

!cd evaluation && zip -qr /content/evaluation_results.zip results && ls -lh /content/evaluation_results.zip
```

Notes on that cell:

- Model A is not in the repository or the [Drive folder](https://drive.google.com/drive/folders/14fGn21lCo5K95fxMgC9_c9w2myMOuJpP), so it is not in the run. Once it is trained and saved, add `--model model_a=models/model_a.keras` and the summary table picks it up.
- If a model was saved with a custom layer (`VGGPreprocess`, `VGG16Preprocessing`), the load fails with a message naming it. Export the class from `src/models/architectures.py` as `CUSTOM_OBJECTS`, or run the cell in the session that built the model; the script passes any `CUSTOM_OBJECTS` it finds to `load_model`.
- `ckpt_modelC.weights.h5` and `ckpt_run2.weights.h5` are weights-only checkpoints. The script refuses them on purpose; re-save the architecture plus weights as a `.keras` file.

## Outputs

```
evaluation/results/
├── model_a/
│   ├── metrics.json
│   ├── classification_report.csv
│   ├── confusion_matrix.png
│   ├── confusion_matrix_normalized.png
│   ├── roc_curve.png
│   └── predictions.csv
├── model_b/   (same six files)
├── model_c/   (same six files)
├── errors/
│   ├── model_a_worst.csv
│   ├── model_b_worst.csv
│   └── model_c_worst.csv
└── summary.csv
```

| File | Contents |
|---|---|
| `metrics.json` | Every scalar (accuracy, top-3 accuracy, macro and weighted precision/recall/F1, ROC AUC macro/weighted/micro one-vs-rest), the full per-class table, the confusion matrix with its class order, the class list and index map, the model path, the test CSV and row count, the dataset root, the preprocessing module and image size, the timestamp, and the seed with its source. |
| `classification_report.csv` | One row per class (`class`, `readable_name`, `precision`, `recall`, `f1`, `support`) plus `macro avg` and `weighted avg` rows. |
| `confusion_matrix.png` | Counts, 39x39, labelled with readable class names (`Tomato___Bacterial_spot` becomes `Tomato: Bacterial spot`). |
| `confusion_matrix_normalized.png` | The same matrix normalised per true class, so class size does not hide errors. |
| `roc_curve.png` | Left: one-vs-rest ROC for every class (thin lines) with the macro and micro averages. Right: per-class AUC bars. The per-class AUC values are also in `metrics.json`. |
| `predictions.csv` | One row per test image: `image_path`, `true_label`, `predicted_label`, `confidence`, `correct`, `top3_labels`. Error analysis works from this file without re-running inference. |
| `summary.csv` | One row per model with the headline metrics side by side, ordered A, B, C. |
| `errors/<model>_worst.csv` | The 20 misclassified test images with the lowest confidence, same columns as `predictions.csv`. |

Everything under `evaluation/results/` is generated. Delete the folder and re-run to rebuild it; nothing there is edited by hand.

## How the evaluation stays honest

- **One test set.** `test.csv` is read once and every model is scored on those rows in file order (`shuffle=False`), so the models are comparable row for row.
- **No duplicated preprocessing.** The script imports `preprocess_image` and `create_dataset` from `src/data.py`, the same functions training used, instead of re-implementing a resize or a rescale. `preprocessing_info.json` is cross-checked against `src/data.py` (224x224, 0-1), and the run stops if they disagree or if a model expects a different input shape.
- **No silent skipping.** A missing model file stops the run with the exact paths it looked for, before anything is written.
- **No augmentation at inference.** The augmentation layers from `src/data.py` are training-only; Keras disables them outside `training=True`, so evaluation sees deterministic inputs.
- **Multi-class ROC.** AUC is one-vs-rest over all classes, reported per class and macro, weighted and micro averaged.

Note: `src/data.py` is the single data module for the project; the stub package `src/data/` was removed, so `import src.data` resolves to it.
