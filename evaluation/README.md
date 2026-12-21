# Evaluation

Evaluate saved models on the same held-out test rows in
`data/processed/test.csv`. The evaluator uses the class order in
`data/processed/label_classes.json`, loads images through `src/data.py`,
and resizes each batch to the model's input dimensions. Verify that the
saved model's output order and pixel scaling match training before
interpreting the metrics. A matching number of output classes alone does
not establish matching class order.

## Run it in Colab

Mount Drive and use the folder containing the class directories as
`--dataset-root`. The example assumes the project files have been cloned
to `/content/pv_eval` and the B and C models are in the Drive project folder.

```python
from google.colab import drive
drive.mount("/content/drive")
```

```bash
%cd /content
!git clone https://github.com/Manar267/PlantVillage-Neural-Network-Project.git pv_eval
%cd /content/pv_eval
!pip install -q -r requirements.txt
```

```python
from pathlib import Path
project = Path("/content/drive/MyDrive/PlantDiseaseProject")
root = project / "PlantVillage/Plant_leave_diseases_dataset_without_augmentation"
model_a = Path("/content/pv_eval/models/model_a_best.keras")
model_b = project / "models/best_vgg16_frozen.keras"
model_c = project / "models/model_c_224px_lr1e-05_seed42.keras"
assert root.is_dir()
assert all(p.is_file() for p in (model_a, model_b, model_c))
!python src/evaluate.py --dataset-root "{root}" --model "model_a={model_a}" --model "model_b={model_b}" --model "model_c={model_c}"
```

The evaluator loads the VGG preprocessing layers from
`src/models/preprocessing.py`. Model A may use 128×128 inputs while
the VGG models use 224×224. Resizing does not establish that the pixel
range matches training. Check each model's training pipeline, especially
if a VGG preprocessing layer is included in the saved model.

## Run locally

```bash
python src/evaluate.py --dataset-root /path/to/class_folders \
  --model model_a=models/model_a_best.keras \
  --model model_b=/path/to/best_vgg16_frozen.keras \
  --model model_c=/path/to/model_c_224px_lr1e-05_seed42.keras
```

Use repeated `--model NAME=PATH` arguments to evaluate a subset.
Run `python src/evaluate.py --help` for all options, including
`--test-csv`, `--label-classes`, `--batch-size` and `--results-dir`.
Use complete saved models for these commands. A weights-only checkpoint
requires rebuilding its architecture before evaluation.

## Outputs

Under `evaluation/results/`, each model has `metrics.json`,
`classification_report.csv`, `confusion_matrix.png`,
`confusion_matrix_normalized.png`, `roc_curve.png` and
`predictions.csv`. The `errors/` folder contains the lowest-confidence
mistakes per model. `summary.csv` contains the comparison.
