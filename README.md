# PlantVillage Neural Network Project

Course: AIE231 – Neural Networks  
Institution: Alamein International University  
Track: Image Classification  
Dataset: PlantVillage (`55,425` verified images across `39` classes in project split; TFDS catalog notes `54,303` images across `39` classes)

## Project status
Three models are trained and documented, the tuning and ablation results are logged, the test-set evaluator is `src/evaluate.py`, and the report and slides are in `report/`. Every number below comes from a file in this repository; where a number was not measured, the table says so.

## Dataset & Criteria Check
- **Sources:** TensorFlow Datasets (`https://www.tensorflow.org/datasets/catalog/plant_village`), Mendeley (`https://data.mendeley.com/datasets/tywbtsjrjv/1`), and original paper (`https://arxiv.org/abs/1511.08060`).
- **Version & Scope Note:** TFDS lists `54,303` images across `38` classes (excluding `Background_without_leaves`), while our project split contains `55,425` verified RGB images across `39` classes with zero missing values or duplicates.
- **Criteria Compliance:** Meets course project criteria—multi-class RGB leaf disease classification, sufficient image volume (`55,425` images across `39` classes), and clear evaluation setup using `Macro-F1` and held-out test evaluation.

## Planned models
1. Custom CNN (built from scratch in Keras)
2. VGG16 with frozen convolutional base (ImageNet weights)
3. Fine-tuned VGG16 (top layers unfrozen with a small learning rate; 3-seed evaluation)

## Problem Formulation

Smallholder farmers and agricultural extension workers need a reliable, automated way to identify plant species and leaf diseases from smartphone leaf images before infections spread across fields. Given a single RGB leaf image, the model predicts one of the plant species/disease classes in the PlantVillage dataset. Wrong predictions carry asymmetric costs: a **false negative** (classifying a diseased leaf as healthy) can allow a contagious crop disease to spread and reduce yield, whereas a **false positive** (classifying a healthy leaf as diseased) can cause unnecessary pesticide use and extra cost.

- **Input shape:** `(224, 224, 3)` RGB image (or `(128, 128, 3)` during fast baseline/ablation runs so each training run stays under 30 minutes on a free Colab/Kaggle GPU).
- **Output:** Probability distribution over the target classes (`Softmax` output layer).
- **Loss function:** `CategoricalCrossentropy` (for one-hot encoded labels) or `SparseCategoricalCrossentropy` (for integer class labels).
- **Primary metric:** **Macro-F1** (alongside per-class Recall and Confusion Matrix).
- **Why this metric:** PlantVillage has class imbalance across classes, so overall accuracy can be dominated by larger classes and hide poor performance on smaller or visually similar disease classes. Macro-F1 gives equal weight to every class so errors on minority classes are clearly reflected.

## Baseline & Model Results Summary

| Model | Split | Accuracy | Macro F1 | Notes |
| :--- | :--- | :---: | :---: | :--- |
| Simple Learned Baseline (LogReg, 32x32) | Val | `0.5870` | `0.4574` | Sampled subset (3k train / 1k val) |
| Simple Learned Baseline (LogReg, 32x32) | Test | `0.5970` | `0.4944` | Sampled subset (1k test) |
| Model A: Custom CNN (from scratch) | Val | `0.7119` | `0.6552` | 128x128 input; `models/model_a_best.keras`; from `models/model_a_metrics.json` |
| Model A: Custom CNN (from scratch) | Test | `0.7116` | `0.6573` | same file; re-scored on the same rows by `src/evaluate.py` |
| Model B: Pretrained CNN (Frozen Base) | Val | `0.9583` | `0.9473` | 128x128 input, 14,856,039 parameters of which 141,351 trainable |
| Model C: Fine-Tuned Pretrained CNN | Val | `0.9774` | `0.9713` | 224x224 input, block5 unfrozen, 7,220,775 trainable; 36 of 39 classes improved over B |
| Model B and Model C | Test | see `evaluation/results/summary.csv` | | produced by `python src/evaluate.py`, not estimated here |


## Evaluation

`src/evaluate.py` scores all three models on the shared held-out test set (`data/processed/test.csv`, 8,314 images across 39 classes), reusing the training preprocessing from `src/data.py` unchanged. Every model is scored on the same rows in file order, so Model A, Model B and Model C are directly comparable.

All three models in one run:

```bash
python src/evaluate.py
```

That command reads `models/model_a.keras`, `models/model_b.keras` and `models/model_c.keras` by default, and writes everything under `evaluation/results/`:

- `evaluation/results/model_a/`, `model_b/`, `model_c/`: `metrics.json` (every scalar, the per-class table and the confusion matrix), `classification_report.csv`, `confusion_matrix.png`, `confusion_matrix_normalized.png`, `roc_curve.png`, and `predictions.csv` with one row per test image.
- `evaluation/results/errors/<model>_worst.csv`: the 20 lowest-confidence mistakes for each model.
- `evaluation/results/summary.csv`: the headline metrics of the three models side by side.

Model files are git-ignored, so they are not in the repository. If a model is missing, name the ones you have with `--model NAME=PATH`. `evaluation/README.md` documents every option and every output file.

### Reproducing the results

The images and the trained models live in Colab, not in the repository. Paste the cell from the "Run it in Colab" section of [`evaluation/README.md`](evaluation/README.md#run-it-in-colab): it clones the repository, downloads the saved Model B and Model C from the shared Drive folder, finds the folder that holds the 39 class folders, runs `src/evaluate.py` on the test split, and zips `evaluation/results/` for download.

## Team Roles

| Member | Role(s) | Main Responsibilities |
| :--- | :--- | :--- |
| Rodina Mahmoud Adel Ghanem | Tech Lead & Baseline/Analysis Engineer (Merged Roles 1 & 3) | Problem formulation, repo coordination/reviews, final 3-seed run & summary table, EDA, baselines, and Model A comparison |
| Manar Samir (`Manar267`) | Experimentation Engineer | Repository setup, team coordination, experiment tracking, and hyperparameter tuning |
| Haneen Wael (`haneen-wael`) | Data Engineer | Data loading, cleaning, splitting, preprocessing pipeline, and imbalance/augmentation checks |
| Jana El-Manzalawy | Model Architect (Role 4) | Architecture design, parameter counts, regularization, and model module implementation |




## Repository layout
- `data/`: local dataset files; dataset contents are not committed to Git.
- `notebooks/`: exploratory analysis.
- `src/data.py`: data loading, cleaning, splitting and preprocessing.
- `src/models/`: model architectures.
- `src/experiments/`: controlled experiment runner and logging.
- `configs/`: shared configuration.
- `results/`: generated metrics and figures.
- `models/`: saved model artifacts.
- `app/`: demonstration application.

## Setup and running it

This is a Python project. On a clean machine or a fresh Colab session:

```bash
pip install -r requirements.txt
```

Then the one command that proves the checkout works, with no data and no GPU, in about half a minute:

```bash
python src/predict.py --check
```

It loads `models/model_a_best.keras` (the checkpoint that ships with the repository), prints the input size, the parameter count and the file size, runs one synthetic image through the model, and prints the top three classes. If that runs, the environment and the checkpoint are fine.

To classify a real leaf:

```bash
python src/predict.py --image path/to/leaf.jpg
python src/predict.py --model c --image path/to/leaf.jpg     # Model C, the final model
python src/predict.py --model c --folder path/to/folder      # every image in a folder
```

Model B and Model C are not in the repository, because a 58 MB and a 112 MB checkpoint do not belong in Git. Download them from the shared Drive folder:

```bash
pip install gdown
gdown 1FDUMLYtyKbYbqEOVnHZmuVqPZggslaJT -O models/model_b_seed42.keras
gdown 1eb7hPNMIhtjZcMPhPe7zCUQrPd4S9OSW -O models/model_c_224px_lr1e-05_seed42.keras
```

To reproduce the reported numbers you also need the images. Put the 39 class folders under `data/raw/PlantVillage`, or pass `--dataset-root` to the folder that holds them:

```bash
python src/evaluate.py                 # all three models on the held-out test split
python src/train_model_a.py --dataset-root data/raw/PlantVillage   # retrain Model A
```

`src/evaluate.py` writes `evaluation/results/summary.csv` and the per-model artefacts. It reads the test split once, in file order, and scores every model on the same rows.

The written deliverables are in `report/`: `REPORT.pdf` is the technical report and `SLIDES.pdf` is the deck for the discussion.

## Data Engineering Ablation Studies

The data engineering experiments compared the effect of training-only augmentation and balanced class weights using the custom CNN (Model A). The reference run used rotation and zoom augmentation together with class weights computed from the training labels. Two additional runs each removed one of these components while keeping the remaining settings fixed.

The runs used a random seed of 42, a batch size of 32 and five epochs on a Google Colab T4 GPU. For a faster comparison, we sampled 10% of the training split and 20% of the validation split per class. The test split was reserved for final evaluation.

### Results

The figure compares mean recall across the 39 classes on the validation subset. The run without augmentation achieved 46.41%, compared with 41.18% for the reference run. With augmentation enabled, the run without class weights achieved 37.25%, 3.93 percentage points below the reference.

![Data engineering ablation comparison](results/figures/recall_comparison.png)

These results are preliminary because the experiments used subsets and a short training schedule. Longer training and additional seeds would help establish whether the observed differences persist.

The notebook records the experiment log and per-class recall in the run output folder.
