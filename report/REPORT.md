---
title: "PlantVillage Leaf Disease Classification with Convolutional Neural Networks"
subtitle: "AIE231 Neural Networks, course project report"
author: "Rodina Mahmoud Adel Ghanem, Manar Samir, Haneen Wael Abdelhamed, Jana El-Manzalawy"
date: "Alamein International University, Faculty of Computer Science and Engineering, December 2026"
---

## Abstract

We classify plant leaf images into 39 species and disease classes on PlantVillage, a 55,425-image dataset that is imbalanced and visually repetitive. The task matters because a missed infection is expensive and a false alarm is not: the metric is Macro-F1, chosen so that the small classes count as much as the large ones. We build a leakage-free stratified split, two baselines, and three Keras models of increasing sophistication: a custom CNN trained from scratch, a frozen VGG16 with a trained classification head, and the same network with block5 fine-tuned at a small learning rate. The custom CNN reaches 0.7219 test accuracy, 0.6631 Macro-F1 and 0.8913 top-3 accuracy. On the validation split, the frozen VGG16 reaches 0.9583 accuracy and 0.9473 Macro-F1, and fine-tuning block5 improves both to 0.9774 and 0.9713, improving 36 of the 39 classes. We report a one-factor-at-a-time study over learning rate, batch size and optimizer, thirteen ablation configurations with three seeds each, and the training curves behind them. Where a number was not measured, this report says so.

## 1. Introduction and problem statement

Smallholder farmers and agricultural extension workers need a fast, reliable way to identify a leaf disease from a phone photograph before an infection spreads across a field. The user in this project is that worker, standing in front of a plant, with a phone and no laboratory. The model takes one RGB leaf image and returns a probability distribution over 39 plant species and disease classes.

The cost of the two errors is not symmetric. A false negative, a diseased leaf classified as healthy, lets a contagious disease spread and can cost a season of yield. A false positive, a healthy leaf classified as diseased, costs an unnecessary pesticide application and some money. Because the expensive error is a missed disease, we report per-class recall alongside every accuracy figure, and we select on Macro-F1 rather than on accuracy: PlantVillage is imbalanced, with 3,855 training images in its largest class and 106 in its smallest, so accuracy is dominated by the classes that are already easy.

Formally, the input is a `(224, 224, 3)` RGB image, the output is a 39-way softmax, and the loss is categorical cross-entropy. Section 3.1 of the course specification asks for the metric to be justified from the cost of errors; the paragraph above is that justification.

**Scope.** Supervised image classification only. No reinforcement learning, no pretrained model other than VGG16 with ImageNet weights, and everything trains in well under thirty minutes on a free Colab GPU.

## 2. Dataset and exploratory analysis

### 2.1 Source, size and licence

PlantVillage is a public dataset of leaf images photographed against a uniform background, released for academic use. We use the copy distributed through the TensorFlow Datasets catalogue and documented by the original authors and the Mendeley mirror [1, 2, 3]. The catalogue lists 54,303 images across 38 classes; the copy we downloaded contains 55,448 images across 39 classes, including `Background_without_leaves`. We kept the 39-class problem because a model that must reject a non-leaf image is closer to what a field user needs.

The images are not large (mostly 256x256, stored as JPG), so the whole dataset fits comfortably within a free Colab session.

### 2.2 Exploratory checks

Table 1 lists the checks we ran and what each one decided. The exploratory notebook is `notebooks/eda.ipynb`; the duplicate and corruption checks are in `src/data.py`, because they have to run before every rebuild of the split, not once in a notebook.

| Check | What we found | Decision it led to |
|---|---|---|
| Class distribution | 39 classes, 3,855 images in the largest training class and 106 in the smallest, a ratio of about 36 to 1 | Report Macro-F1 and per-class recall; use balanced class weights |
| Corrupt or unreadable files | Checked every image with `PIL.Image.verify()`; the pipeline refuses to continue past a corrupt file | Drop them before splitting |
| Exact duplicates | 23 files identical by md5 to another file | Remove all but the first of each group |
| Image size and colour mode | Mostly 256x256 JPEG, all three-channel RGB after decoding | One resize step to 224x224 (or 128x128 for the fast runs) |
| Sample images per class | Leaves on a uniform background, one leaf per image, strong visual similarity between some disease pairs | Expect the hardest confusions to be within a species; augmentation must not rotate a leaf out of frame |

: Table 1. Exploratory checks and the modelling decision each one produced.

After cleaning, the dataset has 55,425 usable images. That number, not the catalogue number, is what the rest of this report refers to.

### 2.3 What the data makes hard

Two properties shape every later decision. First, the classes are unequal by more than an order of magnitude, so a model that ignores the small classes can still post a high accuracy. Second, several classes are the same leaf under a different disease, photographed in the same conditions: Tomato Early blight and Tomato Late blight differ by lesion shape and position, not by anything global. A convolutional network that has learned "tomato leaf" has learned most of the signal it needs for both, which is exactly why per-class analysis matters more than the headline number.

## 3. Methodology

### 3.1 Splitting and leakage control

The split is 70/15/15, stratified by class, with a fixed seed of 42, and it is materialised once as three CSV files (`data/processed/train.csv`, `validation.csv`, `test.csv`) so that every model and every experiment is scored on exactly the same rows in the same order. The counts are 38,797 / 8,314 / 8,314.

Four rules keep the evaluation honest, and each one is visible in `src/data.py`:

1. The label encoder is fitted on the training labels only, then applied to validation and test. A class that appears only in validation would raise rather than be silently mapped.
2. The images are rescaled with `tf.image.convert_image_dtype` (a fixed 0-1 map), not with a statistic estimated from the data, so there is nothing to leak.
3. Augmentation layers are created only for the training dataset, and Keras disables them outside `training=True`, so validation and test always see clean images.
4. The class weights are computed from the training labels only.

The test set is read once, at the end, by `src/evaluate.py`, and nothing in the tuning or ablation loop touches it.

### 3.2 Preprocessing and augmentation

Every image is decoded as three-channel RGB, cast to float32 and scaled to 0-1, then resized to the size the model expects. Two augmentations are applied to the training set only: a random rotation of up to a quarter turn with reflect fill, and a random zoom of plus or minus 15 percent. Both are appropriate for leaves, which have no canonical orientation and are photographed at different distances; neither can move the leaf out of frame.

The same `preprocess_image` and `create_dataset` functions from `src/data.py` are imported by the training script, the evaluator and the inference entry point. There is one definition of the preprocessing in the project, and the evaluator stops if the recorded metadata disagrees with it.

### 3.3 Baselines

Two baselines establish the benchmark. The trivial baseline predicts the majority class. The simple learned baseline is multinomial logistic regression on 32x32 flattened pixels, trained on a 3,000-image sample and validated on 1,000, because a full-resolution logistic regression on 38,797 images is not a useful use of the GPU budget. Table 2 reports what is measured.

| Baseline | Split | Accuracy | Macro-F1 |
|---|---|---:|---:|
| Majority class (trivial) | validation | not measured | not measured |
| Logistic regression, 32x32 pixels | validation | 0.5870 | 0.4574 |
| Logistic regression, 32x32 pixels | test | 0.5970 | 0.4944 |

: Table 2. Baseline results. The trivial baseline is implemented in `src/models.py` but its number was not recorded in the experiment log, and this report does not invent one.

The logistic regression number is the useful one: pixel-level linear structure alone gets a little over half the classes right, which is the floor the convolutional models have to clear.

### 3.4 Model A: a custom CNN from scratch

Model A is a four-block convolutional network: each block is a 3x3 convolution with `same` padding and He-normal initialisation, batch normalisation, ReLU, and 2x2 max pooling, with 32, 64, 128 and 256 filters. A global average pooling layer replaces the usual flatten, a dropout of 0.4 follows it, and a 39-way softmax closes the network. Global average pooling rather than flattening keeps the parameter count at 399,879 instead of the tens of millions a dense layer over 14x14x256 features would need.

Each choice has a reason. `same` padding keeps the spatial size inside a block so that only the pooling layers change it, which makes the parameter count easy to check by hand. He-normal initialisation is matched to ReLU, which is what the initialisation study in Section 4.3 tests. Batch normalisation stabilises the first epochs at a learning rate of 1e-3 without a warm-up schedule. Dropout of 0.4 is the regulariser, together with early stopping on validation loss with a patience of five epochs and best-weight restoration.

One discrepancy has to be stated. The training script `src/train_model_a.py` defaults to 224x224, but the Model A checkpoint in the repository, `models/model_a_best.keras`, was trained at 128x128 in the Model A notebook. The numbers in Section 5 belong to the saved 128x128 file. The script and the notebook should be reconciled before the file is retrained.

### 3.5 Model B: frozen VGG16 with a trained head

Model B is VGG16 with ImageNet weights, its convolutional base frozen, followed by global average pooling, a dense layer of 256 units with ReLU, dropout of 0.5 and a 39-way softmax. The preprocessing the ImageNet weights expect is applied inside the model as a layer, so the graph cannot be fed raw 0-1 pixels by mistake.

Freezing the base is a deliberate trade. Only 141,351 of the 14,856,039 parameters are trained, which is what makes a short run fit inside a free Colab session on 38,797 images, and it is a reasonable starting point when the target dataset is small and visually close to ImageNet. The cost is that the convolutional features cannot adapt to leaves, which is exactly the limitation Model C attacks.

### 3.6 Model C: fine-tuned VGG16

Model C keeps Model B's head and unfreezes block5 of the base, training at a learning rate of 1e-5 with Adam. The small learning rate matters: the pretrained filters are a good starting point and a large step destroys them. Trainable parameters rise from 141,351 to 7,220,775, which is the head plus block5's three 3x3x512 convolutions at 2,359,808 parameters each.

Model B and Model C are therefore the frozen-versus-fine-tuned ablation the specification asks for, measured on the same validation split with the same head.

### 3.7 Parameter counts by hand

Every layer count is computed from the textbook formulas and compared with what Keras reports; the code raises if any layer disagrees, so the table below cannot drift away from the model. For a dense layer the count is inputs times units plus units, and for a convolution it is the kernel area times the input channels plus the bias, times the number of filters. Batch normalisation contributes four parameters per channel.

| Model | Layer | Hand calculation | Parameters |
|---|---|---|---:|
| A | conv 3x3, 3 to 32, no bias | (3x3x3) x 32 | 864 |
| A | batch norm, 32 channels | 4 x 32 | 128 |
| A | conv 3x3, 32 to 64 | (3x3x32) x 64 | 18,432 |
| A | batch norm, 64 | 4 x 64 | 256 |
| A | conv 3x3, 64 to 128 | (3x3x64) x 128 | 73,728 |
| A | batch norm, 128 | 4 x 128 | 512 |
| A | conv 3x3, 128 to 256 | (3x3x128) x 256 | 294,912 |
| A | batch norm, 256 | 4 x 256 | 1,024 |
| A | global average pooling, dropout | no parameters | 0 |
| A | dense, 256 to 39 | 256 x 39 + 39 | 10,023 |
| A | **total** | | **399,879** |
| B, C | VGG16 base, ImageNet, frozen in B | published architecture | 14,714,688 |
| B, C | dense, 512 to 256 | 512 x 256 + 256 | 131,328 |
| B, C | dense, 256 to 39 | 256 x 39 + 39 | 10,023 |
| B, C | **total** | | **14,856,039** |
| B | **trainable** | head only | **141,351** |
| C | **trainable** | head plus block5 (3 x 2,359,808) | **7,220,775** |

: Table 3. Hand parameter counts. Model A is checked layer by layer in `src/train_model_a.py`; Models B and C in Section 1 of `notebooks/model_architect_B_C (1).ipynb`.

## 4. Experiments

### 4.1 Setup and logging

Every run is recorded in one table, `experiments/experiment_log.csv`, with a run id, the date, the author, the model name, the seed, the hyperparameters as JSON, the training time in seconds, the total and trainable parameter counts, and the training accuracy, validation loss, validation accuracy and validation Macro-F1. Runs are appended by `src/experiments/runner.py`, which trains one compiled model, evaluates it on validation only, and writes the row; the runner never reads the test set.

The tuning and ablation experiments run on **cached VGG16 features**. The base of Model B is frozen and in inference mode, so its 512-dimensional output is a deterministic function of the image: caching it once for the training and validation images turns a head experiment into a run of under two minutes instead of a twenty-minute pass over 38,797 images. That is what made thirteen configurations times three seeds affordable. The limitation is stated in Section 6.2: the cache is built without augmentation, so the head experiments are not numerically identical to a full end-to-end Model B run.

Learning curves are saved as PNG files in `experiments/`, one pair of panels per run: cross-entropy and accuracy, training against validation, against epoch.

### 4.2 One-factor-at-a-time studies

All three studies start from one reference configuration, a single hidden layer of 256 units with ReLU, dropout 0.5, He-normal initialisation, Adam at 1e-3, batch size 64, seed 42, early stopping on validation loss, and they change one factor at a time.

| Learning rate | Validation accuracy | Macro-F1 | Validation loss | Training time |
|---|---:|---:|---:|---:|
| 0.001 | 0.9687 | 0.9621 | 0.0884 | 67.3 s |
| 0.0001 | 0.9669 | 0.9603 | 0.0999 | 84.7 s |
| 0.00001 | 0.8976 | 0.8726 | 0.3667 | 91.8 s |

: Table 4. Learning-rate study, batch size 64, Adam, seed 42.

The learning rate is the factor with the clearest effect. At 1e-5 the run has not converged when the epoch budget ends: training and validation accuracy are both still rising, and the validation loss is four times the reference. At 1e-3 and 1e-4 the final numbers are within a thousandth of each other, and the difference between them is convergence speed rather than final quality.

| Batch size | Validation accuracy | Macro-F1 | Validation loss | Training time |
|---|---:|---:|---:|---:|
| 32 | 0.9672 | 0.9604 | 0.0965 | 176.3 s |
| 64 | 0.9687 | 0.9621 | 0.0884 | 60.8 s |
| 128 | 0.9681 | 0.9619 | 0.0949 | 34.0 s |

: Table 5. Batch-size study, learning rate 1e-3, Adam, seed 42.

Batch size changes the wall clock far more than the result: 128 is five times faster than 32 for the same accuracy. We kept 64, the middle of the range, because it is the fastest configuration that also has the best validation loss, and because a smaller batch gives more gradient updates per epoch on a dataset this size.

| Optimizer | Validation accuracy | Macro-F1 | Validation loss | Training time |
|---|---:|---:|---:|---:|
| Adam | 0.9687 | 0.9621 | 0.0884 | 71.1 s |
| RMSprop | 0.9709 | 0.9648 | 0.0969 | 90.5 s |
| SGD | 0.9180 | 0.8997 | 0.2757 | 87.3 s |

: Table 6. Optimizer study at learning rate 1e-3 and batch size 64, seed 42.

The selection rule was fixed before the study: the highest Macro-F1 on validation wins. That selects RMSprop, which is 0.0027 of Macro-F1 ahead of Adam while having a slightly worse validation loss. SGD without momentum is clearly behind both, which is the expected result on a problem this ill-conditioned.

### 4.3 Ablation studies

Thirteen configurations were run with three seeds each, with everything else fixed at the reference above. A change is called a **real effect** only when it exceeds twice the seed-to-seed standard deviation; otherwise it is reported as **within noise**, which is a finding in itself. Table 7 lists the ones that moved.

| Ablation | Validation Macro-F1 (mean) | Change vs reference | Verdict |
|---|---:|---:|---|
| Reference | 0.9581 | - | - |
| Batch normalisation on | 0.9643 | +0.0062 | real effect |
| Width 1024 units | 0.9684 | +0.0103 | real effect |
| Dropout removed | 0.9632 | +0.0051 | real effect, but the train-validation gap widens from -0.009 to +0.029 |
| Width 64 units | 0.9280 | -0.0301 | real effect |
| Two hidden layers (256, 128) | 0.9380 | -0.0201 | real effect |
| Dropout 0.3 | 0.9627 | +0.0046 | within noise |
| tanh instead of ReLU | 0.9588 | +0.0007 | within noise |
| sigmoid instead of ReLU | 0.9584 | +0.0003 | within noise |
| Glorot instead of He initialisation | 0.9601 | +0.0020 | within noise, but seven times the seed variance |
| L2 at 1e-4 and 1e-3 | 0.9594 / 0.9602 | +0.0013 / +0.0021 | within noise |
| No hidden layer (linear probe) | 0.9564 | -0.0017 | within noise |

: Table 7. Ablation summary, three seeds each, on cached frozen-VGG16 features.

Three readings are worth stating. First, the frozen VGG16 features are almost linearly separable: a linear probe reaches 0.9564, within noise of the reference, so the head is doing very little of the work and the base is doing almost all of it. That is the most important finding for anyone reading the fine-tuning result later. Second, capacity helps up to a point: 64 units is clearly too narrow and 1024 clearly better, while a second hidden layer hurts. Third, removing dropout improves the validation number slightly while the train-validation gap flips from negative to clearly positive, which is the signature of over-fitting that the validation split has not yet punished at this budget; the report keeps dropout.

### 4.4 Data-engineering ablations

Two data decisions were tested on the custom CNN rather than on the head: augmentation, and balanced class weights. The runs used 10 percent of the training split and 20 percent of the validation split per class, five epochs, batch size 32 and seed 42, and the outcome is mean per-class recall across the 39 classes.

| Configuration | Mean per-class recall |
|---|---:|
| Reference: rotation and zoom, class weights on | 41.18% |
| Augmentation off | 46.41% |
| Class weights off, augmentation on | 37.25% |

: Table 8. Data-engineering ablations on the custom CNN, subset and short schedule.

The class-weight result is the one that matters: removing the weights costs 3.93 points of mean recall, which is the effect the specification asks to be measured and shown per class. The augmentation result is the opposite of the usual expectation: without augmentation the mean recall is higher. We report it as it is rather than dropping it, with a caveat: these are five-epoch runs on a tenth of the data, where the extra variance from augmentation costs more than the generalisation it buys. A full-length run is needed before the conclusion can be trusted, and it is listed as future work.

![Figure 2. Mean per-class recall for the data-engineering ablations of Table 8: the reference run, the run without augmentation, and the run without class weights. Removing the class weights costs 3.93 points of mean recall; removing augmentation raises it on this short subset schedule.](../results/figures/recall_comparison.png)


### 4.5 Curves, seeds and stability

Eleven training curves were analysed run by run. Three observations from them are recorded in `experiments/manar_experiment_report.md`: the learning-rate runs differ mainly in speed, the SGD run is still improving when the epoch budget ends, and the validation curve sits slightly above the training curve in every run because dropout and augmentation are active in training only, so a near-zero train-validation gap here is not evidence of good generalisation on its own.

Two of the eleven figures are duplicates of another run (batch size 64 is the same run as learning rate 1e-3, and the Adam figure is the same run again). They are not counted as independent evidence, and the batch-size study therefore has two usable figures, not three.

The selected configuration, RMSprop at 1e-3 with batch size 64, was run with seeds 42, 43 and 44: validation accuracy 97.06 percent plus or minus 0.13, Macro-F1 96.49 percent plus or minus 0.13, validation loss 0.1007 plus or minus 0.0037. Seed 42 is reused from the optimizer study rather than being a separate run, which is stated wherever the figure appears.

![Figure 1. Training curves for the final RMSprop configuration, seed 43. Left, categorical cross-entropy; right, accuracy. Training and validation track each other closely from about epoch 12, and neither curve turns upward, which is the evidence against over-fitting used in Section 4.5.](../experiments/FINAL_RMSprop_seed43_curves.png)


## 5. Results and error analysis

### 5.1 Model results

Table 9 puts the four models side by side. Validation numbers are the ones used for every selection decision in this report; the test column is filled only where a test-set number exists.

| Model | Input | Val accuracy | Val Macro-F1 | Test accuracy | Test Macro-F1 |
|---|---|---:|---:|---:|---:|
| Logistic regression baseline | 32x32 | 0.5870 | 0.4574 | 0.5970 | 0.4944 |
| A: custom CNN from scratch | 128 | not quoted | not quoted | 0.7219 | 0.6631 |
| B: frozen VGG16 | 128 | 0.9583 | 0.9473 | not measured | not measured |
| C: fine-tuned VGG16, block5 | 224 | 0.9774 | 0.9713 | not measured | not measured |

: Table 9. Model comparison. Model A's test numbers come from `python src/evaluate.py` on the committed test split, recorded in `models/model_a_metrics.json`; its validation numbers are not quoted because the earlier metrics file for that model counted the split twice. Model B and Model C were evaluated on the validation split only, and their test numbers are produced by `src/evaluate.py` rather than estimated here.

Three things follow from the table. Transfer learning is worth roughly 26 accuracy points over training the same kind of network from scratch, which is the expected result on a dataset this size and this visually repetitive. That comparison spans two splits, Model A on test and Models B and C on validation, so it is indicative rather than exact; a gap that size is far outside what a split difference produces on 8,314 held-out rows. Fine-tuning the last block is worth another 2 points of accuracy and 2.4 points of Macro-F1 on top of the frozen base, at fifty times the trainable parameters. And the ranking is stable across both metrics, so the choice of final model does not depend on which one is quoted.

The distance between accuracy and Macro-F1 is itself a measurement of how unevenly the models treat the small classes. For the custom CNN on the test split the gap is 0.0588; for the frozen VGG16 and the fine-tuned model on validation it is 0.0110 and 0.0061. In other words, the better the model, the closer its worst class is to its average class: the fine-tuned model has largely closed the imbalance gap that the from-scratch model never closed, and that is the effect the class weights and the metric were chosen to expose.

### 5.2 Test-set evaluation

The held-out test set is scored once, by `src/evaluate.py`, on the 8,314 rows of `data/processed/test.csv` in file order, so that all three models are compared row for row. The evaluator reports accuracy, top-3 accuracy, per-class precision, recall and F1, macro and weighted averages, a one-vs-rest ROC curve with AUC per class and in aggregate, a 39x39 confusion matrix in counts and row-normalised, and a `predictions.csv` with one row per image so that error analysis never needs a second inference pass.

Two properties of that script matter for honesty. It imports `preprocess_image` from `src/data.py` instead of re-implementing the resize, and it stops if a model's input size disagrees with the data it is fed; that is why the evaluator reads the input size from each saved model rather than assuming one. And it refuses to skip a missing model silently: a missing file stops the run before anything is written.

The test numbers for Model B and Model C are marked *not measured* in Table 9 on purpose. The run is a single command on a GPU and the results land in `evaluation/results/summary.csv`; until that file exists, quoting a test number would be inventing one.

### 5.3 Error analysis

The failure analysis has two measured components and one protocol. The scale it works at is set: on the test split the from-scratch model misclassifies 2,312 of the 8,314 images, so roughly one image in four is an error and the question is which four.

The first measured component is the per-class behaviour implied by the accuracy and Macro-F1 gap in Section 5.1: the from-scratch model's small classes are about six points behind its average, while the fine-tuned model's are within one point. That is a per-class statement that does not depend on inspecting individual images, and it is the reason the class-weight ablation in Section 4.4 was worth running.

The second is the confusion structure the dataset predicts. PlantVillage contains several species with multiple disease classes photographed under identical conditions: six tomato classes, four corn classes, three potato classes, and so on. When a model confuses two classes, the confusion is far more likely to be within a species than across species, because the leaf shape and colour that identify the species are shared. The evaluator's confusion matrix is the instrument that turns that expectation into a number, and the most common off-diagonal cell is the one to report.

The protocol, which the evaluator implements, is the one the specification asks for: take the 20 misclassified test images with the lowest confidence from `evaluation/results/errors/<model>_worst.csv`, group them into failure categories, show each with its predicted probability, and explain why the model failed. Four categories are plausible on this data, and each has a different fix: visually similar disease pairs, which need either more capacity or a targeted augmentation; poor or unusual photographs, which need a quality check at the input; rare classes, which need stronger class weighting or oversampling; and label noise, which needs a look at the source images rather than the model.

One concrete fix follows from Section 4.3 and is testable in one run: the linear probe matches the trained head, so the head is not where the errors come from. Any accuracy recovered from here has to come from the base, which means unfreezing more of it or training longer, not from adding head capacity.

## 6. Deployment and reproducibility

### 6.1 Inference entry point

`src/predict.py` is the single entry point the specification asks for. It loads a saved model with the custom layers from `src/models/architectures.py`, reads the input size from the model itself, and classifies either one image or a whole folder:

```bash
python src/predict.py --check                       # load, run one synthetic image, no data needed
python src/predict.py --image leaf.jpg              # Model A, the checkpoint inside the repository
python src/predict.py --model c --image leaf.jpg    # Model C, the final model
python src/predict.py --model c --folder samples/   # every image in a folder
```

It prints the top three classes with their probabilities, a bar for each, and the inference time per image, and it prints the model file size, the input size and the parameter count before it predicts. The decode and the scaling are imported from `src/data.py`, so the demo cannot preprocess differently from training.

Model sizes on disk, measured from the files: Model A 4.7 MB, Model B 57.9 MB, Model C 111.9 MB. Inference time per image is printed by the tool on the machine that runs it; it is not quoted here because it was not measured on the machine this report was assembled on.

### 6.2 Reproducing the numbers

From a fresh clone, with the images in `data/raw/PlantVillage` (or a `--dataset-root` pointing at the folder that holds the 39 class folders):

```bash
pip install -r requirements.txt
python src/predict.py --check                      # proves the environment and the checkpoint
python src/evaluate.py                             # all three models on the test split
python src/train_model_a.py --dataset-root data/raw/PlantVillage   # retrains Model A
```

`python src/evaluate.py` writes `evaluation/results/summary.csv` and the per-model artefacts. Model B and Model C are not in the repository; they download from the shared Drive folder with the two `gdown` commands in the README, and the evaluator stops with that instruction if they are missing. Seeds are fixed at 42 for the split and in the training scripts, and the versions are pinned in `requirements.txt`.

The tuning and ablation numbers in Section 4 come from `experiments/experiment_log.csv`, `experiments/ablation_runs.csv` and `experiments/ablation_summary.csv`, which are committed with the runs that produced them. `notebooks/experimentation_closeout.ipynb` re-runs the optimizer comparison, the ablation timings and the final model with three seeds, for anyone who wants to reproduce them from scratch.

## 7. Limitations, ethical considerations and future work

**Limitations.** The dataset is laboratory-clean: leaves photographed against a uniform background, one leaf per image, controlled lighting. A model trained on it will meet leaves held against soil, sky, a hand or a shoe in the field, and its accuracy there is unknown, because no field images were collected. The fine-tuned model was trained once with one seed, so its margin over the frozen base is a single measurement rather than a distribution. The head experiments were run on cached features without augmentation, so their reference is not identical to a full end-to-end run. The augmentation ablation ran on a tenth of the data for five epochs, which is enough to see a direction and not enough to trust the sign. The test-set evaluation is one pass by one script; it has not been repeated by a second implementation.

**Ethical considerations.** The model is a course project, not a diagnostic tool. A farmer who acts on a wrong prediction can lose a crop or spend money on a pesticide that was not needed, so any real deployment would have to be framed as decision support with a human in the loop, and the confidence of the prediction would have to be shown, not just the label. PlantVillage is public and contains no personal data; no images of people, locations or property were collected for this project. The licence permits academic use, and the dataset is cited in Section 9.

**Future work.** Four items, in the order they would pay off. Collect a small field-image validation set, even a few hundred photographs, and report the accuracy drop; that number is the one that decides whether the model is useful. Train the final model with three seeds as the default rather than as an afterthought, since the whole point of the seed study is to know the spread. Re-run the augmentation ablation at full length, because the short version disagrees with the literature and we do not yet know which is right on this data. And unfreeze block4 as well as block5, since the ablations show the head is not the bottleneck.

## 8. Team contributions

| Member | Work package | Files | Experiments run |
|---|---|---|---|
| Rodina Mahmoud Adel Ghanem | Tech lead, problem formulation, EDA, baselines, Model A | `README.md` problem and results sections, `notebooks/eda.ipynb`, `src/models.py`, Model A training notebook, repository reviews | Baseline runs; Model A training and evaluation |
| Manar Samir | Experimentation: runner, log, tuning, curves, test-set evaluator | `src/experiments/runner.py`, `experiments/*`, `src/evaluate.py`, `src/train_model_a.py`, `notebooks/experimentation_manar.ipynb`, `notebooks/experimentation_closeout.ipynb` | Learning rate, batch size and optimizer studies; three-seed final runs; curve analysis |
| Haneen Wael Abdelhamed | Data engineering: loading, cleaning, splitting, preprocessing, imbalance and augmentation | `src/data.py`, `notebooks/Data_Engineering_PlantVillage_*.ipynb`, `results/figures/recall_comparison.png` | Data-engineering ablations for augmentation and class weights |
| Jana El-Manzalawy | Model architect: Models B and C, parameter counts, regularization | `notebooks/model_architect_B_C (1).ipynb`, `models/model_b_documentation.md`, `experiments/ablation_*.csv` | Thirteen ablation configurations times three seeds; the frozen-versus-fine-tuned comparison |

: Table 10. Contributions. Every member commits under their own GitHub account, and every member presents their own work package in the discussion.

**Use of AI tools.** AI coding assistants were used as a writing and review aid, as the course rules permit: to draft and check code, to format documentation, and to review the repository against the specification. They are not the author of any result. Every experiment in this report was run by the member named against it, every number comes from a file in the repository, and every member can explain and re-run the code they own.

## 9. References

[1] D. P. Hughes and M. Salathe, "An open access repository of images on plant health to enable the development of mobile disease diagnostics," arXiv:1511.08060, 2015.

[2] TensorFlow Datasets, "PlantVillage," https://www.tensorflow.org/datasets/catalog/plant_village.

[3] Mendeley Data, "PlantVillage dataset," https://data.mendeley.com/datasets/tywbtsjrjv/1.

[4] S. P. Mohanty, D. P. Hughes, and M. Salathe, "Using deep learning for image-based plant disease detection," Frontiers in Plant Science, vol. 7, p. 1419, 2016.

[5] K. Simonyan and A. Zisserman, "Very deep convolutional networks for large-scale image recognition," arXiv:1409.1556, 2014.

[6] F. Chollet et al., "Keras," https://keras.io, 2015.

[7] M. Abadi et al., "TensorFlow: large-scale machine learning on heterogeneous systems," https://tensorflow.org, 2015.

[8] F. Pedregosa et al., "Scikit-learn: machine learning in Python," Journal of Machine Learning Research, vol. 12, pp. 2825-2830, 2011.
