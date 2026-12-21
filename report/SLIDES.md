# PlantVillage Leaf Disease Classification

## Slide 1 — PlantVillage leaf disease classification

39 classes, 55,425 images, three Keras models, one discussion

Rodina Mahmoud Adel Ghanem · Manar Samir · Haneen Wael Abdelhamed · Jana El-Manzalawy
AIE231 Neural Networks · Alamein International University · December 2026

> The headline: a fine-tuned VGG16 reaches **0.9774 validation accuracy and 0.9713 Macro-F1**, 26 accuracy points above the same kind of network trained from scratch, and 2 points above its own frozen base.

## Slide 2 — Problem and metric (rubric 1.1, 1.2)

**Who the user is.** A farmer or extension worker with a phone, in front of a plant, with no laboratory.

**What the model does.** One RGB leaf image in, a probability over 39 species and disease classes out.

**What a wrong prediction costs.**
- False negative (diseased called healthy): the infection spreads. A season of yield.
- False positive (healthy called diseased): an unnecessary pesticide. Money, not a crop.

**So the metric is Macro-F1**, not accuracy: the cost is asymmetric, and PlantVillage has 3,855 training images in its largest class against 106 in its smallest. Accuracy would reward the classes that are already easy.

Input (224,224,3) · output 39-way softmax · loss categorical cross-entropy.

## Slide 3 — Data and what the EDA decided (rubric 1.3, 1.4)

**55,448 images found · 23 exact duplicates removed · 55,425 usable · 39 classes**

| What we checked | What we found | What it decided |
|---|---|---|
| Class distribution | 3,855 vs 106 in train, about 36 to 1 | Macro-F1 and balanced class weights |
| Corrupt files | Verified every image before use | Drop before splitting |
| Duplicates | 23 identical by md5 | Keep one of each |
| Size and mode | 256x256 JPEG, RGB | One resize to 224 (128 for fast runs) |
| Samples per class | Uniform background, one leaf, near-identical disease pairs | Expect within-species confusions |

## Slide 4 — Data engineering: the honest split (rubric 2.1 to 2.3)

**70 / 15 / 15, stratified, seed 42 → 38,797 / 8,314 / 8,314**

Four rules, all visible in `src/data.py`:
1. Label encoder fitted on **train only**.
2. Fixed 0-1 rescale, no statistic estimated from the data, so nothing to leak.
3. Augmentation (rotation, zoom) on **training only**; Keras disables it at inference.
4. Class weights computed from **training labels only**.

**Measured effect of the imbalance treatment:** mean per-class recall 41.18% with class weights, **37.25% without**, on the same subset schedule. A 3.93-point cost, measured, not assumed.

## Slide 5 — Baselines: the floor (rubric 2.4)

| Baseline | Split | Accuracy | Macro-F1 |
|---|---|---:|---:|
| Majority class | validation | not recorded | not recorded |
| Logistic regression, 32x32 pixels | validation | 0.5870 | 0.4574 |
| Logistic regression, 32x32 pixels | test | 0.5970 | 0.4944 |

A linear model on raw pixels gets a little over half the classes right. That is the number every deep model has to beat, and it is why a 0.72 from-scratch CNN is a real result rather than a failure.

The trivial baseline is implemented; its number was not logged, and we say so rather than inventing one.

## Slide 6 — Three models, counted by hand (rubric 3.1, 3.2)

| | Model A | Model B | Model C |
|---|---|---|---|
| What | custom CNN, from scratch | VGG16 frozen + head | VGG16, block5 unfrozen |
| Input | 128 | 128 | 224 |
| Parameters | **399,879** | **14,856,039** | **14,856,039** |
| Trainable | 399,879 | **141,351** | **7,220,775** |
| Accuracy | **0.7219** (test) | 0.9583 (val) | **0.9774** (val) |
| Macro-F1 | **0.6631** (test) | 0.9473 (val) | **0.9713** (val) |

Every layer is computed by formula and **asserted against Keras** — the script exits if a single layer disagrees. Conv: (F·F·C_in + 1) × filters. Dense: in × units + units. BatchNorm: 4 × channels.

## Slide 7 — Training, gradient and regularization (rubric 3.4, 3.5)

**One manual training step, written out:** forward pass, hand-written cross-entropy, gradients, update.
- Hand cross-entropy **10.524691** against Keras **10.524693** — equal to six decimals.
- Manual w ← w − lr·g against Keras SGD: max difference **0.00e+00**.
- Loss over 20 steps: **12.12 → 3.9**, plotted.

**Regularization:** dropout 0.4 in A, 0.5 in B and C, early stopping on validation loss with best-weight restoration, and ReduceLROnPlateau for B. The ablation shows removing dropout raises the validation score by 0.005 **while the train-validation gap flips from −0.009 to +0.029**: over-fitting the validation split has not punished yet, so dropout stays.

## Slide 8 — Tuning: one factor at a time (rubric 4.2)

| Learning rate | Val accuracy | Macro-F1 |
|---|---:|---:|
| 0.001 | 0.9687 | 0.9621 |
| 0.0001 | 0.9669 | 0.9603 |
| 0.00001 | 0.8976 | 0.8726 — not converged |

| Batch size | Val accuracy | Time |
|---|---:|---:|
| 32 | 0.9672 | 176.3 s |
| 64 | 0.9687 | 60.8 s |
| 128 | 0.9681 | 34.0 s |

| Optimizer | Val accuracy | Macro-F1 |
|---|---:|---:|
| Adam | 0.9687 | 0.9621 |
| **RMSprop** | **0.9709** | **0.9648** |
| SGD | 0.9180 | 0.8997 |

Selection rule fixed in advance: highest Macro-F1 on validation. Batch size changes the clock far more than the score.

## Slide 9 — Thirteen ablations, three seeds each (rubric 4.3, 4.4)

A change counts only if it beats **twice the seed standard deviation**. Everything else is reported as *within noise*.

**Real effects:** BatchNorm +0.0062 · width 1024 +0.0103 · width 64 −0.0301 · two hidden layers −0.0201 · dropout off +0.0051 but the gap widens.

**Within noise:** tanh, sigmoid, Glorot initialisation, L2 at both strengths, dropout 0.3.

**The finding that matters:** a **linear probe reaches 0.9564**, within noise of the 0.9581 reference. The frozen VGG16 features are almost linearly separable, so the head does very little work and the base does almost all of it. Further accuracy has to come from the base.

## Slide 10 — Results and where it fails (rubric 5.1 to 5.3)

**Accuracy minus Macro-F1 measures how badly the small classes are treated:**

| Model | Accuracy | Macro-F1 | Gap |
|---|---:|---:|---:|
| A, from scratch (test) | 0.7219 | 0.6631 | **0.0588** |
| B, frozen VGG16 | 0.9583 | 0.9473 | 0.0110 |
| C, fine-tuned | 0.9774 | 0.9713 | **0.0061** |

Fine-tuning did not only raise the average, it closed the imbalance gap: 36 of 39 classes improved.

**Error analysis protocol:** the 20 lowest-confidence mistakes, grouped into four categories (similar disease pairs, poor photographs, rare classes, label noise), each with its predicted probability. The evaluator writes them to `evaluation/results/errors/`.

**The one fix we would test next:** unfreeze block4, not the head. The linear probe says the head is not the bottleneck.

## Slide 11 — Live demo, click by click (rubric 8.2)

**Before you start:** repository open, `evaluation/results/` open, demo video already on Canvas, second Colab session ready.

1. `python src/predict.py --check` — loads Model C, prints input size, parameters, file size, and runs one synthetic image. Proves the environment in 30 seconds.
2. `python src/predict.py --model c --image <unseen leaf>` — top-3 with probabilities and a bar each, plus inference time per image.
3. Same command on a second unseen image, ideally one the model gets wrong.
4. `evaluation/results/model_c/confusion_matrix.png` — the most common confusion, named.
5. `evaluation/results/errors/model_c_worst.csv` — one row: true label, predicted label, confidence, and why.

**Say the failure out loud.** The rubric gives marks for showing one, not for hiding it.

## Slide 12 — The questions we expect

**Why Macro-F1?** The cost is a missed disease, and the classes are 36 to 1 apart; accuracy hides the small ones.

**Why is Model A so much weaker?** Trained from scratch at 128 on a short schedule against ImageNet features. That gap is the reason transfer learning is the headline, and it is the honest cost of a small dataset.

**Why RMSprop over Adam?** Fixed rule, highest Macro-F1: 0.9648 against 0.9621. Adam had the lower loss, and we say so.

**Which is the final model, and did you tune on the test set?** Model C. Every selection used validation only; the test set is read once by `src/evaluate.py`.

**Why train heads on cached features?** The frozen base is a fixed function, so caching is mathematically the same and made 13 configurations × 3 seeds affordable. The cache is built without augmentation, which we state as a limitation.

**What would you do with one more week?** A field-image validation set, three seeds on the final model as the default, and block4 unfrozen.
