
# Experimentation Engineer Report
## AIE231 - PlantVillage Neural Networks Project

**Responsible Role:** Experimentation Engineer
**Experiment Author:** Manar

---

## 1. Experimentation Setup

- Dataset: PlantVillage
- Number of classes: 39
- Training samples: 38,796
- Validation samples: 8,314
- Feature extractor: Frozen VGG16 + Global Average Pooling
- Feature dimension: 512
- Evaluation: Validation set only
- Test set: Not used

---

## 2. Learning Rate Tuning

| Learning Rate | Validation Accuracy | Macro-F1 | Validation Loss |
|---|---:|---:|---:|
| 0.001 | 96.87% | 96.21% | 0.0884 |
| 0.0001 | 96.69% | 96.03% | 0.0999 |
| 0.00001 | 89.76% | 87.26% | 0.3667 |

**Selected Learning Rate: 0.001**

It achieved the best Macro-F1 and validation loss among the tested values.

---

## 3. Batch Size Tuning

| Batch Size | Validation Accuracy | Macro-F1 | Training Time |
|---|---:|---:|---:|
| 32 | 96.72% | 96.04% | 176.3 s |
| 64 | 96.87% | 96.21% | 60.8 s |
| 128 | 96.81% | 96.19% | 34.0 s |

**Selected Batch Size: 64**

It provided the best validation metrics, while batch size 128 was faster.

---

## 4. Optimizer Comparison

| Optimizer | Validation Accuracy | Macro-F1 | Validation Loss |
|---|---:|---:|---:|
| Adam | 96.87% | 96.21% | 0.0884 |
| RMSprop | 97.09% | 96.48% | 0.0969 |
| SGD | 91.80% | 89.97% | 0.2757 |

**Selected Optimizer: RMSprop**

RMSprop achieved the highest validation accuracy and Macro-F1.
Adam achieved the lowest validation loss.

Macro-F1 was used as the primary selection metric.

---

## 5. Final Configuration

- Learning Rate: 0.001
- Batch Size: 64
- Optimizer: RMSprop
- Seeds: 42, 43, 44
- Maximum Epochs: 40
- Early Stopping Patience: 3

### Final Results (Mean ± Sample Standard Deviation)

| Metric | Mean ± Std |
|---|---:|
| Validation Accuracy | 97.06% ± 0.13% |
| Validation Macro-F1 | 96.49% ± 0.13% |
| Validation Loss | 0.1007 ± 0.0037 |

Seed 42 reused the TUNE_OPT_RMSprop run.
Seeds 43 and 44 were recorded as separate final runs.

---

## 6. Ablation Study

The project contains 13 ablation configurations, each evaluated using 3 seeds.

Notable observations:

- Batch Normalization improved mean Macro-F1 compared with the reference.
- A hidden layer with 1024 units achieved the highest ablation Macro-F1, with a higher parameter count.
- Removing dropout increased the train-validation gap, suggesting possible overfitting.
- Smaller and deeper alternative architectures showed lower Macro-F1 in the tested setup.

Ablation training times were not recorded in the experiment log.

---

## 7. Generated Artifacts

The experiments folder contains:

- experiment_log.csv
- ablation_runs.csv
- ablation_summary.csv
- Learning curve PNG files for the tuning and final runs.

---

## 8. Limitations

- All reported model-selection results are based on the validation set.
- The test set has not been evaluated.
- The tuning experiments used a frozen VGG16 feature extractor and a trainable classification head.
- Some runs reached the maximum epoch limit; this should be considered when interpreting convergence.
- The ablation experiment log does not contain training-time measurements.

The test set should only be evaluated once after the team approves the final model.
