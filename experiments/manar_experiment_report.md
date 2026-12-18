# Experimentation Engineer Report
## AIE231 – PlantVillage Neural Networks Project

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

## 6. Learning Curves Analysis and Interpretation

### 6.1 Scope and Method

Eleven training runs were analysed: three learning rates (0.001, 0.0001, 1e-05), three batch sizes (32, 64, 128), three optimizers (Adam, RMSprop, SGD), and two final RMSprop runs with different random seeds (43 and 44).

Each figure plots loss on the left and accuracy on the right against epoch, with training in blue and validation in orange.

Values quoted here are read from the plotted curves and are approximate to the resolution of the axes, roughly 0.005 in accuracy and 0.01 in loss.

### 6.2 Individual Runs

**Learning Rate Runs**

The learning-rate runs differ mainly in speed.

- At 0.001, the model reaches about 0.96 training and 0.97 validation accuracy by epoch 11 and stays there to epoch 25. Both losses fall to about 0.09 or below over the same period, with a single visible step in the training loss at epoch 9.
- At 0.0001, the run starts from a much higher loss, about 3.9 training and 1.5 validation, converges smoothly and monotonically, and reaches the same region, about 0.96 training and 0.97 validation accuracy, only at epoch 35.
- At 1e-05, the run is far from converged when it stops at epoch 39: about 0.80 training and 0.90 validation accuracy, both still rising, with training accuracy about 0.10 below validation and training loss about 0.28 above it.

**Batch Size Runs**

The batch-size runs converge to the same place.

- With batch size 32, the model reaches about 0.961 training and 0.967 validation accuracy, with both losses near 0.10. Both panels are flat from about epoch 10 to epoch 39.
- With batch size 128, the same final region is reached, about 0.966 training and 0.968 validation accuracy, but the plateau arrives around epoch 15 and the validation curve shows small fluctuations between epochs 9 and 11.
- The batch-size 64 figure is identical to the learning-rate 0.001 figure apart from its title, so it is not treated as separate evidence in this report.

**Optimizer Runs**

The optimizer runs separate clearly.

- RMSprop converges fastest and highest of the three, to about 0.972 validation accuracy, with a plateau from about epoch 10 to 14 and one visible instability at epoch 8, where the training loss drops sharply after a short flat stretch.
- SGD is the slowest: at epoch 39 it has reached about 0.85 training and 0.92 validation accuracy, with both losses still falling, and training stays about 0.07 behind validation on accuracy.
- The Adam figure matches the learning-rate 0.001 figure to within a line width and cannot be distinguished from it.

**Final RMSprop Runs**

The two final RMSprop runs behave almost identically.

Both reach about 0.97 validation accuracy by about epoch 12 and stay flat to epoch 39, with validation marginally above training in both.

Seed 44 starts lower on validation accuracy, about 0.91 against 0.93, and finishes about 0.003 higher, about 0.972 against 0.969.

### 6.3 Comparison Across Hyperparameters

Learning rate is the parameter with the clearest effect in these figures: 0.001 converges within about eleven epochs, 0.0001 needs about three times as long to reach the same level, and 1e-05 has not converged within forty epochs.

Batch sizes 32 and 128 end in the same region, with 32 converging sooner and 128 showing a slightly rougher validation curve. Therefore, the figures support a statement about timing rather than about final quality. The batch-size comparison also has only two usable figures.

Among the optimizers, RMSprop reaches the highest plateau and SGD the lowest at the same epoch budget, while the Adam curve cannot be separated from the baseline curve.

### 6.4 Final Configuration and Run-to-Run Stability

The final configuration, RMSprop trained for 40 epochs, is consistent with the curves: it converges quickly, holds a flat plateau, shows no overfitting, and the two seeds reproduce each other to about 0.003 in final validation accuracy and about 0.005 in final loss.

The difference between seed 43 and seed 44 is concentrated in the first ten epochs rather than at the end. This suggests the early trajectory is the least stable part of training and the converged region is the most stable.

### 6.5 Generalisation

None of the eleven runs overfits. In every figure, the validation loss falls and then flattens, never turning upward, and validation accuracy never falls.

The two runs that fall short, learning rate 1e-05 and SGD, are undertrained rather than overfitted: both are still improving when their plots end.

One feature of these figures should be read with care. In all eleven runs, the validation curve sits above the training curve for most of training, on both panels. This means the two metrics are not measured under identical conditions; augmentation or dropout applied during training only would produce this pattern, although the figures do not show which.

For that reason, the near-zero or negative gap between training and validation should not be read as evidence of good generalisation. The evidence for good generalisation here is the shape of the validation curves themselves: they rise, flatten and stay flat, and the validation loss does not turn upward.

### 6.6 Limitations of the Figures

- The runs stop at different epochs (23, 26, 36 and 40), so comparisons are made at unequal budgets, and the figures do not show whether a stopping rule was applied.
- Two figures, batch size 64 and Adam, duplicate other runs, which reduces the number of independent comparisons available for batch size and for the optimizer.
- Where curves overlap, the plot cannot separate them and no gap should be inferred.
- Values read from the axes carry a resolution of roughly 0.005 in accuracy and 0.01 in loss.

### 6.7 Conclusion

The curves show a tuning process that converged cleanly.

The selected RMSprop configuration reaches about 0.97 validation accuracy within about twelve epochs, remains stable to the end of training, shows no sign of overfitting, and repeats across two seeds.

The main qualification is that its advantage over the baseline curve is small, at the resolution limit of these figures, and that two of the eleven figures repeat other runs rather than adding independent evidence.

---

## 7. Ablation Study

The project contains 13 ablation configurations, each evaluated using 3 seeds.

Notable observations:

- Batch Normalization improved mean Macro-F1 compared with the reference.
- A hidden layer with 1024 units achieved the highest ablation Macro-F1, with a higher parameter count.
- Removing dropout increased the train-validation gap, suggesting possible overfitting.
- Smaller and deeper alternative architectures showed lower Macro-F1 in the tested setup.

Ablation training times were not recorded in the experiment log.

---

## 8. Generated Artifacts

The experiments folder contains:

- `experiment_log.csv`
- `ablation_runs.csv`
- `ablation_summary.csv`
- Learning curve PNG files for the tuning and final runs.

---

## 9. Limitations

- All reported model-selection results are based on the validation set.
- The test set has not been evaluated.
- The tuning experiments used a frozen VGG16 feature extractor and a trainable classification head.
- Some runs reached the maximum epoch limit; this should be considered when interpreting convergence.
- The ablation experiment log does not contain training-time measurements.
- The batch-size 64 and Adam learning-curve figures duplicate other runs, limiting independent comparisons.
- The final learning-curve figures are available for seeds 43 and 44; seed 42 is included in the final statistical results but does not have a separate final curve figure.

The test set should only be evaluated once after the team approves the final model.
