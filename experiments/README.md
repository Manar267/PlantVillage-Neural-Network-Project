# Experimentation Results

This folder contains the experiment log, ablation summaries, learning-curve figures, and the Experimentation Engineer report for the AIE231 PlantVillage Neural Networks project.

## Files

| File | Description |
|---|---|
| `experiment_log.csv` | Recorded tuning and final-run results, including run ID, author, model, seed, hyperparameters, training time, parameter counts, and train/validation metrics. |
| `ablation_runs.csv` | Individual ablation experiment records. |
| `ablation_summary.csv` | Aggregated ablation results. |
| `manar_experiment_report.md` | Report covering learning-rate, batch-size, and optimizer tuning; final multi-seed results; learning-curve interpretation; ablation observations; and limitations. |
| `TUNE_LR_*_curves.png` | Learning curves for the learning-rate experiments. |
| `TUNE_BS_*_curves.png` | Learning curves for the batch-size experiments. |
| `TUNE_OPT_*_curves.png` | Learning curves for the optimizer experiments. |
| `FINAL_RMSprop_seed43_curves.png` | Learning curves for the final RMSprop run with seed 43. |
| `FINAL_RMSprop_seed44_curves.png` | Learning curves for the final RMSprop run with seed 44. |

## Selected Configuration

- Learning rate: `0.001`
- Batch size: `64`
- Optimizer: `RMSprop`
- Seeds used for final reported statistics: `42`, `43`, and `44`

Seed 42 reuses the RMSprop optimizer-tuning run; seeds 43 and 44 are separate final runs.

## Final Validation Results

Mean ± sample standard deviation across the three reported seeds:

| Metric | Result |
|---|---:|
| Validation accuracy | 97.06% ± 0.13% |
| Validation Macro-F1 | 96.49% ± 0.13% |
| Validation loss | 0.1007 ± 0.0037 |

## Interpretation Notes

- The learning-curve analysis identifies duplicated plots for batch size 64 and Adam; they are not treated as independent comparisons.
- Final learning-curve images are available for seeds 43 and 44. Seed 42 contributes to the final statistics but has no separate final curve image.
- Model selection in this report uses validation metrics only. The test set has not been used.
- The ablation CSV files contain shared project results; consult the report for the observations and limitations.

See `manar_experiment_report.md` for the full discussion.
