# Verification Run: Results Explained

> **Warning: these are not the experiment results.** This is a short check that the pipeline works, run on the dev laptop (CPU only). The models trained for **6 epochs** (the planned maximum is 40, with early stopping), on **2 seeds** (5 planned), and **ResNet-18 was not trained**. All numbers below describe undertrained models. They show what the pipeline measures and what to watch for in the real run, but they do not answer RQ1–RQ3 and must not appear in the proposal or the report.

Source files: `results/verification/` (tables in `tables/`, figures in `figures/`, per-run logs in `runs/`).

## 1. Setup

| | |
|---|---|
| Model | Custom CNN (782k parameters), standard vs class-weighted cross-entropy |
| Data | all 20,000 images, stratified split 14,000 / 3,000 / 3,000 |
| Training | 6 epochs, seeds 0 and 1, about 3–4 min per run on CPU |
| Test set | 1,500 No-Anomaly + 1,500 faulty modules (Diode-Multi has only 26 test images) |

Class weights used by the weighted model (`w_c = N / (K · n_c)`):

| No-Anomaly | Cell | Vegetation | Diode | Cell-Multi | Shadowing | Cracking | Offline-Module | Hot-Spot | Hot-Spot-Multi | Soiling | Diode-Multi |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.17 | 0.89 | 1.02 | 1.11 | 1.29 | 1.58 | 1.77 | 2.01 | 6.67 | 6.78 | 8.22 | 9.49 |

A Diode-Multi error costs about 57 times as much as a No-Anomaly error.

## 2. Was training long enough? No.

In all four runs, validation macro F1 was still rising at the last epoch. The best epoch was always epoch 6, the final one:

| Run | Validation macro F1, epochs 1 → 6 |
|---|---|
| standard, seed 0 | 0.15 → 0.22 → 0.26 → 0.30 → 0.30 → **0.31** |
| standard, seed 1 | 0.10 → 0.19 → 0.23 → 0.26 → 0.29 → **0.36** |
| weighted, seed 0 | 0.03 → 0.04 → 0.10 → 0.12 → 0.20 → **0.21** |
| weighted, seed 1 | 0.07 → 0.05 → 0.14 → 0.20 → 0.20 → **0.22** |

The weighted model also starts more slowly. For the first two epochs it barely improves, because the large weights push it to predict rare classes before it has learned useful features. A 6-epoch cut-off therefore puts the weighted model at a disadvantage, and the comparison below is not fair yet. With early stopping, the full run will train each model until it stops improving.

## 3. Overall metrics (RQ1)

Mean over the 2 seeds (`tables/model_comparison.csv`, figures `rq1_f1_scores.png`, `rq1_summary_metrics.png`):

| Metric | Standard | Class-weighted |
|---|---:|---:|
| Accuracy | 0.676 | 0.407 |
| Macro precision | 0.458 | 0.242 |
| Macro recall | 0.332 | 0.316 |
| **Macro F1** | **0.336** | **0.211** |
| Weighted F1 | 0.618 | 0.425 |
| Macro ROC-AUC | 0.902 | 0.816 |
| False-alarm rate | 1.7 % | 44.8 % |
| Miss rate | 32.1 % | 9.9 % |

What these numbers show:

- **Accuracy is misleading on this dataset.** Half of the test set is No-Anomaly, so always predicting No-Anomaly already scores 0.50. The standard model's 0.68 comes mostly from that class (98 % recall on it). Macro F1 is the better headline metric, because every class counts equally.
- **Standard training already shows the bias the proposal describes.** The model predicts No-Anomaly by default. False alarms are very rare (1.7 %), but almost one in three faulty modules is missed (32 %).
- **At 6 epochs, weighted training overcorrects.** It swaps misses for false alarms: the miss rate falls from 32 % to 10 %, but the false-alarm rate rises from 2 % to 45 %. Its accuracy (0.41) is even below the always-No-Anomaly baseline. Precision drops much more than recall rises, so macro F1 falls.
- **ROC-AUC stays high for both (0.90 / 0.82).** The probability rankings are reasonable, and the hard 12-way decision (argmax) is where the models go wrong. This is why the threshold figure (`rq3_far_threshold.png`) is useful: a different decision threshold can trade false alarms against misses without retraining.

## 4. Per-fault recall (RQ2)

Mean test recall over the 2 seeds (`tables/classification_report_cnn_*.csv`, figures `rq2_recall_bars.png`, `rq2_recall_gain_vs_support.png`):

| Class | Test images | Standard | Weighted | Change |
|---|---:|---:|---:|---:|
| No-Anomaly | 1500 | 0.98 | 0.55 | −0.43 |
| Cell | 282 | 0.40 | 0.06 | −0.34 |
| Vegetation | 246 | 0.33 | 0.56 | +0.23 |
| Diode | 225 | 0.81 | 0.08 | −0.73 |
| Cell-Multi | 193 | 0.11 | 0.01 | −0.10 |
| Shadowing | 158 | 0.22 | 0.12 | −0.10 |
| Cracking | 141 | 0.77 | 0.83 | +0.06 |
| Offline-Module | 124 | 0.00 | 0.34 | +0.34 |
| Hot-Spot | 37 | 0.03 | 0.18 | +0.15 |
| Hot-Spot-Multi | 37 | 0.09 | 0.30 | +0.21 |
| Soiling | 31 | 0.00 | 0.16 | +0.16 |
| Diode-Multi | 26 | 0.23 | 0.60 | +0.37 |

What these numbers show:

- **Rare faults are the main problem under standard training.** Soiling and Offline-Module are never recognized, and Hot-Spot and Hot-Spot-Multi have recall below 10 %. Most of these images are predicted as No-Anomaly. For example, 94 % of Offline-Module test images were labelled No-Anomaly (`top_confusions_cnn_standard.csv`).
- **Weighting raises recall on all four rarest classes** (Hot-Spot, Hot-Spot-Multi, Soiling, Diode-Multi) and on Offline-Module. This is the effect the proposal expects.
- **It also takes recall away from mid-sized classes that look similar to a rare one.** The clearest case is Diode: 66 % of Diode images are now predicted as **Diode-Multi**, the rarest and most heavily weighted class, and Diode recall drops from 0.81 to 0.08. Cell is pushed into Vegetation in the same way (55 %). The weighted model leans towards whichever similar-looking class carries the larger weight.
- **The rare-class gains come with very low precision.** Diode-Multi recall is 0.60 but its precision is only 0.07, so most Diode-Multi predictions are wrong (`rq2_precision_f1.png`).

So, at this training length, weighting moves errors from rare classes to similar-looking common ones, which is the kind of trade-off RQ2 is meant to measure.

## 5. False alarms on normal modules (RQ3)

Figures `rq3_confusion_matrices.png`, `rq3_far_miss.png`, `rq3_far_threshold.png`, `rq3_far_per_seed.png`:

- Standard: 1.5 % and 1.8 % false alarms (seeds 0 and 1).
- Weighted: 51.1 % and 38.4 % false alarms.
- No-Anomaly carries the lowest weight (0.17), so the weighted model is pushed hard away from it. Its most common error is calling a normal module **Offline-Module** (21 % of normal modules), then Vegetation (7 %) and Hot-Spot (5 %).

The paired t-test on the false-alarm rate gives t(1) = 6.63, p = 0.095. **With 2 seeds (1 degree of freedom) this test means nothing.** It only shows that the computation works. The real run uses 5 seeds (4 degrees of freedom). The same applies to `tables/ttests.csv`.

## 6. Other figures

- **Full confusion matrices** (`confusion_matrix_cnn_*.png`): Cell, Cell-Multi, Vegetation and Cracking are often confused with each other. All four are patterns of warm cells, so this is expected for 24×40 px images.
- **ROC curves** (`roc_curves_cnn.png`): one curve per class, one seed.
- **Grad-CAM** (`gradcam.png`): heat maps generate correctly for both models. Interpret them only after full training.
- **Misclassified examples** (`misclassified_cnn_*.png`): a random sample of test errors, labelled with the true and predicted class.

## 7. What this run does and does not show

It shows:

- The full pipeline works end to end: loading, split, preprocessing, augmentation, both losses, early-stopping bookkeeping, test evaluation, all 24 figures and 9 tables, Grad-CAM, and the notebook.
- Standard training is biased towards No-Anomaly, so the problem the proposal describes is present in this data.
- Class weighting clearly shifts the balance between false alarms and misses, and between rare classes and similar-looking common ones. RQ2 and RQ3 measure exactly this, so these research questions are a good fit for the data.

It does not show:

- Whether class weighting is better or worse after full training (RQ1). The weighted model was still improving and started more slowly, so 6 epochs favour the standard model.
- Any statistically meaningful difference (only 2 seeds).
- Anything about ResNet-18 (not trained).

## 8. Next steps

1. Run the full grid on a GPU: `scripts/train.py` (2 models × 2 losses × 5 seeds, early stopping), then `scripts/make_figures.py`.
2. Check that the best epoch is now *before* the last epoch. If a run stops only because it hit the epoch limit, raise `--epochs`.
3. If the weighted model still has a very high false-alarm rate after full training, that is a valid RQ3 finding. Two further experiments could be mentioned or tested:
   - **Softer weights,** e.g. `w_c = (N / (K · n_c))^0.5`.
   - **A decision threshold on P(No-Anomaly).** `rq3_far_threshold.png` already shows the effect of the threshold.

   Both are outside the current proposal's scope.
