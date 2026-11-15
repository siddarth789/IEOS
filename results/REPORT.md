# Evaluation report (auto-generated)

Evaluation images: **1175** from the manifest test split.

## 1. Model comparison

| Model | Accuracy | Macro-precision | Macro-recall | Macro-F1 | Flood recall | Disaster recall |
|---|---:|---:|---:|---:|---:|---:|
| MobileNetV2 + calibration (proposed) | 0.920 | 0.896 | 0.940 | 0.913 | 0.853 | 0.893 |
| Colour-histogram + RandomForest | 0.912 | 0.916 | 0.870 | 0.883 | 0.922 | 0.943 |

## 1A. Proposed model: per-class metrics

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| fire | 1.000 | 0.985 | 0.992 |
| flood | 0.983 | 0.853 | 0.914 |
| water | 0.931 | 0.947 | 0.939 |
| cloud | 0.809 | 1.000 | 0.895 |
| land | 0.758 | 0.913 | 0.828 |

## 1B. Proposed model: confusion matrix

Rows are actual classes; columns are predicted classes.

![confusion matrix](confusion_matrix.png)


## 2. Robustness (proposed model)

| Degradation | Accuracy | Flood recall |
|---|---:|---:|
| clean | 0.920 | 0.855 |
| gaussian noise s=10 | 0.855 | 0.763 |
| gaussian noise s=25 | 0.635 | 0.329 |
| blur 7x7 | 0.895 | 0.974 |
| brightness -30% | 0.925 | 0.855 |
| brightness +30% | 0.920 | 0.868 |
| haze 30% | 0.890 | 0.829 |
| JPEG q=15 | 0.720 | 0.908 |

![robustness](robustness.png)

## 3. Calibration

Temperature 0.55; expected calibration error 0.0497 -> 0.0245.

![selective](selective_prediction.png)

## 4. Decision-policy sweep

| Threshold | Bandwidth used | Disasters dropped | Disasters sent as priority | False priority alarms |
|---:|---:|---:|---:|---:|
| 0.05 | 77.0% | 0.60% | 97.8% | 6.3% |
| 0.10 | 76.1% | 0.75% | 96.6% | 4.6% |
| 0.20 | 74.7% | 0.89% | 93.9% | 2.8% |
| 0.30 | 73.7% | 0.89% | 92.0% | 2.0% |
| 0.40 | 73.0% | 0.89% | 90.3% | 1.6% |
| 0.50 | 72.0% | 0.89% | 88.5% | 1.0% |
| 0.60 | 71.5% | 0.89% | 87.5% | 0.8% |
| 0.70 | 70.5% | 0.89% | 85.5% | 0.4% |

![sweep](policy_sweep.png)

## 5. Scene-level simulation (full pipeline, measured bytes)

| Downlink budget | Bandwidth used | Disaster tiles delivered full-quality | Delivered in any form | Lost | False priority alarms |
|---|---:|---:|---:|---:|---:|
| 100% budget | 74.2% | 97.7% | 97.7% | 2.3% | 0.0% |
| 40% budget | 39.4% | 68.2% | 97.7% | 2.3% | 0.0% |
| 20% budget | 19.8% | 20.5% | 95.5% | 4.5% | 0.0% |

![scene](example_scene.png)
