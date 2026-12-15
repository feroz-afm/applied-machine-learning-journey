# Model Evaluation

## Classification
| Metric | Formula | Use when |
| --- | --- | --- |
| Accuracy | (TP + TN) / all | classes are balanced |
| Precision | TP / (TP + FP) | false alarms are costly (spam filter) |
| Recall | TP / (TP + FN) | misses are costly (cancer, fraud) |
| F1 | 2PR / (P + R) | one number for imbalanced classes |
| ROC-AUC | area under TPR vs FPR | ranking quality over all thresholds |

On a dataset with 1 % fraud, predicting "not fraud" always gives 99 % accuracy and 0 recall.

## Regression
MAE (average absolute error), RMSE (punishes big errors), R² (share of variance explained).

## Validation
Hold-out split, k-fold cross-validation, **stratified** k-fold for classes, time-series split for
data in time order. The test set is used once, at the very end.
