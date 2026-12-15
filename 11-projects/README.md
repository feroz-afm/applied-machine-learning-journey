# 11 · Projects

## Breast cancer diagnosis (end to end)

[`breast-cancer-diagnosis/`](breast-cancer-diagnosis) predicts whether a tumour is malignant
from 30 cell-nucleus measurements (Wisconsin Diagnostic Breast Cancer, 569 samples, bundled with
scikit-learn).

| Step | What happens |
| --- | --- |
| Split | 80 / 20 stratified; the test set is used once at the end |
| Model choice | Logistic regression vs random forest by 5-fold CV ROC-AUC |
| Tuning | Grid search on the winner |
| Threshold | Lowered until out-of-fold recall for *malignant* is at least 97 % |
| Save | `outputs/model.joblib` and `outputs/report.json` |

Result of one run (`python train.py`, seed 42):

| Metric | Value |
| --- | --- |
| CV ROC-AUC, logistic / forest | 0.995 / 0.990 |
| Chosen | logistic regression, C = 10, threshold 0.34 |
| Test ROC-AUC | 0.986 |
| Test recall for malignant | 0.952 |

Recall matters most here: a missed malignant tumour costs far more than a false alarm.
The data is a small public benchmark, so these numbers do not transfer to real clinics.

```bash
cd 11-projects/breast-cancer-diagnosis
python train.py && python predict.py
```
