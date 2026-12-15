"""Classification and regression metrics from scratch."""
import numpy as np


def confusion(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    return tp, tn, fp, fn


def precision_recall_f1(y_true, y_pred):
    tp, _, fp, fn = confusion(y_true, y_pred)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f1


def roc_auc(y_true, scores):
    """Probability that a random positive gets a higher score than a random negative."""
    y_true, scores = np.asarray(y_true), np.asarray(scores, float)
    pos, neg = scores[y_true == 1], scores[y_true == 0]
    greater = (pos[:, None] > neg[None, :]).sum()
    ties = (pos[:, None] == neg[None, :]).sum()
    return (greater + 0.5 * ties) / (len(pos) * len(neg))


def regression_metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = y_true - y_pred
    r2 = 1 - np.sum(err**2) / np.sum((y_true - y_true.mean()) ** 2)
    mae, rmse = float(np.mean(np.abs(err))), float(np.sqrt(np.mean(err**2)))
    return {"MAE": mae, "RMSE": rmse, "R2": float(r2)}


if __name__ == "__main__":
    y = [1, 0, 1, 1, 0, 0, 1, 0]
    pred = [1, 0, 0, 1, 0, 1, 1, 0]
    print(confusion(y, pred), precision_recall_f1(y, pred))
    print(roc_auc(y, [0.9, 0.2, 0.4, 0.8, 0.1, 0.6, 0.7, 0.3]))
