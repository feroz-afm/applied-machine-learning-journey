# Supervised Learning

Learn a mapping from features X to a known label y.

| Task | Label | Algorithms here |
| --- | --- | --- |
| Regression | a number | Linear regression (gradient descent and normal equation) |
| Classification | a class | Logistic regression, k-NN, decision tree, random forest, gradient boosting |

## Bias-variance trade-off
- **High bias** (underfitting): too simple; poor on train and test.
- **High variance** (overfitting): memorises train; good on train, poor on test.
- Regularisation (L2 ridge, L1 lasso), more data, and simpler models reduce variance.

## Workflow
split -> preprocess (fit on train) -> train -> evaluate with cross-validation -> tune -> test once.
