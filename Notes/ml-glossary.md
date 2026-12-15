# ML Glossary

| Term | Meaning |
| --- | --- |
| Feature | An input column (X) |
| Label / target | What we predict (y) |
| Training set | Data the model learns from |
| Validation set | Data for choosing models and hyperparameters |
| Test set | Data touched once, for the final score |
| Overfitting | Learns noise; good on train, poor on new data |
| Underfitting | Too simple to capture the pattern |
| Regularisation | Penalty that keeps weights small (L1 lasso, L2 ridge) |
| Gradient descent | Repeatedly step weights against the gradient of the loss |
| Learning rate | Size of each gradient step |
| Epoch | One pass over the training data |
| Cross-validation | Rotate which fold is held out; average the scores |
| Data leakage | Information from the test set or the future reaching training |
| Hyperparameter | Setting chosen before training (k, depth, C) |
| Imbalanced data | One class is much rarer; use recall, F1, PR-AUC |
| Pipeline | Chain of preprocessing and model fitted as one object |
