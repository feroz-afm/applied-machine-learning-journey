# 09 · Hyperparameter Tuning

Parameters are learned (weights); **hyperparameters** are chosen before training
(tree depth, `C`, `k`).

| Method | Idea | Cost |
| --- | --- | --- |
| Grid search | try every combination | grows fast with each new hyperparameter |
| Random search | sample combinations | often as good with far fewer fits |
| Bayesian (Optuna) | use past results to pick the next try | best for expensive models |

Tune with cross-validation on the training data, then report the score on the untouched test set.
Reporting the best CV score as the final result is optimistic.

| File | Topic |
| --- | --- |
| `grid_vs_random.py` | Grid and random search on an SVM with the same budget logic |
