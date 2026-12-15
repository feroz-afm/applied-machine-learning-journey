# Common ML Interview Questions (short answers)

1. **Bias vs variance?** Bias: error from wrong assumptions (underfit). Variance: error from
   sensitivity to the training sample (overfit).
2. **Why scale features?** Distance- and gradient-based models (k-NN, SVM, logistic regression,
   neural nets) treat large-range features as more important and converge slower without it.
3. **L1 vs L2?** L1 pushes some weights to exactly zero (feature selection); L2 shrinks all.
4. **Precision vs recall?** Precision: how many alarms were right. Recall: how many real cases
   were caught.
5. **What is data leakage?** Using information at training time that will not exist at
   prediction time, e.g. fitting a scaler on the full data before the split.
6. **Bagging vs boosting?** Bagging trains models in parallel on bootstrap samples and averages
   (random forest). Boosting trains them in sequence, each fixing the last one's errors.
7. **Why k-fold CV?** One split is noisy; k folds give a mean and a spread.
8. **How does k-means pick clusters?** Assign each point to the nearest centre, move centres to
   the mean, repeat; run from several starts because it can stop in a local minimum.
9. **What does PCA keep?** Orthogonal directions of maximum variance, ordered by eigenvalue.
10. **Why ReLU?** Cheap and does not saturate for positive inputs, so gradients flow in deep nets.
