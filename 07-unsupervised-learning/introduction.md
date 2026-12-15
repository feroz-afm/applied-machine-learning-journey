# Unsupervised Learning

No labels: find structure in X itself.

| Goal | Method | Notes |
| --- | --- | --- |
| Clustering | k-means | needs k; spherical clusters; scale features first |
| | DBSCAN | finds any shape and marks noise; needs `eps` and `min_samples` |
| | Hierarchical | dendrogram shows merges at every level |
| Dimensionality reduction | PCA | linear; keeps directions of most variance |

Choosing k: elbow plot of inertia, or the **silhouette score** (closer to 1 is better).
