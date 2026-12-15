import numpy as np
from sklearn.datasets import load_iris, make_blobs
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler


def test_kmeans_finds_blobs(load):
    m = load("07-unsupervised-learning/kmeans_scratch.py")
    X, y = make_blobs(n_samples=300, centers=3, cluster_std=0.8, random_state=4)
    labels, centers, _ = m.kmeans(X, 3)
    assert adjusted_rand_score(y, labels) > 0.95 and centers.shape == (3, 2)
    curve = m.elbow(X, range(1, 5))
    assert curve[1] > curve[2] > curve[3]


def test_pca_matches_sklearn(load):
    m = load("07-unsupervised-learning/pca_scratch.py")
    X = StandardScaler().fit_transform(load_iris().data)
    projected, _, ratio = m.pca(X, 2)
    sk = PCA(2).fit(X)
    assert np.allclose(ratio[:2], sk.explained_variance_ratio_)
    assert np.allclose(np.abs(projected), np.abs(sk.transform(X)))


def test_dbscan_beats_kmeans_on_moons(load):
    m = load("07-unsupervised-learning/clustering_comparison.py")
    scores = m.compare()
    assert scores["DBSCAN"] > 0.9 > scores["k-means"]
