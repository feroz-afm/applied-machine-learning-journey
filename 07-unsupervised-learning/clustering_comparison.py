"""k-means vs DBSCAN vs agglomerative clustering on moon-shaped data."""
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.datasets import make_moons
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler


def compare(seed=0):
    X, y = make_moons(n_samples=400, noise=0.06, random_state=seed)
    X = StandardScaler().fit_transform(X)
    models = {
        "k-means": KMeans(n_clusters=2, n_init=10, random_state=seed),
        "DBSCAN": DBSCAN(eps=0.3, min_samples=5),
        "single-link agglomerative": AgglomerativeClustering(n_clusters=2, linkage="single"),
    }
    return {name: round(adjusted_rand_score(y, m.fit_predict(X)), 3) for name, m in models.items()}


if __name__ == "__main__":
    for name, score in compare().items():
        print(f"{name:28} ARI = {score}")
