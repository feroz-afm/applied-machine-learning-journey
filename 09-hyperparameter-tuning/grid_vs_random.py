"""Grid search vs random search for an RBF SVM, scored on a held-out test set."""
from scipy.stats import loguniform
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def pipeline():
    return Pipeline([("scale", StandardScaler()), ("svm", SVC())])


def run(seed=0):
    X, y = load_breast_cancer(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=y)
    grid_space = {"svm__C": [0.1, 1, 10, 100], "svm__gamma": [0.001, 0.01, 0.1, 1]}
    grid = GridSearchCV(pipeline(), grid_space, cv=5).fit(Xtr, ytr)
    rand = RandomizedSearchCV(pipeline(), {"svm__C": loguniform(1e-2, 1e3),
                                           "svm__gamma": loguniform(1e-4, 1e0)},
                              n_iter=16, cv=5, random_state=seed).fit(Xtr, ytr)
    return {
        "grid": {"best": grid.best_params_, "cv": grid.best_score_, "test": grid.score(Xte, yte),
                 "fits": len(grid.cv_results_["params"]) * 5},
        "random": {"best": rand.best_params_, "cv": rand.best_score_, "test": rand.score(Xte, yte),
                   "fits": len(rand.cv_results_["params"]) * 5},
    }


if __name__ == "__main__":
    for name, r in run().items():
        print(f"{name:6} cv={r['cv']:.4f} test={r['test']:.4f} fits={r['fits']} best={r['best']}")
