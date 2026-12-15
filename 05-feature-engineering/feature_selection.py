"""Three feature selection methods compared on the breast cancer data."""
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def data():
    d = load_breast_cancer()
    return d.data, d.target, d.feature_names


def drop_constant(X, threshold=0.0):
    return VarianceThreshold(threshold).fit_transform(X)


def top_k_mutual_info(X, y, names, k=5):
    sel = SelectKBest(lambda X, y: mutual_info_classif(X, y, random_state=0), k=k).fit(X, y)
    return [names[i] for i in sel.get_support(indices=True)]


def forest_importance(X, y, names, k=5):
    rf = RandomForestClassifier(n_estimators=200, random_state=0).fit(X, y)
    order = rf.feature_importances_.argsort()[::-1][:k]
    return [names[i] for i in order]


def cv_accuracy(X, y, k=None):
    """Selection sits inside the pipeline, so each CV fold selects on its own training part."""
    steps = [StandardScaler()]
    if k:
        steps.append(SelectKBest(k=k))
    steps.append(LogisticRegression(max_iter=2000))
    return cross_val_score(make_pipeline(*steps), X, y, cv=5).mean()


if __name__ == "__main__":
    X, y, names = data()
    print(top_k_mutual_info(X, y, names))
    print(forest_importance(X, y, names))
    print(round(cv_accuracy(X, y), 3), round(cv_accuracy(X, y, k=10), 3))
