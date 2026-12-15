"""Compare classic classifiers with the same pipeline and 5-fold cross-validation."""
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

MODELS = {
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "k-NN": KNeighborsClassifier(),
    "SVM (RBF)": SVC(),
    "Decision Tree": DecisionTreeClassifier(random_state=0),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=0),
    "Gradient Boosting": GradientBoostingClassifier(random_state=0),
}


def compare(X, y, models=MODELS):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    rows = []
    for name, model in models.items():
        scores = cross_val_score(make_pipeline(StandardScaler(), model), X, y, cv=cv)
        rows.append((name, round(scores.mean(), 4), round(scores.std(), 4)))
    return sorted(rows, key=lambda r: r[1], reverse=True)


if __name__ == "__main__":
    X, y = load_breast_cancer(return_X_y=True)
    for name, mean, std in compare(X, y):
        print(f"{name:20} {mean:.4f} +/- {std:.4f}")
