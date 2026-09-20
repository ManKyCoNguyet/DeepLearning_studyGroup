from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC


def build_models(seed=42):
    """Return the project's representative ML models."""
    return {
        "logistic_regression": LogisticRegression(max_iter=1000, random_state=seed),
        "knn": KNeighborsClassifier(n_neighbors=5),
        "decision_tree": DecisionTreeClassifier(
            max_depth=5, random_state=seed
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200, random_state=seed
        ),
        "svm": SVC(probability=True, random_state=seed),
    }
