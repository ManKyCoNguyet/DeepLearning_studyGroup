from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

def build_models(seed=42):
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=seed),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=seed),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=seed),
        "SVM": SVC(probability=True, random_state=seed),
    }
