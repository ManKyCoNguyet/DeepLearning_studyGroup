import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
DROP = ["PassengerId", "Name", "Ticket", "Cabin"]

def preprocess_titanic(df):
    data = df.copy()
    data["Age"] = data["Age"].fillna(data["Age"].mean())
    data["Fare"] = data["Fare"].fillna(data["Fare"].mean())
    if "Embarked" in data.columns:
        data["Embarked"] = data["Embarked"].fillna(data["Embarked"].mode()[0])
    data = pd.get_dummies(data, columns=["Sex", "Embarked", "Pclass"], drop_first=True, dtype=int)
    return data.drop(columns=[c for c in DROP if c in data.columns], errors="ignore")

def split_and_scale(X, y, test_size=0.30, random_state=1):
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    return X_train_s, X_val_s, y_train, y_val, scaler
