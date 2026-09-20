import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DEFAULT_NUMERIC = ["Age", "SibSp", "Parch", "Fare"]
DEFAULT_CATEGORICAL = ["Pclass", "Sex", "Embarked"]


def add_features(df):
    """Create simple Titanic feature-engineering variables."""
    data = df.copy()
    data["FamilySize"] = data["SibSp"] + data["Parch"] + 1
    data["IsAlone"] = (data["FamilySize"] == 1).astype(int)
    return data


def build_preprocessor(
    numeric_features=None,
    categorical_features=None,
):
    """Build a reusable sklearn preprocessing pipeline."""
    numeric_features = numeric_features or DEFAULT_NUMERIC + ["FamilySize", "IsAlone"]
    categorical_features = categorical_features or DEFAULT_CATEGORICAL

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer([
        ("num", numeric_pipe, numeric_features),
        ("cat", categorical_pipe, categorical_features),
    ])
