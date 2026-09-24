import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split


DROP = ["PassengerId", "Name", "Ticket", "Cabin"]


def add_features(df):
    """
    Feature engineering cơ bản cho Titanic.

    Parameters
    ----------
    df : pd.DataFrame
        Dữ liệu Titanic gốc.

    Returns
    -------
    pd.DataFrame
        DataFrame sau khi loại bỏ các cột không sử dụng.
    """
    data = df.copy()

    data = data.drop(
        columns=[col for col in DROP if col in data.columns],
        errors="ignore"
    )

    return data


def build_preprocessor():
    """
    Xây dựng preprocessing pipeline.

    Returns
    -------
    ColumnTransformer
        Pipeline xử lý numerical và categorical features.
    """

    numerical_features = [
        "Pclass",
        "Age",
        "SibSp",
        "Parch",
        "Fare"
    ]

    categorical_features = [
        "Sex",
        "Embarked"
    ]

    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="mean")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    drop="first",
                    handle_unknown="ignore",
                    sparse_output=False
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, numerical_features),
            ("cat", categorical_pipeline, categorical_features),
        ]
    )

    return preprocessor