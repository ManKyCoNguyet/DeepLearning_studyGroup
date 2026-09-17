"""
Preprocessing interface.
Input: data/raw/train.csv, data/raw/test.csv
Public functions:
- load_raw_data(data_dir="data/raw") -> (train_df, test_df)
- preprocess_and_split(...) -> X_train, X_val, y_train, y_val, X_test, preprocessor

TODO TV1: hoàn thiện missing-value handling, encoding, numerical processing,
fit trên train và lưu artifacts. Code mẫu dưới đây minh họa interface.
"""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def load_raw_data(data_dir="data/raw"):
    train_df = pd.read_csv(f"{data_dir}/train.csv")
    test_df = pd.read_csv(f"{data_dir}/test.csv")
    return train_df, test_df

def preprocess_and_split(
    train_df,
    test_df,
    processed_dir="data/processed",
    validation_size=0.2,
    random_state=42,
):
    # TODO TV1: review target transformation and domain-specific missing rules.
    target = "SalePrice"
    X = train_df.drop(columns=[target])
    y = train_df[target].to_numpy()
    X_test = test_df.copy()

    X_train_df, X_val_df, y_train, y_val = train_test_split(
        X, y, test_size=validation_size, random_state=random_state
    )

    numeric_cols = X_train_df.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = X_train_df.select_dtypes(exclude=np.number).columns.tolist()

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocessor = ColumnTransformer([
        ("num", numeric_pipe, numeric_cols),
        ("cat", categorical_pipe, categorical_cols),
    ])

    # Leakage prevention: fit only on training split.
    X_train = preprocessor.fit_transform(X_train_df)
    X_val = preprocessor.transform(X_val_df)
    X_test_out = preprocessor.transform(X_test)

    out = Path(processed_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "X_train.npy", X_train)
    np.save(out / "X_val.npy", X_val)
    np.save(out / "y_train.npy", y_train)
    np.save(out / "y_val.npy", y_val)
    np.save(out / "X_test.npy", X_test_out)
    joblib.dump(preprocessor, out / "preprocessor.joblib")
    feature_names = [str(x) for x in preprocessor.get_feature_names_out()]
    (out / "feature_names.json").write_text(json.dumps(feature_names, ensure_ascii=False, indent=2))

    return X_train, X_val, y_train, y_val, X_test_out, preprocessor

def load_processed_data(processed_dir="data/processed"):
    d = Path(processed_dir)
    return (
        np.load(d/"X_train.npy"), np.load(d/"X_val.npy"),
        np.load(d/"y_train.npy"), np.load(d/"y_val.npy"),
        np.load(d/"X_test.npy"),
    )
