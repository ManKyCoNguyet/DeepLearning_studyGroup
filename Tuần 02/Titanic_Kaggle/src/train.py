import time
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from data_loader import load_train_data
from preprocessing import add_features, build_preprocessor
from models.ml_models import build_models


def main():
    """Khung training ML; hoàn thiện sau khi dữ liệu được đặt vào data/raw."""
    train_df = load_train_data("data/raw/train.csv")
    train_df = add_features(train_df)

    X = train_df.drop(columns=["Survived"])
    y = train_df["Survived"]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    preprocessor = build_preprocessor()

    for name, model in build_models().items():
        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", model),
        ])
        start = time.perf_counter()
        pipeline.fit(X_train, y_train)
        elapsed = time.perf_counter() - start
        score = pipeline.score(X_val, y_val)
        print(f"{name}: accuracy={score:.4f}, time={elapsed:.3f}s")


if __name__ == "__main__":
    main()
