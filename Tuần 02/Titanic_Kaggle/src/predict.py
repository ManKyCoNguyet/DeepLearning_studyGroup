import pandas as pd


def create_submission(passenger_ids, predictions, output_path):
    """Tạo file submission đúng format Kaggle Titanic."""
    submission = pd.DataFrame({
        "PassengerId": passenger_ids,
        "Survived": predictions.astype(int),
    })
    submission.to_csv(output_path, index=False)
    return submission


if __name__ == "__main__":
    print("Ví dụ interface: create_submission(passenger_ids, predictions, path)")
