from pathlib import Path
import pandas as pd

def create_submission(passenger_ids, predictions, output_path):
    submission = pd.DataFrame({"PassengerId": passenger_ids, "Survived": predictions})
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_path, index=False)
    return submission
