# ĐẶC TẢ DỰ ÁN TITANIC

## 1. Bài toán
Dự đoán `Survived` của hành khách Titanic bằng các mô hình Machine Learning và MLP PyTorch.

## 2. Input
- `data/raw/train.csv`
- `data/raw/test.csv`

## 3. Feature cơ bản
- PassengerId
- Pclass
- Sex
- Age
- SibSp
- Parch
- Fare
- Embarked

Có thể tạo:
- FamilySize
- IsAlone

## 4. Target
`Survived`

## 5. Validation
Sử dụng train/validation split có `stratify=y`, random seed cố định.

## 6. Interface
### data_loader.py
`load_train_data(path) -> pd.DataFrame`
`load_test_data(path) -> pd.DataFrame`

### preprocessing.py
`add_features(df) -> pd.DataFrame`
`build_preprocessor(...) -> ColumnTransformer`

### evaluation.py
`evaluate_model(y_true, y_pred, y_prob=None, training_time=None) -> dict`

### ml_models.py
`build_models(seed=42) -> dict[str, estimator]`

### mlp.py
`TitanicMLP(input_dim, hidden_dims=(64, 32), dropout=0.2)`
`train_mlp(...) -> (model, history)`

## 7. Kết quả
`results/model_results.csv`

Các checkpoint/history/config:
`experiments/`

Prediction:
`results/predictions/submission.csv`
