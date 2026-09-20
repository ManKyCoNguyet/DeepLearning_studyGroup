# Interface Contract

## TV1 → TV2/TV3
Input: `data/raw/train.csv`, `data/raw/test.csv`

Output cố định:
- `X_train`, `X_val`, `y_train`, `y_val`, `X_test`
- `data/processed/preprocessor.joblib`
- `data/processed/feature_names.json`

## TV2
- `build_model(model_id)`
- `train_one_model(model_id, X_train, y_train)`
- `predict_price(model, X)`

Valid IDs: MODEL_01..MODEL_05.

## TV3
- `HousePriceMLP(input_dim, hidden_dims=(256,128,64), dropout=0.20)`
- `train_mlp(...)`
- `predict_mlp(model, X, device=None)`

## TV4
- `rmsle(y_true, y_pred)`
- `regression_metrics(y_true, y_pred)`
- `save_model_results(rows, path="results/model_results.csv")`

Không tự ý đổi tên hàm, tham số, thứ tự output hoặc format CSV.
