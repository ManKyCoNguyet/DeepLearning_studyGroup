# Data contract (cả nhóm thống nhất)

- CSV columns: `x1,x2,y`; không có index thừa.
- X: float32, shape `(N,2)`.
- y: float32, shape `(N,1)`.
- MLP: `MLP(input_dim=2, hidden_dims=(...), output_dim=1, activation='tanh')`.
- `model(X)` trả tensor `(N,1)`.
- Metrics: dict `{'mse': float, 'mae': float, 'rmse': float}`.
- Train interface dự kiến: `train_one_run(model, train_loader, val_loader, config, checkpoint_path) -> (best_model, history_df)`.
- Test split cố định 100 mẫu; chỉ đánh giá cuối.
