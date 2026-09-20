# PHÂN CÔNG 4 THÀNH VIÊN – LAB 02 HOUSE PRICES

## 1. Luồng tổng quát

```text
DỮ LIỆU GỐC (train.csv/test.csv)
              |
              v
      TV1 – DATA / PREPROCESSING
              |
       +------+------+
       |             |
       v             v
 TV2 – 5 ML     TV3 – MLP PyTorch
       |             |
       +------+------+
              |
              v
       TV4 – EVALUATION /
          KAGGLE / INTEGRATION
              |
              v
 model_results.csv + submission.csv
```

TV2 và TV3 làm song song với TV1, có thể dùng mock array/input dimension tạm. Khi TV1 xong, chỉ thay bằng output thật theo interface.

---

## 2. TV1 – DATA

### Làm gì
- Business Understanding, Data Understanding, EDA.
- Data Preparation và preprocessing.
- Missing values, categorical encoding, numerical processing.
- Fit preprocessor chỉ trên train để tránh leakage.
- Tạo dữ liệu chuẩn cho các thành viên khác.

### Được sửa
```text
src/preprocessing.py
notebooks/01_data_understanding.ipynb
notebooks/02_preprocessing.ipynb
```

### Nhận
```text
data/raw/train.csv
data/raw/test.csv
```

### Bàn giao cho TV2, TV3, TV4
```text
data/processed/X_train.npy
data/processed/X_val.npy
data/processed/y_train.npy
data/processed/y_val.npy
data/processed/X_test.npy
data/processed/preprocessor.joblib
data/processed/feature_names.json
```

### Interface bắt buộc
```python
load_raw_data(data_dir="data/raw")
preprocess_and_split(train_df, test_df, processed_dir="data/processed",
                     validation_size=0.2, random_state=42)
```

Output đúng thứ tự: `X_train, X_val, y_train, y_val, X_test, preprocessor`.

---

## 3. TV2 – MACHINE LEARNING

### Làm gì
Đúng 5 model:
```text
MODEL_01 Linear Regression
MODEL_02 Decision Tree Regressor
MODEL_03 Random Forest Regressor
MODEL_04 Gradient Boosting Regressor
MODEL_05 XGBoost Regressor
```
Không tự thêm model.

### Được sửa
```text
src/ml_models.py
notebooks/03_ml_models.ipynb
```

### Nhận từ TV1
```text
X_train, X_val, y_train, y_val, X_test
```

### Nhận từ TV4
Interface metrics `regression_metrics()` để dùng chung cách đánh giá.

### Làm
- Train 5 model.
- Predict validation.
- Tính RMSLE, RMSE, MAE, R2.
- Đo training time.
- Thử một vài hyperparameter hợp lý nếu cần.
- Ghi experiment.

### Bàn giao TV4
Kết quả 5 model gồm:
```text
model
RMSLE
RMSE
MAE
R2
training_time_seconds
kaggle_score (nếu có)
notes
```
Kèm hyperparameters và thông tin experiment.

### Interface
```python
build_model(model_id)
train_one_model(model_id, X_train, y_train)
predict_price(model, X)
```

---

## 4. TV3 – DEEP LEARNING

### Làm gì
- MLP PyTorch MODEL_06.
- Training, validation, loss, optimizer, DataLoader.
- Hyperparameters, early stopping, checkpoint.
- W&B tracking.
- Loss curve.

### Được sửa
```text
src/mlp.py
notebooks/04_mlp_pytorch.ipynb
```

### Nhận từ TV1
```text
X_train, X_val, y_train, y_val, X_test
```

### Nhận từ TV4
Interface `regression_metrics()` để đánh giá thống nhất.

### Bàn giao TV4
```text
experiments/best_mlp.pt
experiments/mlp_history.csv
```
Và kết quả MODEL_06:
```text
RMSLE, RMSE, MAE, R2, training_time_seconds
```

W&B theo dõi: learning_rate, batch_size, epochs, hidden_dims, dropout, train_loss, val_loss, metrics, training_time.

Không commit `WANDB_API_KEY`; đặt trong `.env`/biến môi trường.

### Interface
```python
HousePriceMLP(input_dim, hidden_dims=(256,128,64), dropout=0.20)
train_mlp(X_train, y_train, X_val, y_val, epochs=100,
          batch_size=64, lr=1e-3, patience=15, seed=42)
predict_mlp(model, X, device=None)
```

---

## 5. TV4 – EVALUATION / KAGGLE / INTEGRATION

### Làm gì
- Evaluation metrics.
- Nhận và tổng hợp kết quả 6 model.
- Experiment log.
- Integration cuối.
- Chọn final model theo validation (không thay đổi interface của người khác).
- Train final model, predict test.
- Tạo submission và ghi Kaggle score.

### Được sửa
```text
src/evaluation.py
notebooks/05_kaggle_submission.ipynb
results/
```

### Nhận từ TV1
Processed data + preprocessor.

### Nhận từ TV2
Kết quả 5 ML + hyperparameters/experiment information.

### Nhận từ TV3
MLP checkpoint + history + metrics.

### Bàn giao cuối cho cả nhóm
```text
results/model_results.csv
results/predictions/submission.csv
```
`model_results.csv` có đúng 6 model và các cột:
```text
model,RMSLE,RMSE,MAE,R2,training_time_seconds,kaggle_score,notes
```

Submission bắt buộc:
```text
Id,SalePrice
```
Không có pandas index; số dòng bằng số dòng test.

---

## 6. BẢNG NHẬN – BÀN GIAO

| Thành viên | Nhận | Bàn giao |
|---|---|---|
| TV1 | `train.csv`, `test.csv` | processed data + preprocessor → TV2/3/4 |
| TV2 | processed data từ TV1; metrics interface từ TV4 | kết quả 5 ML → TV4 |
| TV3 | processed data từ TV1; metrics interface từ TV4 | checkpoint/history + kết quả MLP → TV4 |
| TV4 | data từ TV1; 5 ML từ TV2; MLP từ TV3 | model_results + submission → cả nhóm |

---

## 7. QUY ƯỚC LÀM SONG SONG

### Không làm tuần tự
```text
TV1 xong -> TV2 -> TV3 -> TV4
```

### Phải làm song song
```text
TV1 -> Data / preprocessing
TV2 -> 5 ML
TV3 -> MLP
TV4 -> evaluation framework
```

### Mock data
TV2/TV3 dùng mock array để dựng và test code trước khi có data thật. TV4 dùng mock `y_true/y_pred` để test metrics và CSV.

### Khi TV1 hoàn thành
TV1 thông báo trạng thái PASS và kích thước các output. TV2/TV3 chuyển từ mock sang `data/processed/` thật, không đổi tên output.

---

## 8. FILE OWNERSHIP

```text
TV1: src/preprocessing.py + notebooks/01,02
TV2: src/ml_models.py + notebooks/03
TV3: src/mlp.py + notebooks/04
TV4: src/evaluation.py + notebooks/05 + results/
Cả nhóm: README.md, PROJECT_SPEC.md, docs/, experiment_log.xlsx
```

Không tự ý sửa module của owner khác.

Nếu cần đổi interface: báo cả nhóm -> thống nhất -> cập nhật contract -> sửa code liên quan. Không sửa âm thầm.

---

## 9. MẪU BÀN GIAO

```text
[TVx -> TEAM] DONE

Task:
- ...

Files changed:
- ...

Files generated:
- ...

Input received:
- ...

Output ready:
- ...

Test:
- PASS / FAIL

TODO còn lại:
- ...

Có thay đổi interface không:
- NO / YES
```

---

## 10. CHECKPOINT CẢ NHÓM

### Checkpoint 1
```text
[ ] TV1 có preprocessing skeleton
[ ] TV2 chạy được 5 model với mock data
[ ] TV3 tạo/chạy được MLP với mock data
[ ] TV4 tính được metrics với mock data
```

### Checkpoint 2
```text
[ ] TV1 preprocessing PASS
[ ] processed data tồn tại
[ ] TV2 chạy 5 ML với data thật
[ ] TV3 chạy MLP với data thật
[ ] TV4 nhận metrics của TV2 + TV3
```

### Checkpoint 3
```text
[ ] model_results.csv đủ đúng 6 model
[ ] experiment_log.xlsx cập nhật
[ ] best_mlp.pt tồn tại
[ ] submission.csv tồn tại
[ ] submission đúng Id,SalePrice
[ ] không có index
[ ] số dòng submission = số dòng test
[ ] Kaggle score được ghi
```

### Trước khi nộp
```text
[ ] Không có API key trong Git
[ ] Không có file code trống
[ ] Notebook có code mẫu + TODO
[ ] Interface không đổi ngoài thống nhất chung
[ ] Báo cáo bám CRISP-DM
[ ] Cả nhóm test toàn bộ project
```

## 11. Nguyên tắc cốt lõi

**Làm song song + interface cố định + mock data khi bị chặn + bàn giao rõ input/output + không sửa file của owner khác = tích hợp nhanh ở cuối.**
