# Titanic Survival Prediction

## 1. Giới thiệu

Dự án xây dựng hệ thống dự đoán khả năng sống sót của hành khách trên tàu Titanic, sử dụng các mô hình Machine Learning tiêu biểu và Deep Learning bằng PyTorch.

Bài toán thuộc loại **Binary Classification**:
- `Survived = 0`: Không sống sót
- `Survived = 1`: Sống sót

Dataset sử dụng là **Titanic - Machine Learning from Disaster** trên Kaggle.

## 2. Mục tiêu

- Khám phá và hiểu dữ liệu Titanic.
- Xây dựng pipeline tiền xử lý có thể tái sử dụng.
- So sánh nhiều mô hình Machine Learning.
- Xây dựng MLP bằng PyTorch.
- Đánh giá các mô hình trên cùng một tập validation.
- Tạo file dự đoán để nộp Kaggle.
- Lưu kết quả, cấu hình và lịch sử huấn luyện để có thể tái lập thí nghiệm.

## 3. Mô hình

### Machine Learning
- Logistic Regression
- K-Nearest Neighbors (KNN)
- Decision Tree
- Random Forest
- Support Vector Machine (SVM)

### Deep Learning
- Multi-Layer Perceptron (MLP) bằng PyTorch

### Mở rộng tùy chọn
- XGBoost
- Feature Engineering nâng cao
- Hyperparameter tuning

## 4. Chỉ số đánh giá

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Training Time

Kaggle score chỉ được dùng để báo cáo kết quả submission, không dùng để chọn hyperparameter trên validation.

## 5. Quy trình

Data Understanding → EDA → Preprocessing → Training → Evaluation → Model Comparison → Final Prediction → Kaggle Submission

## 6. Cấu trúc chính

```text
titanic-survival-prediction/
├── README.md
├── PROJECT_SPEC.md
├── requirements.txt
├── .gitignore
├── .env.example
├── configs/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── evaluation.py
│   ├── train.py
│   ├── predict.py
│   └── models/
│       ├── ml_models.py
│       └── mlp.py
├── experiments/
├── results/
│   ├── predictions/
│   └── figures/
└── reports/
```

## 7. Chạy project

Cài thư viện:

```bash
pip install -r requirements.txt
```

Đặt dữ liệu Kaggle vào:

```text
data/raw/train.csv
data/raw/test.csv
```

Sau đó thực hiện notebook theo thứ tự:

```text
01_data_understanding
02_eda
03_preprocessing
04_ml_models
05_pytorch_mlp
06_model_comparison
```

## 8. Quy ước

- Không đổi tên file/function/interface đã thống nhất nếu chưa trao đổi.
- Không hard-code đường dẫn dữ liệu.
- Không commit `.env`, API key, credential, cache hoặc model checkpoint lớn nếu nhóm chưa thống nhất.
- Mỗi thành viên làm việc trên branch riêng.
- Mọi thay đổi phải được test trước khi merge.
- Kết quả thực nghiệm phải được lưu thành file, không chỉ ghi trong notebook.

## 9. Notebook

Tất cả 6 notebook đều có **code mẫu thực tế**, không phải notebook rỗng:
- 01: đọc và kiểm tra dữ liệu.
- 02: EDA và biểu đồ.
- 03: preprocessing và lưu dữ liệu processed.
- 04: train các model ML và lưu metrics.
- 05: train MLP PyTorch, history và checkpoint.
- 06: so sánh model, confusion matrix và tạo submission.

Sau khi đặt `train.csv` và `test.csv` vào `data/raw/`, nhóm có thể chạy notebook theo thứ tự.
