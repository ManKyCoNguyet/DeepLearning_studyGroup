# Titanic Survival Prediction

Dự án phân loại nhị phân cho cuộc thi Kaggle **Titanic: Machine Learning from Disaster**. Quy trình được tổ chức theo tài liệu mẫu: Load Data → Data Analysis → Data Preprocessing → Define Model → Fit Model → Evaluation → Prediction → Submission.

## Mô hình
- Logistic Regression
- K-Nearest Neighbors
- Decision Tree
- Random Forest
- Support Vector Machine
- PyTorch MLP

## Chạy theo thứ tự
1. Đặt `train.csv` và `test.csv` vào `data/raw/`.
2. Chạy `notebooks/01_data_analysis.ipynb`.
3. Chạy `notebooks/02_data_preprocessing.ipynb`.
4. Chạy `notebooks/03_ml_models.ipynb`.
5. Chạy `notebooks/04_pytorch_mlp.ipynb`.
6. Chạy `notebooks/05_model_comparison.ipynb`.

Chi tiết input/output và quy ước nằm trong `PROJECT_SPEC.md` và README của từng thư mục.

## Cấu trúc thư mục
```
titanic-survival-prediction/
│
├── configs/
│   └── config.yaml                   → Cấu hình chung nếu cần chỉnh sửa       | TV1
│
├── data/
│   ├── raw/                          → Dữ liệu Titanic gốc                    | TV1
│   └── processed/                    → Dữ liệu sau preprocessing             | TV1
│
├── notebooks/
│   ├── 01_data_analysis.ipynb        → Phân tích và EDA                       | TV1
│   ├── 02_data_preprocessing.ipynb   → Tiền xử lý và chuẩn bị dữ liệu         | TV1
│   ├── 03_ml_models.ipynb            → Huấn luyện 5 mô hình ML                | TV2
│   ├── 04_pytorch_mlp.ipynb          → Huấn luyện và tuning MLP               | TV3
│   └── 05_model_comparison.ipynb     → So sánh model và tổng hợp kết quả      | TV4
│
├── src/
│   ├── data_loader.py                → Đọc và kiểm tra dữ liệu                | TV1
│   ├── preprocessing.py              → Feature engineering & preprocessing    | TV1
│   ├── evaluation.py                 → Tính các metrics đánh giá              | TV4
│   ├── prediction.py                 → Prediction và tạo submission           | TV4
│   │
│   └── models/
│       ├── ml_models.py              → Logistic, KNN, DT, RF, SVM             | TV2
│       └── mlp.py                    → Kiến trúc và training PyTorch MLP      | TV3
│
├── experiments/
│   └── titanic_mlp_v1/
│       ├── params.json               → Hyperparameters của MLP                | TV3
│       ├── tuning_results.csv        → Kết quả tuning                         | TV3
│       ├── best_model.pt             → Checkpoint MLP tốt nhất                | TV3
│       └── images/                   → Biểu đồ quá trình training              | TV3
│
├── results/
│   ├── model_results.csv             → Bảng tổng hợp kết quả các model        | TV4
│   ├── predictions/                  → Prediction của các model                | TV4
│   └── figures/                      → Biểu đồ so sánh kết quả                 | TV4
│
└── reports/
    └── report.tex                    → Phần báo cáo được phân công             | TV1 / TV2 / TV3 / TV4

```
