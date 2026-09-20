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
