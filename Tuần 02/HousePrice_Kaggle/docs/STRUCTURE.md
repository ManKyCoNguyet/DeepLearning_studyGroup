# Cây cấu trúc thư mục có chú thích

```text
lab02_house_price/
├── README.md                         # Giới thiệu, mục tiêu và cách chạy project
├── PROJECT_SPEC.md                   # Toàn bộ yêu cầu/contract của bài lab
├── requirements.txt                  # Danh sách thư viện Python cần cài
├── .gitignore                        # Loại file tạm, dữ liệu/secret khỏi Git
├── .env.example                      # Mẫu biến môi trường, đặc biệt W&B API key
│
├── configs/
│   └── config.yaml                   # Cấu hình dùng chung: đường dẫn, seed, MLP...
│
├── data/
│   ├── raw/                          # Dữ liệu gốc Kaggle, không chỉnh sửa trực tiếp
│   │   ├── train.csv                # Dữ liệu train + target SalePrice
│   │   └── test.csv                 # Dữ liệu test để tạo submission
│   └── processed/                    # Dữ liệu sau preprocessing, dùng cho model
│       ├── X_train.npy              # Feature train
│       ├── X_val.npy                # Feature validation
│       ├── y_train.npy              # Target train
│       ├── y_val.npy                # Target validation
│       ├── X_test.npy               # Feature test đã transform
│       ├── preprocessor.joblib      # Pipeline preprocessing đã fit
│       └── feature_names.json       # Tên feature sau encoding
│
├── notebooks/
│   ├── 01_data_understanding.ipynb # Business/Data Understanding + EDA
│   ├── 02_preprocessing.ipynb       # Data Preparation và kiểm tra interface
│   ├── 03_ml_models.ipynb           # Chạy 5 model Machine Learning
│   ├── 04_mlp_pytorch.ipynb         # Train/evaluate MLP + W&B
│   └── 05_kaggle_submission.ipynb   # Train final model và tạo submission
│
├── src/
│   ├── preprocessing.py              # Đọc và biến đổi dữ liệu; interface TV1
│   ├── ml_models.py                  # 5 model ML; interface TV2
│   ├── mlp.py                        # MLP PyTorch; interface TV3
│   └── evaluation.py                 # Metrics, kết quả model; interface TV4
│
├── experiments/
│   ├── experiment_log.xlsx           # Nhật ký experiment của nhóm
│   ├── mlp_history.csv               # Lịch sử train/validation của MLP
│   └── best_mlp.pt                   # Checkpoint MLP tốt nhất
│
├── results/
│   ├── model_results.csv             # Bảng kết quả đúng 6 model
│   ├── predictions/
│   │   └── submission.csv            # File Kaggle cuối: Id,SalePrice
│   └── figures/                      # Hình phục vụ phân tích/kết quả
│
├── reports/
│   ├── figures/                      # Hình chọn để đưa vào báo cáo
│   └── tables/                       # Bảng chọn để đưa vào báo cáo
│
└── docs/
    ├── STRUCTURE.md                  # Cây thư mục + tác dụng từng thư mục
    ├── INTERFACE_CONTRACT.md         # Contract input/output giữa các thành viên
    ├── TEAM_ASSIGNMENT.md            # Phân công TV1–TV4
    ├── FILE_OWNERSHIP.md             # Quyền sửa file của từng thành viên
    ├── CRISP_DM.md                   # Khung báo cáo theo CRISP-DM
    ├── REPORT_STRUCTURE.md            # Cấu trúc báo cáo ngắn
    └── WORKFLOW.md                   # Luồng làm việc song song và checklist
```
