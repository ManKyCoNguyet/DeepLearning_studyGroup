# LAB 02 – HOUSE PRICES
# PROJECT SPECIFICATION – 1 WEEK


## 0. MỤC TIÊU CHUNG

Đề tài:
Kaggle – House Prices: Advanced Regression Techniques

Mục tiêu:
- Hiểu bài toán dự đoán giá nhà.
- Đọc và tham khảo bài báo De Cock – Ames Housing.
- Thực hiện quy trình CRISP-DM.
- Tiền xử lý dữ liệu.
- Xây dựng và so sánh 6 mô hình hồi quy.
- Xây dựng MLP bằng PyTorch.
- Theo dõi experiment bằng W&B cho MLP.
- Ghi kết quả experiment vào Excel.
- Tạo file submission và tham gia Kaggle.
- Viết báo cáo ngắn gọn.
- Source code phải có thể chạy/test.

Thời gian thực hiện:
- 1 tuần.
- Không xây dựng project quá phức tạp.
- Ưu tiên: chạy được → kết quả đúng → báo cáo rõ → Kaggle submission.



# 1. 6 MÔ HÌNH CHÍNH THỨC

Chỉ sử dụng đúng 6 mô hình sau:

MODEL_01 = Linear Regression
MODEL_02 = Decision Tree Regressor
MODEL_03 = Random Forest Regressor
MODEL_04 = Gradient Boosting Regressor
MODEL_05 = XGBoost Regressor
MODEL_06 = MLP PyTorch

KHÔNG sử dụng:
- Ridge Regression
- Logistic Regression
- KNN Classifier
- Naive Bayes

Lý do:
SalePrice là biến liên tục → đây là bài toán Regression.


# 2. CẤU TRÚC PROJECT CỐ ĐỊNH

```
lab02_house_price/
│
├── README.md
│   # Giới thiệu ngắn về project:
│   # - Đề tài
│   # - Mục tiêu
│   # - 6 mô hình sử dụng
│   # - Cách cài đặt và chạy project
│   # - Quy trình tổng quát
│   # Đây là file đầu tiên người khác đọc khi mở project.
│   # CẢ NHÓM có thể chỉnh sửa, nhưng không tự ý thay đổi cấu trúc project.
│
├── PROJECT_SPEC.md
│   # TÀI LIỆU QUY ĐỊNH CHÍNH CỦA PROJECT.
│   # Ghi toàn bộ yêu cầu mà nhóm phải tuân thủ:
│   # - mục tiêu
│   # - 6 model
│   # - CRISP-DM
│   # - phân công
│   # - interface
│   # - input/output cố định
│   # - quy tắc code
│   # - quy tắc Kaggle
│   # - checklist trước khi nộp
│   # Mọi thành viên PHẢI đọc file này trước khi code.
│   # Không tự ý sửa các quy định nếu chưa thống nhất cả nhóm.
│
├── requirements.txt
│   # Danh sách các thư viện Python cần cài.
│   # Ví dụ:
│   # pandas, numpy, sklearn, xgboost, torch, wandb...
│   # Dùng để các thành viên cài môi trường giống nhau.
│   # Không tự ý thêm thư viện nếu không cần thiết.
│
├── .gitignore
│   # Quy định các file Git KHÔNG theo dõi.
│   # Ví dụ:
│   # - dataset gốc
│   # - file model lớn
│   # - API key
│   # - cache
│   # - notebook checkpoint
│   # Giúp repository không bị rác hoặc lộ thông tin bí mật.
│
├── .env.example
│   # Mẫu biến môi trường.
│   # Dùng để hướng dẫn cách khai báo các thông tin như:
│   # WANDB_API_KEY
│   # KHÔNG ghi API key thật vào file này hoặc GitHub.
│
│
├── configs/
│   # Chứa các cấu hình dùng chung của project.
│   # Ví dụ: random seed, target, validation size, tên model...
│   # Mục đích là tránh việc mỗi thành viên tự đặt một cấu hình khác nhau.
│
│   └── config.yaml
│       # Cấu hình CHUNG của project.
│       # Ví dụ:
│       # - seed = 42
│       # - target = SalePrice
│       # - validation_size = 0.2
│       # - danh sách 6 model
│       # Đây là file cấu hình, KHÔNG chứa code training.
│
│
├── data/
│   # Toàn bộ dữ liệu của project.
│   # Chia thành RAW và PROCESSED để phân biệt:
│   # dữ liệu gốc và dữ liệu sau preprocessing.
│
│   ├── raw/
│   │   # Dữ liệu GỐC tải từ Kaggle.
│   │   # Không chỉnh sửa trực tiếp các file trong thư mục này.
│   │   # Owner: TV1.
│   │
│   │   ├── train.csv
│   │   │   # Dataset training gốc từ Kaggle.
│   │   │   # Chứa các feature và target SalePrice.
│   │   │
│   │   └── test.csv
│   │       # Dataset test gốc từ Kaggle.
│   │       # Không có SalePrice.
│   │       # Được sử dụng cuối cùng để tạo submission.
│   │
│   └── processed/
│       # Dữ liệu SAU KHI preprocessing.
│       # Được tạo bởi TV1.
│       # TV2 và TV3 chỉ ĐỌC dữ liệu ở đây,
│       # không tự ý preprocessing lại.
│
│       ├── X_train.npy
│       │   # Feature training sau preprocessing.
│       │   # Input cho ML và MLP.
│       │
│       ├── X_val.npy
│       │   # Feature validation sau preprocessing.
│       │   # Dùng để đánh giá model trong quá trình phát triển.
│       │
│       ├── y_train.npy
│       │   # Target SalePrice tương ứng với X_train.
│       │
│       ├── y_val.npy
│       │   # Target SalePrice tương ứng với X_val.
│       │
│       ├── X_test.npy
│       │   # Feature test sau preprocessing.
│       │   # Dùng để tạo prediction cuối cùng cho Kaggle.
│       │
│       ├── preprocessor.joblib
│       │   # Preprocessor đã được fit trên training data.
│       │   # Dùng để đảm bảo validation/test được transform
│       │   # theo cùng một quy trình.
│       │
│       └── feature_names.json
│           # Danh sách tên feature sau preprocessing/encoding.
│           # Dùng để kiểm tra và giải thích dữ liệu sau biến đổi.
│
│
├── notebooks/
│   # Các notebook dùng để thực hiện từng bước của project.
│   # Notebook chủ yếu dùng để:
│   # - chạy thử
│   # - EDA
│   # - visualization
│   # - experiment
│   # - trình bày quá trình
│   #
│   # Mỗi notebook có OWNER riêng.
│   # Không tự ý sửa notebook của thành viên khác.
│
│   ├── 01_data_understanding.ipynb
│   │   # Owner: TV1
│   │   # CRISP-DM:
│   │   # Business Understanding
│   │   # Data Understanding
│   │   #
│   │   # Làm:
│   │   # - đọc train/test
│   │   # - kiểm tra shape
│   │   # - info/describe
│   │   # - kiểm tra target SalePrice
│   │   # - missing values
│   │   # - kiểu dữ liệu
│   │   # - EDA
│   │   # - correlation
│   │   # - visualization cần thiết
│   │   #
│   │   # Notebook PHẢI có:
│   │   # - markdown mô tả việc cần làm
│   │   # - code mẫu
│   │   # - TODO để TV1 hoàn thiện
│   │
│   ├── 02_preprocessing.ipynb
│   │   # Owner: TV1
│   │   # CRISP-DM:
│   │   # Data Preparation
│   │   #
│   │   # Làm:
│   │   # - load raw data
│   │   # - tách X/y
│   │   # - train/validation split
│   │   # - missing values
│   │   # - categorical encoding
│   │   # - numerical processing
│   │   # - target transformation nếu sử dụng
│   │   # - tránh data leakage
│   │   # - lưu processed data
│   │   #
│   │   # PHẢI tạo đúng các file trong data/processed/.
│   │   # Notebook có code mẫu + TODO.
│   │
│   ├── 03_ml_models.ipynb
│   │   # Owner: TV2
│   │   # CRISP-DM:
│   │   # Modeling – Machine Learning
│   │   #
│   │   # Chạy đúng 5 model:
│   │   # MODEL_01 Linear Regression
│   │   # MODEL_02 Decision Tree Regressor
│   │   # MODEL_03 Random Forest Regressor
│   │   # MODEL_04 Gradient Boosting Regressor
│   │   # MODEL_05 XGBoost Regressor
│   │   #
│   │   # Làm:
│   │   # - load processed data
│   │   # - train model
│   │   # - validation prediction
│   │   # - tính metrics
│   │   # - đo training time
│   │   # - ghi experiment
│   │   #
│   │   # Không thêm model khác nếu chưa thống nhất.
│   │   # Notebook có code mẫu + TODO.
│   │
│   ├── 04_mlp_pytorch.ipynb
│   │   # Owner: TV3
│   │   # CRISP-DM:
│   │   # Modeling – Deep Learning
│   │   #
│   │   # MODEL_06 = MLP PyTorch
│   │   #
│   │   # Làm:
│   │   # - load processed data
│   │   # - xây dựng MLP
│   │   # - DataLoader
│   │   # - loss function
│   │   # - optimizer
│   │   # - training loop
│   │   # - validation
│   │   # - early stopping
│   │   # - lưu checkpoint
│   │   # - lưu history
│   │   # - W&B
│   │   # - loss curve
│   │   #
│   │   # Notebook có code mẫu + TODO.
│   │
│   └── 05_kaggle_submission.ipynb
│       # Owner: TV4
│       # CRISP-DM:
│       # Deployment / Kaggle
│       #
│       # Làm:
│       # - load dữ liệu
│       # - load preprocessing
│       # - sử dụng final model đã thống nhất
│       # - train final model
│       # - predict test.csv
│       # - tạo submission.csv
│       # - kiểm tra format
│       # - submit Kaggle
│       # - ghi Kaggle score
│       #
│       # Notebook có code mẫu + TODO.
│       # Đây là notebook cuối cùng của pipeline.
│
│
├── src/
│   # Source code dùng chung của project.
│   # Notebook gọi các hàm trong src/.
│   #
│   # QUAN TRỌNG:
│   # Các file .py phải có interface CỐ ĐỊNH.
│   # Không tự ý đổi tên hàm/input/output.
│
│   ├── preprocessing.py
│   │   # Owner: TV1
│   │   #
│   │   # Nhiệm vụ:
│   │   # - đọc train.csv/test.csv
│   │   # - preprocessing
│   │   # - train/validation split
│   │   # - lưu processed data
│   │   #
│   │   # Input file:
│   │   # data/raw/train.csv
│   │   # data/raw/test.csv
│   │   #
│   │   # Hàm CỐ ĐỊNH:
│   │   #
│   │   # load_raw_data(data_dir="data/raw")
│   │   # Input:
│   │   #   data_dir: str
│   │   # Output:
│   │   #   train_df, test_df
│   │   #
│   │   # preprocess_and_split(
│   │   #     train_df,
│   │   #     test_df,
│   │   #     processed_dir="data/processed",
│   │   #     validation_size=0.2,
│   │   #     random_state=42
│   │   # )
│   │   #
│   │   # Output THEO ĐÚNG THỨ TỰ:
│   │   #   X_train
│   │   #   X_val
│   │   #   y_train
│   │   #   y_val
│   │   #   X_test
│   │   #   preprocessor
│   │   #
│   │   # File phải có CODE MẪU để thành viên hoàn thiện.
│   │
│   ├── ml_models.py
│   │   # Owner: TV2
│   │   #
│   │   # Nhiệm vụ:
│   │   # - định nghĩa 5 ML models
│   │   # - training
│   │   # - prediction
│   │   #
│   │   # Input data:
│   │   # data/processed/X_train.npy
│   │   # data/processed/y_train.npy
│   │   # data/processed/X_val.npy
│   │   # data/processed/y_val.npy
│   │   #
│   │   # Hàm CỐ ĐỊNH:
│   │   #
│   │   # build_model(model_id)
│   │   # Input:
│   │   #   model_id: str
│   │   # Output:
│   │   #   regression model
│   │   #
│   │   # train_one_model(model_id, X_train, y_train)
│   │   # Input:
│   │   #   model_id: str
│   │   #   X_train: numpy.ndarray
│   │   #   y_train: numpy.ndarray
│   │   # Output:
│   │   #   model
│   │   #   training_time_seconds
│   │   #
│   │   # predict_price(model, X)
│   │   # Input:
│   │   #   model
│   │   #   X: numpy.ndarray
│   │   # Output:
│   │   #   predictions: numpy.ndarray
│   │   #
│   │   # File phải có CODE MẪU.
│
│   ├── mlp.py
│   │   # Owner: TV3
│   │   #
│   │   # Nhiệm vụ:
│   │   # - định nghĩa MLP PyTorch
│   │   # - training
│   │   # - prediction
│   │   #
│   │   # Input:
│   │   # data/processed/X_train.npy
│   │   # data/processed/y_train.npy
│   │   # data/processed/X_val.npy
│   │   # data/processed/y_val.npy
│   │   #
│   │   # Class CỐ ĐỊNH:
│   │   #
│   │   # HousePriceMLP(
│   │   #     input_dim,
│   │   #     hidden_dims=(256,128,64),
│   │   #     dropout=0.20
│   │   # )
│   │   #
│   │   # Hàm CỐ ĐỊNH:
│   │   #
│   │   # train_mlp(
│   │   #     X_train,
│   │   #     y_train,
│   │   #     X_val,
│   │   #     y_val,
│   │   #     epochs=100,
│   │   #     batch_size=64,
│   │   #     lr=1e-3,
│   │   #     patience=15,
│   │   #     seed=42
│   │   # )
│   │   #
│   │   # Output:
│   │   #   model
│   │   #   history
│   │   #   training_time_seconds
│   │   #   device
│   │   #
│   │   # predict_mlp(model, X, device=None)
│   │   # Output:
│   │   #   numpy.ndarray
│   │   #
│   │   # File phải có CODE MẪU.
│
│   └── evaluation.py
│       # Owner: TV4
│       #
│       # Nhiệm vụ:
│       # - tính metrics
│       # - tổng hợp kết quả
│       # - lưu model comparison
│       #
│       # Hàm CỐ ĐỊNH:
│       #
│       # rmsle(y_true, y_pred)
│       # Input:
│       #   numpy.ndarray
│       # Output:
│       #   float
│       #
│       # regression_metrics(y_true, y_pred)
│       # Input:
│       #   y_true: numpy.ndarray
│       #   y_pred: numpy.ndarray
│       # Output:
│       #   {
│       #       "RMSLE": float,
│       #       "RMSE": float,
│       #       "MAE": float,
│       #       "R2": float
│       #   }
│       #
│       # save_model_results(rows, path="results/model_results.csv")
│       # Input:
│       #   rows: list[dict]
│       #   path: str
│       # Output:
│       #   CSV file
│       #
│       # File phải có CODE MẪU.
│
│
├── experiments/
│   # Lưu kết quả của các lần thử nghiệm.
│   # Không phải source code.
│   # Dùng để theo dõi quá trình model development.
│
│   ├── experiment_log.xlsx
│   │   # Bảng ghi lại các experiment của cả nhóm.
│   #
│   # Các cột cố định:
│   # Experiment
│   # Member
│   # Model
│   # Parameters
│   # RMSLE
│   # RMSE
│   # MAE
│   # R2
│   # Training Time
│   # Kaggle Score
│   # Notes
│   #
│   # Mỗi experiment đáng kể phải được ghi lại.
│
│   ├── mlp_history.csv
│   │   # Lịch sử training của MLP.
│   # Ví dụ:
│   # epoch, train_loss, val_loss
│   # Dùng để vẽ learning curve.
│   # Owner chính: TV3.
│
│   └── best_mlp.pt
│       # Checkpoint của MLP tốt nhất.
│       # Được lưu trong quá trình training.
│       # Owner chính: TV3.
│
│
├── results/
│   # Kết quả cuối cùng của các model.
│   # Chủ yếu do TV4 tổng hợp.
│
│   ├── model_results.csv
│   │   # Bảng kết quả so sánh 6 model.
│   #
│   # Cột CỐ ĐỊNH:
│   # model
│   # RMSLE
│   # RMSE
│   # MAE
│   # R2
│   # training_time_seconds
│   # kaggle_score
│   # notes
│   #
│   # Phải có đúng 6 model.
│
│   ├── predictions/
│   │   # Chứa file prediction dùng cho Kaggle.
│   │
│   │   └── submission.csv
│   │       # FILE SUBMISSION CUỐI CÙNG.
│       # Kaggle sử dụng file này để chấm.
│       #
│       # Format BẮT BUỘC:
│       #
│       # Id,SalePrice
│       #
│       # Không có pandas index.
│       # Số dòng phải tương ứng với test.csv.
│       # Không đổi tên cột.
│
│   └── figures/
│       # Chứa các biểu đồ kết quả dùng trong báo cáo.
│       #
│       # Ví dụ:
│       # - model comparison
│       # - metric comparison
│       # - prediction/error visualization
│       # - MLP result
│       #
│       # Không cần lưu mọi biểu đồ đã thử.
│       # Chỉ giữ những hình thực sự dùng.
│
│
├── reports/
│   # Tài nguyên phục vụ báo cáo.
│   # Báo cáo chính có thể đặt ở đây nếu nhóm muốn.
│
│   ├── figures/
│   │   # Các hình sử dụng trong báo cáo.
│   │   # Có thể lấy từ results/figures.
│   │
│   └── tables/
│       # Các bảng sử dụng trong báo cáo.
│       # Ví dụ:
│       # - dataset summary
│       # - preprocessing summary
│       # - model comparison
│       # - Kaggle result
│
│
└── docs/
    # Tài liệu QUY ƯỚC để các thành viên làm việc thống nhất.
    # ĐÂY LÀ PHẦN RẤT QUAN TRỌNG ĐỂ TRÁNH XUNG ĐỘT CODE.
    #
    # Thành viên nên đọc docs trước khi code.
    │
    ├── INTERFACE_CONTRACT.md
    │   # QUAN TRỌNG NHẤT.
    # Quy định interface giữa các thành viên.
    #
    # Ghi rõ:
    # - file nào đọc input nào;
    # - hàm nào;
    # - tên hàm;
    # - tham số;
    # - kiểu dữ liệu;
    # - output;
    # - thứ tự output;
    # - tên metric;
    # - format submission.
    #
    # Nếu muốn thay đổi interface → phải thống nhất cả nhóm.
    #
    │
    ├── TEAM_ASSIGNMENT.md
    │   # Phân công công việc 4 thành viên.
    #
    # Ghi rõ:
    # - TV1 làm gì;
    # - TV2 làm gì;
    # - TV3 làm gì;
    # - TV4 làm gì;
    # - phần báo cáo mỗi người phụ trách;
    # - thời gian 1 tuần.
    #
    │
    ├── FILE_OWNERSHIP.md
    │   # Quy định OWNER của từng file.
    #
    # Mục đích:
    # tránh hai thành viên cùng sửa một file.
    #
    # Ví dụ:
    # TV1 → preprocessing.py
    # TV2 → ml_models.py
    # TV3 → mlp.py
    # TV4 → evaluation.py
    #
    # Thành viên khác chỉ review,
    # không tự ý sửa trực tiếp.
    #
    │
    ├── CRISP_DM.md
    │   # Hướng dẫn cấu trúc báo cáo theo CRISP-DM.
    #
    # Gồm:
    # 1. Business Understanding
    # 2. Data Understanding
    # 3. Data Preparation
    # 4. Modeling
    # 5. Evaluation
    # 6. Deployment / Kaggle
    # 7. Conclusion
    #
    # Báo cáo phải ngắn gọn vì project chỉ có 1 tuần.
    #
    │
    ├── REPORT_STRUCTURE.md
    │   # Cấu trúc báo cáo cuối cùng.
    #
    # Phân chia:
    # TV1 → Business + Data Understanding + Data Preparation
    # TV2 → Modeling – 5 ML
    # TV3 → Modeling – MLP
    # TV4 → Evaluation + Kaggle
    # Cả nhóm → Conclusion + References + review.
    #
    │
    └── WORKFLOW.md
        # Quy trình làm việc trong 1 tuần.
        #
        # Mục tiêu:
        # 4 thành viên có thể làm song song.
        #
        # TV1 không cần chờ TV2.
        # TV2 không cần chờ TV3.
        # TV3 không cần chờ TV1.
        # TV4 có thể dựng evaluation framework trước.
        #
        # Khi integration:
        # tất cả phải tuân thủ INTERFACE_CONTRACT.
```


# 3. QUY TẮC BẮT BUỘC CHO TẤT CẢ FILE CODE


## 3.1. Không được để file code trống

Mọi file:
- .py
- .ipynb

đều phải có:
- code mẫu;
- comment giải thích;
- input;
- output;
- TODO cho phần thành viên cần hoàn thiện.

Không được tạo file chỉ có:

    # TODO

mà không có code minh họa.

## 3.2. Notebook

Mỗi notebook phải có:

1. Markdown:
   - mục tiêu notebook;
   - việc cần làm;
   - input;
   - output;
   - owner.

2. Code mẫu:
   - import;
   - load dữ liệu;
   - ví dụ xử lý;
   - ví dụ visualization/model/training tùy notebook.

3. TODO:
   - những phần thành viên phải tự hoàn thiện.

Thành viên được phép bổ sung code,
nhưng KHÔNG được thay đổi interface đã quy định.

## 3.3. File .py

Mỗi file .py phải ghi rõ:

- Đọc dữ liệu từ file nào nếu có.
- Hàm public nào.
- Tên hàm cố định.
- Input của hàm.
- Kiểu dữ liệu input.
- Output của hàm.
- Kiểu dữ liệu output.
- Ví dụ sử dụng.

Không tự ý:
- đổi tên hàm;
- đổi thứ tự tham số;
- đổi tên file;
- đổi kiểu output;
- đổi format output.

## 3.4. Nếu cần thay đổi interface

PHẢI báo cho cả nhóm.

Không tự ý sửa interface vì có thể làm hỏng code thành viên khác.



# 4. PHÂN CÔNG THÀNH VIÊN


TV1 – DATA
-----------------------------
Phụ trách:
- Business Understanding
- Data Understanding
- EDA
- Data Preparation
- preprocessing

File:
    src/preprocessing.py

Notebook:
    notebooks/01_data_understanding.ipynb
    notebooks/02_preprocessing.ipynb

Báo cáo:
    1. Business Understanding
    2. Data Understanding
    3. Data Preparation


TV2 – MACHINE LEARNING
-----------------------------
Phụ trách:
- 5 mô hình ML

Models:
    MODEL_01 Linear Regression
    MODEL_02 Decision Tree Regressor
    MODEL_03 Random Forest Regressor
    MODEL_04 Gradient Boosting Regressor
    MODEL_05 XGBoost Regressor

File:
    src/ml_models.py

Notebook:
    notebooks/03_ml_models.ipynb

Báo cáo:
    4.1 Modeling – Machine Learning


TV3 – DEEP LEARNING
-----------------------------
Phụ trách:
- MLP PyTorch
- training
- loss
- optimizer
- hyperparameters
- early stopping
- W&B

File:
    src/mlp.py

Notebook:
    notebooks/04_mlp_pytorch.ipynb

Output:
    experiments/best_mlp.pt
    experiments/mlp_history.csv

Báo cáo:
    4.2 Modeling – MLP PyTorch


TV4 – EVALUATION / KAGGLE
-----------------------------
Phụ trách:
- Evaluation metrics
- So sánh 6 model
- Experiment log
- Kaggle submission
- Integration cuối

File:
    src/evaluation.py

Notebook:
    notebooks/05_kaggle_submission.ipynb

Output:
    results/model_results.csv
    results/predictions/submission.csv

Báo cáo:
    5. Evaluation
    6. Deployment / Kaggle


CẢ NHÓM
-----------------------------
Cùng:
- review code;
- kiểm tra kết quả;
- hoàn thiện Conclusion;
- References;
- integration;
- test toàn bộ project.



# 5. FILE OWNERSHIP


TV1 chỉ sửa:

    src/preprocessing.py
    notebooks/01_data_understanding.ipynb
    notebooks/02_preprocessing.ipynb

TV2 chỉ sửa:

    src/ml_models.py
    notebooks/03_ml_models.ipynb

TV3 chỉ sửa:

    src/mlp.py
    notebooks/04_mlp_pytorch.ipynb

TV4 chỉ sửa:

    src/evaluation.py
    notebooks/05_kaggle_submission.ipynb
    results/

Cả nhóm:

    README.md
    PROJECT_SPEC.md
    docs/
    experiments/experiment_log.xlsx

Không tự ý sửa file thuộc owner khác.



# 6. INTERFACE TV1 → TV2 / TV3


Input gốc:

    data/raw/train.csv
    data/raw/test.csv

TV1 phải tạo:

    X_train
    X_val
    y_train
    y_val
    X_test

Lưu thành:

    data/processed/X_train.npy
    data/processed/X_val.npy
    data/processed/y_train.npy
    data/processed/y_val.npy
    data/processed/X_test.npy
    data/processed/preprocessor.joblib
    data/processed/feature_names.json

KHÔNG đổi tên.



# 7. src/preprocessing.py – INTERFACE CỐ ĐỊNH


File:
    src/preprocessing.py

Input file:

    data/raw/train.csv
    data/raw/test.csv

Public functions:

    load_raw_data(data_dir="data/raw")

Input:
    data_dir: str

Output:
    train_df, test_df

Kiểu:
    pandas.DataFrame, pandas.DataFrame


Hàm:

    preprocess_and_split(
        train_df,
        test_df,
        processed_dir="data/processed",
        validation_size=0.2,
        random_state=42
    )

Input:
    train_df: pandas.DataFrame
    test_df: pandas.DataFrame
    processed_dir: str
    validation_size: float
    random_state: int

Output THEO ĐÚNG THỨ TỰ:

    X_train
    X_val
    y_train
    y_val
    X_test
    preprocessor


Code mẫu tối thiểu:

    def load_raw_data(data_dir="data/raw"):
        train_df = pd.read_csv(f"{data_dir}/train.csv")
        test_df = pd.read_csv(f"{data_dir}/test.csv")
        return train_df, test_df


    def preprocess_and_split(
        train_df,
        test_df,
        processed_dir="data/processed",
        validation_size=0.2,
        random_state=42
    ):
        # TODO TV1:
        # - tách target
        # - train/validation split
        # - xử lý missing
        # - encoding
        # - numerical preprocessing
        # - fit preprocessor chỉ trên train
        # - transform validation/test
        # - lưu các file processed

        return (
            X_train,
            X_val,
            y_train,
            y_val,
            X_test,
            preprocessor
        )



# 8. NOTEBOOK 01 – DATA UNDERSTANDING


File:
    notebooks/01_data_understanding.ipynb

Owner:
    TV1

Mục tiêu:
    Business Understanding + Data Understanding

Phải làm:

1. Load train.csv/test.csv
2. Kiểm tra shape
3. head()
4. info()
5. describe()
6. target SalePrice
7. missing values
8. kiểu dữ liệu
9. EDA cơ bản
10. correlation
11. một số visualization quan trọng

Code mẫu:

    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns

    train = pd.read_csv("../data/raw/train.csv")
    test = pd.read_csv("../data/raw/test.csv")

    print(train.shape)
    print(test.shape)

    display(train.head())
    display(train.info())
    display(train["SalePrice"].describe())

    missing = train.isna().sum()
    display(missing[missing > 0].sort_values(ascending=False).head(20))

    sns.histplot(train["SalePrice"], kde=True)
    plt.show()

TODO TV1:
    - hoàn thiện EDA;
    - chọn biểu đồ đưa vào report;
    - giải thích các phát hiện.



# 9. NOTEBOOK 02 – PREPROCESSING


File:
    notebooks/02_preprocessing.ipynb

Owner:
    TV1

Mục tiêu:
    Data Preparation

Phải làm:

1. Load data
2. Xác định target
3. Tách X/y
4. Train/validation split
5. Missing values
6. Categorical encoding
7. Numerical processing
8. Fit preprocessor trên train
9. Transform validation/test
10. Lưu processed files
11. Kiểm tra interface

Code mẫu:

    import sys
    sys.path.append("../src")

    from preprocessing import (
        load_raw_data,
        preprocess_and_split
    )

    train, test = load_raw_data("../data/raw")

    (
        X_train,
        X_val,
        y_train,
        y_val,
        X_test,
        preprocessor
    ) = preprocess_and_split(
        train,
        test,
        "../data/processed"
    )

    print(X_train.shape)
    print(X_val.shape)
    print(X_test.shape)

    assert X_train.shape[1] == X_val.shape[1]
    assert X_train.shape[1] == X_test.shape[1]

TODO TV1:
    - hoàn thiện preprocessing;
    - kiểm tra leakage;
    - kiểm tra missing sau preprocessing.



# 10. src/ml_models.py – INTERFACE CỐ ĐỊNH


Input:

    data/processed/X_train.npy
    data/processed/X_val.npy
    data/processed/y_train.npy
    data/processed/y_val.npy

Public function:

    build_model(model_id)

Input:
    model_id: str

Model ID hợp lệ:

    MODEL_01
    MODEL_02
    MODEL_03
    MODEL_04
    MODEL_05

Output:
    sklearn/xgboost regression model


Public function:

    train_one_model(model_id, X_train, y_train)

Input:
    model_id: str
    X_train: numpy.ndarray
    y_train: numpy.ndarray

Output:

    model
    training_time_seconds


Public function:

    predict_price(model, X)

Input:
    model
    X: numpy.ndarray

Output:
    numpy.ndarray
    giá dự đoán ở scale SalePrice


Code mẫu:

    MODEL_BUILDERS = {
        "MODEL_01": lambda: LinearRegression(),
        "MODEL_02": lambda: DecisionTreeRegressor(
            random_state=42
        ),
        "MODEL_03": lambda: RandomForestRegressor(
            n_estimators=300,
            random_state=42,
            n_jobs=-1
        ),
        "MODEL_04": lambda: GradientBoostingRegressor(
            n_estimators=300,
            learning_rate=0.03,
            random_state=42
        ),
        "MODEL_05": lambda: XGBRegressor(
            n_estimators=500,
            learning_rate=0.03,
            random_state=42
        ),
    }


    def build_model(model_id):
        return MODEL_BUILDERS[model_id]


    def train_one_model(model_id, X_train, y_train):
        # TODO TV2:
        # build model
        # fit
        # đo training time
        # return model + time

        return model, training_time_seconds


    def predict_price(model, X):
        # TODO TV2
        return predictions



# 11. NOTEBOOK 03 – ML MODELS


File:
    notebooks/03_ml_models.ipynb

Owner:
    TV2

Phải chạy:

    MODEL_01 Linear Regression
    MODEL_02 Decision Tree Regressor
    MODEL_03 Random Forest Regressor
    MODEL_04 Gradient Boosting Regressor
    MODEL_05 XGBoost Regressor

Code mẫu:

    import sys
    sys.path.append("../src")

    from preprocessing import load_processed_data
    from ml_models import train_one_model, predict_price
    from evaluation import regression_metrics

    X_train, X_val, y_train, y_val, X_test = \
        load_processed_data("../data/processed")

    model_ids = [
        "MODEL_01",
        "MODEL_02",
        "MODEL_03",
        "MODEL_04",
        "MODEL_05"
    ]

    results = []

    for model_id in model_ids:

        model, training_time = train_one_model(
            model_id,
            X_train,
            y_train
        )

        val_pred = predict_price(
            model,
            X_val
        )

        metrics = regression_metrics(
            y_val,
            val_pred
        )

        print(model_id, metrics)

TODO TV2:
    - hoàn thiện 5 model;
    - điều chỉnh một số hyperparameter nếu cần;
    - ghi experiment;
    - không thêm model thứ 6.



# 12. src/mlp.py – INTERFACE CỐ ĐỊNH


Model:
    MODEL_06 = MLP PyTorch

Architecture mặc định:

    Input
      ↓
    Linear 256
      ↓
    ReLU
      ↓
    Dropout
      ↓
    Linear 128
      ↓
    ReLU
      ↓
    Dropout
      ↓
    Linear 64
      ↓
    ReLU
      ↓
    Linear 1

Class cố định:

    HousePriceMLP

Constructor:

    HousePriceMLP(
        input_dim,
        hidden_dims=(256,128,64),
        dropout=0.20
    )

Input:
    input_dim: int
    hidden_dims: tuple
    dropout: float

Output:
    PyTorch nn.Module


Hàm cố định:

    train_mlp(
        X_train,
        y_train,
        X_val,
        y_val,
        epochs=100,
        batch_size=64,
        lr=1e-3,
        patience=15,
        seed=42
    )

Input:

    X_train: numpy.ndarray
    y_train: numpy.ndarray
    X_val: numpy.ndarray
    y_val: numpy.ndarray

Output:

    model
    history
    training_time_seconds
    device


Hàm cố định:

    predict_mlp(model, X, device=None)

Input:
    model
    X: numpy.ndarray
    device

Output:
    numpy.ndarray


Code mẫu:

    class HousePriceMLP(nn.Module):

        def __init__(
            self,
            input_dim,
            hidden_dims=(256,128,64),
            dropout=0.20
        ):
            super().__init__()

            # TODO TV3:
            # xây dựng network

        def forward(self, x):
            # TODO TV3
            return output



# 13. NOTEBOOK 04 – MLP PYTORCH


File:
    notebooks/04_mlp_pytorch.ipynb

Owner:
    TV3

Phải làm:

1. Load processed data
2. Xác định input dimension
3. Tạo MLP
4. Loss function
5. Optimizer
6. DataLoader
7. Training loop
8. Validation
9. Early stopping
10. Save checkpoint
11. Save history
12. W&B tracking
13. Vẽ train/validation loss

Code mẫu:

    import sys
    sys.path.append("../src")

    from preprocessing import load_processed_data
    from mlp import train_mlp, predict_mlp
    from evaluation import regression_metrics

    X_train, X_val, y_train, y_val, X_test = \
        load_processed_data("../data/processed")

    model, history, training_time, device = train_mlp(
        X_train,
        y_train,
        X_val,
        y_val
    )

    val_pred = predict_mlp(
        model,
        X_val,
        device
    )

    metrics = regression_metrics(
        y_val,
        val_pred
    )

    print(metrics)

TODO TV3:
    - hoàn thiện training loop;
    - thử một vài hyperparameter;
    - W&B;
    - loss curve;
    - lưu best_mlp.pt.



# 14. src/evaluation.py – INTERFACE CỐ ĐỊNH


Public function:

    rmsle(y_true, y_pred)

Input:
    numpy.ndarray

Output:
    float


Public function:

    regression_metrics(y_true, y_pred)

Input:
    y_true: numpy.ndarray
    y_pred: numpy.ndarray

Output:

    {
        "RMSLE": float,
        "RMSE": float,
        "MAE": float,
        "R2": float
    }


Public function:

    save_model_results(
        rows,
        path="results/model_results.csv"
    )

Input:
    rows: list[dict]
    path: str

Output:
    file CSV


Code mẫu:

    def regression_metrics(y_true, y_pred):

        return {
            "RMSLE": rmsle(y_true, y_pred),
            "RMSE": np.sqrt(
                mean_squared_error(
                    y_true,
                    y_pred
                )
            ),
            "MAE": mean_absolute_error(
                y_true,
                y_pred
            ),
            "R2": r2_score(
                y_true,
                y_pred
            )
        }



# 15. NOTEBOOK 05 – KAGGLE SUBMISSION


File:
    notebooks/05_kaggle_submission.ipynb

Owner:
    TV4

Phải làm:

1. Load train/test
2. Load preprocessing
3. Xác định model cuối cùng theo kết quả validation
4. Train final model
5. Predict test.csv
6. Tạo submission.csv
7. Kiểm tra format
8. Submit Kaggle
9. Ghi Kaggle score

Output cố định:

    results/predictions/submission.csv

Format bắt buộc:

    Id,SalePrice

Code mẫu:

    import pandas as pd
    from pathlib import Path

    test = pd.read_csv(
        "../data/raw/test.csv"
    )

    # TODO TV4:
    # final_model = ...
    # test_pred = ...

    submission = pd.DataFrame({
        "Id": test["Id"],
        "SalePrice": test_pred
    })

    output_path = Path(
        "../results/predictions/submission.csv"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    submission.to_csv(
        output_path,
        index=False
    )

    # Kiểm tra
    assert list(submission.columns) == [
        "Id",
        "SalePrice"
    ]

    assert len(submission) == len(test)

    assert submission["SalePrice"].notna().all()

    print("Submission contract: PASS")



# 16. KAGGLE – QUY ĐỊNH


Notebook:

    notebooks/05_kaggle_submission.ipynb

File prediction:

    results/predictions/submission.csv

Kaggle chấm:

    submission.csv

Không submit:
- toàn bộ thư mục project;
- source code;
- experiment_log.xlsx.

Notebook có thể được đưa lên/chạy trên Kaggle để tạo submission.

File submission phải:

    Id,SalePrice

Không có pandas index.



# 17. EVALUATION RESULT


File:

    results/model_results.csv

Cột cố định:

    model
    RMSLE
    RMSE
    MAE
    R2
    training_time_seconds
    kaggle_score
    notes

Có đúng 6 model:

    Linear Regression
    Decision Tree Regressor
    Random Forest Regressor
    Gradient Boosting Regressor
    XGBoost Regressor
    MLP PyTorch



# 18. EXPERIMENT LOG


File:

    experiments/experiment_log.xlsx

Các cột:

    Experiment
    Member
    Model
    Parameters
    RMSLE
    RMSE
    MAE
    R2
    Training Time
    Kaggle Score
    Notes

Mỗi experiment đáng kể phải ghi lại.

Không cần thử hàng chục cấu hình.

Ưu tiên:
- baseline;
- một vài cấu hình hợp lý;
- chọn cấu hình;
- ghi kết quả.



# 19. W&B


W&B chủ yếu dùng cho MODEL_06 – MLP.

Theo dõi:

    learning_rate
    batch_size
    epochs
    hidden_dims
    dropout
    train_loss
    val_loss
    RMSLE
    RMSE
    MAE
    R2
    training_time

KHÔNG commit:

    WANDB_API_KEY

API key đặt trong:

    .env

hoặc biến môi trường.



# 20. BÁO CÁO NGẮN – CRISP-DM


Báo cáo KHÔNG chia thành quá nhiều chương.

Cấu trúc:

    BÌA

    PHÂN CÔNG THÀNH VIÊN

    1. BUSINESS UNDERSTANDING

    2. DATA UNDERSTANDING

    3. DATA PREPARATION

    4. MODELING
       4.1. Machine Learning
       4.2. MLP PyTorch

    5. EVALUATION

    6. DEPLOYMENT / KAGGLE

    7. CONCLUSION

    TÀI LIỆU THAM KHẢO

    PHỤ LỤC nếu cần



# 21. NỘI DUNG BÁO CÁO


## 1. BUSINESS UNDERSTANDING

Viết ngắn:

- bài toán;
- bối cảnh;
- mục tiêu;
- target SalePrice;
- regression;
- mục tiêu so sánh model.


## 2. DATA UNDERSTANDING

Trình bày:

- nguồn dữ liệu;
- train/test;
- số dòng/cột;
- các loại biến;
- missing values;
- phân phối SalePrice;
- một số EDA quan trọng;
- correlation.

Không cần đưa quá nhiều biểu đồ.


## 3. DATA PREPARATION

Trình bày:

- missing values;
- categorical encoding;
- numerical processing;
- target transformation nếu sử dụng;
- train/validation split;
- data leakage prevention.


## 4. MODELING

### 4.1. Machine Learning

Trình bày 5 model:

- Linear Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- XGBoost

Mỗi model:

- nguyên lý ngắn;
- cách áp dụng;
- hyperparameters chính;
- kết quả.


### 4.2. MLP PyTorch

Trình bày:

- architecture;
- input/output;
- activation;
- loss;
- optimizer;
- hyperparameters;
- training;
- early stopping;
- W&B.


## 5. EVALUATION

Metrics:

- RMSLE
- RMSE
- MAE
- R²
- Training Time

Bảng:

    Model | RMSLE | RMSE | MAE | R² | Time | Kaggle Score

Phân tích ngắn kết quả.


## 6. DEPLOYMENT / KAGGLE

Trình bày:

    Final model
        ↓
    Train
        ↓
    Test prediction
        ↓
    submission.csv
        ↓
    Kaggle

Có thể đưa screenshot Kaggle.


## 7. CONCLUSION

Ngắn:

- kết quả đạt được;
- hạn chế;
- hướng phát triển.



# 22. TIẾN ĐỘ 7 NGÀY


NGÀY 1
----------------
TV1:
- Data Understanding
- EDA

TV2:
- dựng 5 ML

TV3:
- dựng MLP

TV4:
- dựng evaluation


NGÀY 2–3
----------------
TV1:
- preprocessing

TV2:
- hoàn thiện 5 ML

TV3:
- training MLP

TV4:
- metrics + comparison


NGÀY 4
----------------
- chạy experiment
- W&B
- ghi Excel


NGÀY 5
----------------
- model comparison
- final model
- Kaggle submission


NGÀY 6
----------------
- hoàn thiện báo cáo


NGÀY 7
----------------
CẢ NHÓM:
- integration
- test
- kiểm tra interface
- kiểm tra submission
- kiểm tra báo cáo
- đóng gói
- nộp



# 23. NGUYÊN TẮC LÀM VIỆC SONG SONG


Không làm:

    TV1 xong
        ↓
    TV2 mới bắt đầu
        ↓
    TV3 mới bắt đầu

Mà làm song song:

    TV1 → Data
    TV2 → ML
    TV3 → MLP
    TV4 → Evaluation/Kaggle

TV2 và TV3 có thể dùng:
- dữ liệu tạm;
- mock array;
- input dimension tạm;

để dựng code trước.

Khi TV1 hoàn thiện preprocessing,
chỉ cần đưa đúng output theo INTERFACE_CONTRACT.



# 24. CHECKLIST TRƯỚC KHI NỘP


[ ] train.csv đúng vị trí
[ ] test.csv đúng vị trí

[ ] preprocessing chạy được

[ ] X_train/X_val/y_train/y_val/X_test tồn tại

[ ] 5 ML model chạy được

[ ] MLP PyTorch chạy được

[ ] W&B có experiment nếu sử dụng

[ ] experiment_log.xlsx được cập nhật

[ ] model_results.csv có đủ 6 model

[ ] metrics được tính

[ ] comparison table hoàn chỉnh

[ ] final model được chọn dựa trên validation

[ ] submission.csv tồn tại

[ ] submission có đúng:
        Id
        SalePrice

[ ] submission không có index

[ ] số dòng submission = số dòng test

[ ] Kaggle submission hoàn thành

[ ] Kaggle score được ghi lại

[ ] báo cáo bám CRISP-DM

[ ] source code chạy được

[ ] không có API key trong Git

[ ] không tự ý đổi interface

[ ] không có file code trống

[ ] notebook có code mẫu + TODO

[ ] .py có input/output cố định

[ ] cả nhóm test project trước khi nộp



# 25. QUY TẮC QUAN TRỌNG NHẤT


1. KHÔNG tự ý đổi tên file.
2. KHÔNG tự ý đổi tên hàm.
3. KHÔNG tự ý đổi input/output.
4. KHÔNG tự ý đổi format CSV.
5. KHÔNG sửa module của thành viên khác.
6. Mọi file code phải có code mẫu.
7. Notebook phải có:
       - việc cần làm
       - code minh họa
       - TODO
8. File .py phải có:
       - input source
       - public function
       - input format
       - output format
       - code mẫu.
9. Làm song song.
10. Nếu cần thay đổi interface → thống nhất cả nhóm trước.
11. Project phải hoàn thành trong 1 tuần.
12. Báo cáo phải ngắn và bám CRISP-DM.
13. Không thêm mô hình ngoài 6 model chính thức nếu chưa thống nhất.
14. Kaggle submission cuối cùng là:
       results/predictions/submission.csv
15. Submission phải có đúng:
       Id,SalePrice
