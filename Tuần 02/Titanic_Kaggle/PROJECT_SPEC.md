# PROJECT SPEC – Titanic Survival Prediction

## Dữ liệu
- `data/raw/train.csv`: 891 dòng, có nhãn `Survived`.
- `data/raw/test.csv`: 418 dòng, không có `Survived`.

## Biến sử dụng
`Pclass`, `Sex`, `Age`, `SibSp`, `Parch`, `Fare`, `Embarked`.

## Preprocessing
- Xử lý missing `Age`, `Fare`, `Embarked`.
- One-hot encoding cho biến phân loại.
- Bỏ `PassengerId`, `Name`, `Ticket`, `Cabin` theo quy trình đơn giản của tài liệu mẫu.
- Chia train/validation có stratify.
- Chuẩn hóa bằng `StandardScaler` cho các mô hình cần scale và MLP.

## Đánh giá
Accuracy, Precision, Recall, F1, ROC-AUC, confusion matrix và training time khi có thể.

## PyTorch
MLP: Input → Linear → ReLU → Linear → ReLU → Output; `BCEWithLogitsLoss`; Adam; có tuning cấu hình và lưu checkpoint.
