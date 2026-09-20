# Workflow

Làm song song:
- TV1 → Data
- TV2 → ML
- TV3 → MLP
- TV4 → Evaluation/Kaggle

TV2/TV3 có thể dùng mock array/input dimension để dựng code trước.
Khi TV1 hoàn thiện preprocessing, giao đúng output theo interface contract.

Trước khi nộp:
- raw data đúng vị trí
- preprocessing chạy
- 5 ML + MLP chạy
- experiment log cập nhật
- model_results đủ 6 model
- submission đúng `Id,SalePrice`, không index
- Kaggle score ghi lại
- báo cáo bám CRISP-DM
- không commit API key
- không đổi interface
- cả nhóm test project.
