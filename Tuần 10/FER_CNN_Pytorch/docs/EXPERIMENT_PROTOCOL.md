# EXPERIMENT PROTOCOL – BASELINE & COMPARISON

## 1. Mục đích
Thiết lập một baseline có thể tái lập, sau đó so sánh các kiến trúc CNN và một cấu hình learning rate. Mọi kết quả phải truy vết được về config, W&B run, training history và checkpoint.

## 2. Baseline chính thức trong kế hoạch: EXP01
- Model: `small` (SmallCNN)
- Seed: `42`
- Train split: `Training`
- Validation split: `PublicTest`
- Final test split: `PrivateTest` (chỉ dùng sau khi chốt mô hình)
- Max epochs: `40`
- Batch size: `128`
- Optimizer: `Adam`
- Learning rate: `0.001`
- Weight decay: `0.0001`
- Augmentation: `HorizontalFlip(p=0.5)` chỉ áp dụng trên tập train; validation/test không augmentation.
- Loss: `CrossEntropyLoss`
- Model selection: best checkpoint theo `PublicTest` validation loss.

**Lưu ý:** Đây là cấu hình baseline được chốt cho kế hoạch. Chỉ được ghi là baseline đã hoàn thành khi run thật đã pass checklist ở mục 7. Không lấy số liệu trong `demo_report.pdf` làm kết quả của nhóm.

## 3. Ma trận thí nghiệm
| Run | Model | Thay đổi so với EXP01 | Mục tiêu |
|---|---|---|---|
| EXP01 | SmallCNN | Không – baseline | Mốc đối chiếu |
| EXP02 | MediumCNN | Chỉ thay kiến trúc | So sánh kiến trúc |
| EXP03 | Medium01CNN | Chỉ thay kiến trúc | So sánh độ sâu/độ phức tạp |
| EXP04 | LargeCNN | Chỉ thay kiến trúc | So sánh năng lực và chi phí |
| EXP05 | Model tốt nhất theo PublicTest trong EXP01–04 | Chỉ đổi LR từ 0.001 thành 0.0005 | Khảo sát learning rate |

Giữ nguyên seed, split, preprocessing, batch size, optimizer, weight decay, augmentation và epoch budget (40) khi so sánh kiến trúc hoặc learning rate. Với EXP05, phải ghi rõ model được chọn từ EXP01–04 và có run đối chứng cùng kiến trúc ở LR=0.001. Nếu EXP05 đổi cả model lẫn learning rate thì không được kết luận riêng tác động của learning rate.

## 4. Phân công
- **TV4 – Experiment runner / data owner:** chạy EXP01 trước; chỉ sau khi EXP01 pass mới chạy EXP02–EXP05; lưu config, W&B, CSV history, checkpoint; xuất `logs/experiments/result_summary.csv`.
- **TV3 – Comparative analysis owner:** nhận kết quả từ TV4; lập bảng baseline-vs-experiments; tính chênh lệch metric; phân tích EXP01–EXP04 về kiến trúc và EXP05 về learning rate; viết phần phân tích thực nghiệm.
- **TV2:** cung cấp model cards và giải thích khác biệt SmallCNN/MediumCNN theo source code thực tế.
- **TV1:** cung cấp EDA, phân phối lớp/split và hỗ trợ giải thích lỗi theo lớp.
- Mọi thành viên có thể review chéo, nhưng không thay đổi chủ sở hữu đầu ra nêu trên.

## 5. Đầu ra bắt buộc của mỗi run
1. `configs/experiments.yaml` hoặc bản config được lưu riêng cùng run.
2. `logs/experiments/EXPxx_training_history.csv` gồm epoch, train loss, val loss, train metric, val metric và learning rate.
3. `checkpoints/EXPxx_<model>_seed42_best.pt`.
4. W&B run URL và run ID; nếu chạy offline thì lưu offline run directory và ghi rõ.
5. Tóm tắt: best epoch, best val loss, best val accuracy, validation Macro-F1, parameter count, runtime.
6. Lệnh chạy và phiên bản môi trường trong README/reproduce notes.

## 6. Đầu ra so sánh của TV3
- `logs/experiments/baseline_vs_experiments.csv`
- `reports/sections/TV3_experiment_analysis.md`
- `figures/BASELINE_vs_EXPERIMENTS.png` (hoặc biểu đồ tương đương)
- Bảng so sánh tối thiểu: run, model, seed, best epoch, val loss, val accuracy, val Macro-F1, parameter count, runtime, delta so với EXP01.
- EXP05 phải có so sánh LR=0.001 và LR=0.0005 trên cùng kiến trúc.
- Phân tích cả hiệu năng và trade-off; không chỉ xếp hạng accuracy.
- Không kết luận mô hình tốt hơn chỉ dựa vào PrivateTest.

## 7. Checklist nghiệm thu EXP01
- [ ] Dữ liệu đúng schema và split; train/val/test không bị trộn.
- [ ] Đúng cấu hình baseline nêu tại mục 2.
- [ ] Train/validation chạy được; loss/metrics là số hữu hạn; không có NaN/Inf.
- [ ] Có training history CSV và W&B run URL/run ID (hoặc ghi rõ offline).
- [ ] Có best checkpoint và load lại thành công.
- [ ] Evaluate lại trên PublicTest khớp với best metrics đã ghi.
- [ ] Có config snapshot, seed, best epoch, parameter count, runtime.
- [ ] Người review khác TV4 xác nhận file và kết quả.
- Chỉ khi tất cả mục trên đạt mới đánh dấu EXP01 = PASS và cho phép chạy full experiment matrix.

## 8. Nguyên tắc báo cáo
- Số liệu trong báo cáo phải truy về CSV/W&B/checkpoint.
- PublicTest là validation để chọn model/hyperparameter.
- PrivateTest chỉ chạy sau khi chốt mô hình và chỉ báo cáo final test.
- Không dùng kết quả demo_report.pdf làm kết quả thực nghiệm của nhóm.
- Nếu run lỗi, lưu log lỗi và ghi trạng thái FAILED; không xóa lịch sử để che run lỗi.
