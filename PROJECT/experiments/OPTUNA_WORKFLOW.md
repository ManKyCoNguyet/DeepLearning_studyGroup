# Quy trình Tối ưu hóa Siêu tham số (Optuna Hyperparameter Optimization Workflow)

Tài liệu này trình bày quy trình chuẩn hóa cho giai đoạn khảo sát, đánh giá và cố định bộ siêu tham số, được áp dụng thống nhất trên toàn bộ các kiến trúc mô hình nghiên cứu trong đề tài (bao gồm YOLOv3, SSD300, Faster R-CNN và DETR).

## 1. Trình tự Thực hiện

Nhằm đảm bảo tính ổn định của hệ thống huấn luyện, ngăn ngừa hiện tượng rò rỉ dữ liệu (data leakage) và tối ưu hóa tài nguyên tính toán, quy trình tối ưu hóa siêu tham số được tổ chức thành ba giai đoạn nối tiếp như sau:

### Giai đoạn 1: Kiểm thử Khởi động (Baseline Smoke Test)

1. **Thực thi thử nghiệm:** Tiến hành huấn luyện kiểm thử dựa trên tệp cấu hình cơ sở `configs/baselines/<model>.yaml` với ngân sách giới hạn (**3 epochs**, tối đa **30 batch huấn luyện** mỗi epoch) trên tập con **Development Fold 1**.

2. **Xác minh hệ thống:** Đánh giá tính toàn vẹn của luồng xử lý dữ liệu và mô hình, bao gồm: khả năng ghi nhận hàm mất mát (loss) và các chỉ số đánh giá (metrics), cơ chế lưu trữ trọng số (checkpoint), hoạt động của mô-đun đánh giá (`Evaluator`), cũng như việc đồng bộ hóa dữ liệu trực tuyến trên hệ thống Weights & Biases (W&B).

### Giai đoạn 2: Dò tìm Siêu tham số (Optuna Hyperparameter Search)

3. **Khởi tạo không gian tìm kiếm:** Nạp định nghĩa không gian siêu tham số và ngân sách tính toán từ `configs/searches/<model>_search.yaml`. Khởi tạo phiên nghiên cứu (Optuna Study) sử dụng thuật toán lấy mẫu **TPE (Tree-structured Parzen Estimator)** kết hợp cùng cơ chế cắt tỉa sớm **MedianPruner**.

4. **Đề xuất cấu hình thử nghiệm:** Tại mỗi lượt thử nghiệm (trial), hệ thống tiến hành lấy mẫu tổ hợp siêu tham số gồm: tốc độ học (`learning_rate`), hệ số suy giảm trọng số (`weight_decay`), kích thước lô (`batch_size`) và thuật toán tối ưu (`optimizer`) trong phạm vi kiến trúc hỗ trợ, đồng thời lưu trữ một bản sao cấu hình độc lập (`config snapshot`) cho từng trial.

5. **Huấn luyện và cắt tỉa:** Thực hiện huấn luyện tối đa **15 epochs** trên **Development Fold 1** (loại bỏ giới hạn số lượng batch của giai đoạn kiểm thử). Sau mỗi epoch, giá trị `val_map_50_95` trên tập thẩm định (validation) được báo cáo về Optuna để bộ cắt tỉa tự động dừng sớm các trial có hiệu năng kém.

6. **Ghi nhận nhật ký:** Lưu trữ đầy đủ siêu dữ liệu của từng trial, bao gồm: bộ tham số đề xuất, giá trị hàm mục tiêu, trạng thái kết thúc (`COMPLETE`, `PRUNED` hoặc `FAIL`), thời gian thực thi, chỉ số fold, hạt giống ngẫu nhiên (`seed`), liên kết W&B và tệp trọng số tương ứng.

### Giai đoạn 3: Đánh giá Xác nhận Chéo và Cố định Cấu hình (3-Fold Confirmation & Lock)

7. **Đánh giá kiểm chứng chéo:** Lựa chọn trial đạt hiệu năng cao nhất dựa trên chỉ số `val_map_50_95` tại tập thẩm định. Tiến hành huấn luyện và đánh giá kiểm chứng lại bộ siêu tham số này trên toàn bộ **3 folds của tập Development (`fold_1`, `fold_2`, `fold_3`)** theo cùng một giao thức thực nghiệm.

8. **Tổng hợp và khóa cấu hình:** Tính toán giá trị trung bình và độ lệch chuẩn ($\text{mean} \pm \text{std}$) qua 3 folds, sau đó cập nhật và cố định chính thức vào tệp cấu hình chuẩn tại `configs/selected/<model>_best.yaml` để phục vụ các thực nghiệm đánh giá chính thức (RQ1 và RQ2).

## 2. Quy chuẩn Triển khai Kỹ thuật (Implementation Contract)

Mọi mã nguồn thực thi quy trình tối ưu siêu tham số (`runner`) của các mô hình trong đề tài đều tuân thủ nghiêm ngặt các nguyên tắc kỹ thuật sau:

* **Hàm mục tiêu (Objective Function):** Trả về giá trị số thực `val_map_50_95` với mục tiêu tối đa hóa ($\text{maximize}$).

* **Cơ chế cắt tỉa sớm (Early Pruning):** Gọi hàm `trial.report(metric, epoch)` và kiểm tra điều kiện `trial.should_prune()` ngay sau khi kết thúc mỗi epoch để tối ưu hóa thời gian tính toán.

* **Cách ly dữ liệu kiểm thử (Strict Data Isolation):** Tuyệt đối không sử dụng tập dữ liệu **Test** trong suốt quá trình dò tìm và lựa chọn siêu tham số nhằm đảm bảo tính khách quan cho bước đánh giá cuối cùng.

* **Ngân sách huấn luyện đầy đủ:** Không áp dụng tham số giới hạn `max_train_batches` của giai đoạn kiểm thử khởi động vào các trial của Optuna.

* **Lưu trữ bền vững (Persistent Storage):** Sử dụng cơ sở dữ liệu quan hệ (SQLite hoặc tương đương) để lưu trữ trạng thái của Study, cho phép khôi phục và tiếp tục quá trình tìm kiếm nếu xảy ra gián đoạn; tên Study được đặt theo quy chuẩn bao gồm tên mô hình và phiên bản.

* **Xử lý ngoại lệ bộ nhớ (Out-of-Memory Handling):** Trong trường hợp kích thước lô (`batch_size`) vượt quá dung lượng bộ nhớ GPU (CUDA OOM), hệ thống ghi nhận trạng thái trial là `FAIL`, lưu chi tiết lỗi vào nhật ký và thực hiện thu hẹp không gian tìm kiếm ở lần chạy kế tiếp; tuyệt đối không tự động điều chỉnh ngầm giá trị `batch_size` trong quá trình thực thi.

## 3. Cấu trúc Lưu trữ Sản phẩm Đầu ra

Sau khi hoàn tất quy trình tối ưu hóa cho từng mô hình, toàn bộ kết quả và tài nguyên liên quan được tổ chức theo cấu trúc thư mục chuẩn của dự án:

* **Cấu hình tối ưu đã cố định:** `configs/selected/<model>_best.yaml`

* **Cơ sở dữ liệu Optuna và nhật ký chạy:** `experiments/<model>/optuna/` và `experiments/<model>/hyperparameter_study/`

* **Bảng số liệu tổng hợp kết quả:** `reports/tables/hyperparameter_study/<model>_screening.csv`

* **Biểu đồ trực quan hóa quá trình tối ưu:** `reports/figures/hyperparameter_study/<model>/`

* **Hệ thống theo dõi trực tuyến (W&B):** https://wandb.ai/tiennguyen0712-saigon-univercity/pool-drowning-detection
