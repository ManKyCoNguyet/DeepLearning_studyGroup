# P02 -- YOLOv3 Adapter và Smoke Test

**Người phụ trách:** Phương\
**Giai đoạn:** Model\
**Phạm vi:** Xây dựng YOLOv3 Adapter, tích hợp với pipeline chung và
thực hiện smoke test.

## 1. Mục tiêu

P02 triển khai YOLOv3 theo giao diện mô hình chung của dự án Drowning
Detection. Adapter sử dụng Dataset, transforms và Training Engine hiện
có, không xây dựng pipeline dữ liệu độc lập.

Các yêu cầu chính: - Khởi tạo kiến trúc YOLOv3 và nạp pretrained weights
khi cấu hình yêu cầu. - Hỗ trợ forward trong chế độ training và trả về
loss. - Hỗ trợ predict và chuẩn hóa kết quả detection theo output
contract chung. - Kiểm tra một batch train, một batch validation và một
lần predict. - Ghi lại implementation, phiên bản môi trường, nguồn
pretrained và thông tin license.

## 2. Thành phần bàn giao

  -------------------------------------------------------------------------------
  Thành phần                                  Vai trò
  ------------------------------------------- -----------------------------------
  `src/models/yolov3.py`                      YOLOv3 Adapter, `build_yolov3()`,
                                              `forward()` và `predict()`

  `configs/baselines/yolov3.yaml`             Cấu hình kiến trúc, pretrained
                                              weights, training và inference

  `src/training/yolov3/optimizer.py`          Optimizer theo các nhóm tham số
                                              YOLOv3

  `src/training/yolov3/warmup.py`             Warmup learning rate và momentum
                                              theo iteration

  `src/training/yolov3/checkpoint_state.py`   Callback lưu và khôi phục warmup
                                              state

  `src/visualization/error_analysis.py`       Tiện ích phân tích lỗi được bổ sung
                                              trong quá trình tích hợp metric,
                                              nếu được giữ lại trong nhánh bàn
                                              giao
  -------------------------------------------------------------------------------

Ba module trong `src/training/yolov3/` là phần hỗ trợ bổ sung ngoài phạm
vi tối thiểu của P02. Chúng giúp YOLOv3 tương thích với cách huấn luyện
của implementation upstream. Việc đưa các module này vào nhánh chung cần
được rà soát cùng người phụ trách Training Engine.

## 3. Kiến trúc và cấu hình mô hình

-   Họ mô hình: YOLOv3 chuẩn, backbone Darknet-53.
-   Input: ảnh RGB dạng tensor `[B, 3, 640, 640]`.
-   Kiểu dữ liệu ảnh: floating point, giá trị trong `[0, 1]`.
-   Số lớp detection: `2`.
-   Ánh xạ nhãn: `0 = Drowning`, `1 = Swimming`.
-   Định dạng bounding box: `xyxy`, tọa độ pixel.
-   NMS IoU threshold trong baseline: `0.45`.
-   Số detection tối đa mỗi ảnh: `100`.
-   Ngưỡng confidence demo: `0.25`.
-   Ngưỡng confidence cấu hình cho đánh giá: `0.001`.

Mô hình upstream được khởi tạo với detection head COCO 80 lớp, sau đó
cấu hình head cho bài toán hai lớp. Khi nạp checkpoint COCO, các tensor
tương thích được nạp; tensor thuộc detection head không tương thích kích
thước được loại khỏi quá trình nạp. Trong lần khởi tạo đã ghi nhận,
433/439 tensor tương thích được nạp.

Thông tin kiểm tra kiến trúc tại môi trường phát triển: 152 layers và
khoảng 61.53 triệu parameters. Các con số có thể thay đổi nếu mã nguồn
hoặc cấu hình upstream thay đổi.

## 4. Dataset và preprocessing

Adapter sử dụng Dataset và transforms chung của dự án: - Dataset:
`src/data/dataset.py`. - Transform: `Compose([Resize, ToTensor])`. -
Kích thước ảnh: `640 × 640`. - `Resize` kéo giãn ảnh trực tiếp về kích
thước đích, không letterbox và không giữ nguyên aspect ratio. - Bounding
box được scale riêng theo trục X và Y tương ứng với kích thước ảnh
mới. - Ảnh sau transform có dạng `[3, 640, 640]`, giá trị pixel
`[0, 1]`.

`YOLOv3Adapter._as_batch()` kiểm tra định dạng tensor, số chiều, số
kênh, kiểu floating point và giá trị hữu hạn. Hàm này không tự resize
hoặc chuẩn hóa lại ảnh.

Nếu thay đổi transform sang letterbox, resize giữ tỷ lệ hoặc kích thước
ảnh khác, cần kiểm tra lại quy trình tọa độ bounding box trước khi đánh
giá.

## 5. Output contract

### 5.1. Training -- `forward(images, targets)`

-   Nhận batch ảnh và danh sách target theo Dataset chung.
-   Chuyển target sang định dạng mà YOLOv3 loss yêu cầu.
-   Trả về dictionary loss để Training Engine chung thực hiện backward
    và optimizer step.
-   Các thành phần loss được tính bởi `ComputeLoss` của implementation
    YOLOv3 upstream.

### 5.2. Inference -- `predict()`

Mỗi phần tử trong danh sách kết quả tương ứng với một ảnh:

``` python
{
    "boxes": Tensor[N, 4],       # xyxy, pixel coordinates
    "labels": Tensor[N],        # class IDs: 0 or 1
    "scores": Tensor[N],        # confidence scores
    "image_id": Tensor[1]
}
```

Các kết quả NMS được chuyển về kiểu dữ liệu phù hợp với output contract.
`image_id` được giữ theo batch đầu vào. Khi không truyền `image_ids`,
adapter dùng giá trị `-1` làm định danh mặc định.

## 6. Implementation upstream và pretrained weights

### 6.1. Implementation

P02 sử dụng implementation YOLOv3 PyTorch từ repository: - Repository:
https://github.com/ultralytics/yolov3 - Các thành phần được sử dụng gồm
model backend, `ComputeLoss` và `non_max_suppression`. - Repository
upstream công bố giấy phép AGPL-3.0.

Branch/tag và commit hash thực tế của bản clone trong môi trường phát
triển chưa được ghi lại trong log. Không nên tự ghi `master` hoặc một
commit hash phỏng đoán làm phiên bản đã sử dụng.

Để ghi nhận chính xác phiên bản source trong môi trường có thư mục clone
`yolov3_repo`, chạy:

``` bash
cd /kaggle/working/yolov3_repo
git remote -v
git rev-parse HEAD
git describe --tags --always
```

### 6.2. Pretrained weights

-   Tên file: `yolov3.pt`.
-   Đường dẫn đã sử dụng tại Kaggle:
    `/kaggle/working/yolov3_repo/yolov3.pt`.
-   Nguồn tham chiếu: https://github.com/ultralytics/yolov3
-   Trang phát hành checkpoint:
    https://github.com/ultralytics/yolov3/releases
-   Checkpoint YOLOv3 tiêu chuẩn của upstream được công bố là pretrained
    trên COCO với 80 classes.
-   Trọng số được dùng để khởi tạo backbone và các tensor tương thích.
    Detection head được điều chỉnh cho hai lớp của dự án.

Log hiện có xác nhận tên file và vị trí sử dụng, nhưng chưa lưu URL tải
trực tiếp và SHA-256. URL asset chính xác và checksum cần được xác minh
từ file đang lưu trước khi ghi nhận là provenance đã kiểm chứng.

Tính SHA-256 bằng:

``` bash
sha256sum /kaggle/working/yolov3_repo/yolov3.pt
```

Không nên đưa file weights dung lượng lớn vào Git nếu repository không
có quy định lưu model artifacts. Có thể dùng Git LFS hoặc kho lưu trữ
artifact do nhóm thống nhất.

## 7. License và lưu ý sử dụng

Repository `ultralytics/yolov3` công bố giấy phép **GNU Affero General
Public License v3.0 (AGPL-3.0)**. Tham khảo: - Upstream LICENSE:
https://github.com/ultralytics/yolov3/blob/master/LICENSE - Upstream
README: https://github.com/ultralytics/yolov3#license

Khi phân phối mã nguồn có sử dụng hoặc sửa đổi các thành phần thuộc
repository upstream, nhóm cần đọc và tuân thủ các điều khoản AGPL-3.0,
bao gồm nghĩa vụ liên quan đến phân phối mã nguồn và sử dụng qua mạng
khi các điều khoản đó áp dụng.

License của mã nguồn và điều khoản đối với pretrained weights là hai vấn
đề cần kiểm tra riêng. Không nên mặc định license của repository tự động
giải quyết mọi quyền đối với weights, dữ liệu huấn luyện hoặc dữ liệu
COCO. Nhóm cần lưu lại metadata/điều khoản đi kèm asset weights cụ thể.

Tài liệu này không thay thế tư vấn pháp lý. Nếu dự án được sử dụng
thương mại hoặc phân phối thành sản phẩm, cần rà soát license với người
có chuyên môn.

## 8. Môi trường phát triển

Thông tin được ghi nhận trong phiên Kaggle phát triển P02:

  Thành phần            Phiên bản / thông tin
  --------------------- -----------------------
  Python                `3.13.16`
  PyTorch               `2.11.0+cu130`
  Ultralytics package   `8.4.216`
  CUDA                  Có khả dụng
  GPU                   Tesla T4 × 2
  GPU được chọn         `cuda:0`

`ultralytics==8.4.216` là phiên bản package được cài trong môi trường
Kaggle. Đây không thay thế cho commit hash của repository
`ultralytics/yolov3` được clone riêng. Khi tái lập môi trường, cần ghi
thêm phiên bản dependency thực tế từ `requirements.txt` và commit hash
upstream.

Có thể xuất thông tin môi trường bằng:

``` bash
python --version
python -m pip show torch ultralytics
nvidia-smi
```

## 9. Smoke test và kiểm tra tích hợp

P02 đã thực hiện các kiểm tra: - Khởi tạo YOLOv3, thay detection head
thành hai lớp và nạp pretrained weights tương thích. - Forward và tính
loss trong chế độ training. - Backward và optimizer step. - Chạy thử các
batch qua Training Engine chung. - Validation và kiểm tra validation
loss hữu hạn. - Predict, NMS và output gồm boxes, labels, scores,
image_id. - Đồng bộ thiết bị cho model, input và các thành phần
`ComputeLoss`. - Kiểm tra optimizer groups không thiếu hoặc trùng tham
số. - Kiểm tra warmup theo iteration. - Kiểm tra lưu và khôi phục warmup
state. - Kiểm tra preprocessing Resize và hệ tọa độ bounding box.

### 9.1. Một số kết quả smoke test đã ghi nhận

-   Batch đầu vào có dạng `[2, 3, 640, 640]`.
-   Forward, backward và optimizer step chạy thành công.
-   Training Engine chạy thử thành công.
-   Validation chạy và trả loss hữu hạn.
-   Predict trả cấu trúc detection theo output contract.
-   Optimizer kiểm tra bao phủ đầy đủ các nhóm tham số, không trùng lặp.
-   Warmup resume smoke test khôi phục từ epoch 1, iteration 382 và tiếp
    tục tăng iteration đúng với số batch được chạy trong test.

### 9.2. Baseline smoke run trên Fold 1

Một lần chạy baseline ban đầu sử dụng Fold 1: - 382 training batches. -
193 validation batches. - Epoch 1: train loss khoảng `1.600625`,
validation loss khoảng `1.615503`.

Trong lần tiếp tục chạy sau đó, log ghi nhận Epoch 2: - Train loss
khoảng `1.320553`. - Validation loss khoảng `1.555222`. - Warmup state
được lưu sau Epoch 2.

Các số liệu trên chỉ là log của lần chạy baseline/smoke trong quá trình
tích hợp. Chúng không phải kết quả đánh giá cuối cùng, không chứng minh
mô hình đã hội tụ và không được dùng thay cho kết quả thực nghiệm chính
thức.

### 9.3. Giới hạn phạm vi kiểm thử

P02 được phân công là YOLOv3 Adapter và smoke test. Các nội dung sau
không thuộc tiêu chí bàn giao tối thiểu: - Huấn luyện chính thức đủ 3
Fold. - Tối ưu hyperparameter bằng Optuna. - Chọn checkpoint tốt nhất
cho kết quả nghiên cứu cuối cùng. - So sánh hiệu năng cuối cùng giữa
YOLOv3, DETR, SSD300 và Faster R-CNN.

Các công việc này thuộc giai đoạn thực nghiệm/RQ1 theo kế hoạch chung
của nhóm.

## 10. Điều chỉnh bổ sung trong quá trình triển khai

Ngoài yêu cầu cốt lõi, P02 đã bổ sung:

1.  **Optimizer theo parameter groups:** tách BatchNorm weights, weights
    còn lại và bias để áp dụng weight decay phù hợp.
2.  **Warmup theo iteration:** điều chỉnh learning rate và momentum theo
    từng optimizer step.
3.  **Đồng bộ thiết bị cho ComputeLoss:** cập nhật device của loss
    module, anchors và BCE loss tensors theo device của batch để tránh
    lỗi CPU/CUDA.
4.  **Lưu và khôi phục warmup state:** bổ sung callback lưu
    `warmup_state.pt` và khôi phục iteration khi resume.
5.  **Mở rộng callback resume của Experiment Runner:** sử dụng hook
    `on_resume` để khôi phục trạng thái phụ thuộc riêng của YOLOv3. Đây
    là thay đổi ở file dùng chung, cần thông báo và rà soát khi tích hợp
    vào nhánh chính.
6.  **Kiểm tra output và tọa độ:** xác minh `Resize` hiện tại dùng
    stretch resize và scale bounding box theo từng trục; không tự thêm
    letterbox correction vào predict.

Các thay đổi bổ sung cần được giữ tách biệt, có mô tả và được nhóm
review trước khi merge. Không nên thay đổi hành vi chung của các model
adapter khác.

## 11. Cách sử dụng trong dự án

Ví dụ khởi tạo về mặt cấu trúc:

``` python
from src.models.yolov3 import build_yolov3

model = build_yolov3(
    cfg=cfg,
    repo_dir="/path/to/yolov3_repo",
)
```

Tham số thực tế của `build_yolov3()` cần đối chiếu với phiên bản
`src/models/yolov3.py` được commit trong repository. Cấu hình baseline
nằm tại:

``` text
configs/baselines/yolov3.yaml
```

Adapter được sử dụng cùng Dataset, transforms, collate function và
Training Engine chung của dự án. Không tạo pipeline Dataset riêng cho
YOLOv3.

## 12. Checklist bàn giao

-   [ ] Commit `src/models/yolov3.py`.
-   [ ] Commit `configs/baselines/yolov3.yaml`.
-   [ ] Commit các module hỗ trợ YOLOv3 được nhóm thống nhất sử dụng.
-   [ ] Xác nhận các thay đổi trong `experiment_runner.py` với người phụ
    trách Training Engine.
-   [ ] Ghi commit hash của repository upstream.
-   [ ] Ghi URL asset và SHA-256 của `yolov3.pt`.
-   [ ] Ghi rõ AGPL-3.0 và rà soát điều khoản đối với weights.
-   [ ] Đính kèm log smoke test train, validation và predict.
-   [ ] Xác nhận output contract với người phụ trách Evaluation.
-   [ ] Bàn giao hướng dẫn cấu hình và chạy cho người nhận.

## 13. Tóm tắt công việc P02

Phương đã xây dựng YOLOv3 Adapter để tích hợp mô hình YOLOv3 vào
pipeline phát hiện đuối nước chung của dự án. Công việc gồm khởi tạo
kiến trúc, nạp pretrained COCO weights, điều chỉnh detection head cho
hai lớp Drowning và Swimming, triển khai forward/predict theo output
contract, kết nối Dataset và Training Engine, đồng thời kiểm thử train,
validation, inference và xử lý device.

Trong quá trình triển khai, Phương bổ sung optimizer parameter groups,
warmup theo iteration, cơ chế lưu/khôi phục warmup state và callback
resume để tương thích với cách huấn luyện của YOLOv3 upstream. P02 tập
trung vào Adapter và smoke test, không bao gồm huấn luyện chính thức 3
Fold hoặc tối ưu hyperparameter.

## Tài liệu tham khảo

1.  Ultralytics, *YOLOv3 -- PyTorch implementation*:
    https://github.com/ultralytics/yolov3
2.  Ultralytics, *YOLOv3 Releases -- Pretrained Checkpoints*:
    https://github.com/ultralytics/yolov3/releases
3.  Ultralytics, *YOLOv3 License (AGPL-3.0)*:
    https://github.com/ultralytics/yolov3/blob/master/LICENSE
4.  Ultralytics, *YOLOv3 Documentation*:
    https://docs.ultralytics.com/models/yolov3
