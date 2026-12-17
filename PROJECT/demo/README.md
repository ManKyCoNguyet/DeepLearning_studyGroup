# Demo Gradio SSD300 (D04)

Người làm: Danh.

App web nhỏ có 2 tab:
- **Ảnh**: upload ảnh hồ bơi, mô hình SSD300 vẽ khung **Drowning** (đỏ) và **Swimming** (xanh) kèm điểm tin cậy. Có thanh trượt để đổi ngưỡng score.
- **Video**: upload video (mp4), mô hình chạy trên từng khung hình và trả về video đã vẽ khung, kèm các giây có Drowning. Có thể chọn chỉ lấy 1 trong mỗi N khung hình để chạy nhanh hơn.

Lưu ý: đây chỉ là demo của đồ án môn học (mAP@0.5:0.95 khoảng 0.30), còn nhầm lớp và bỏ sót người. Không dùng thay cho cứu hộ thật.

## Checkpoint

Dùng `best.pt` của RQ1 fold 2 (fold tốt nhất trên tập val):
`experiments/ssd300/rq1/ssd300_rq1_f2_s42_20261125-085445/best.pt`

File này nặng 182 MB nên không có trên GitHub. Lấy từ Google Drive của Danh (`drowning/ssd300_rq1/`) rồi chép vào đường dẫn trên.

## Cách chạy

Chạy từ thư mục `PROJECT`:

```
pip install -r requirements.txt
pip install av
python demo/app.py
```

Thư viện `av` chỉ cần cho tab Video (đọc và ghi video).

Mở trình duyệt tại http://127.0.0.1:7860. Tắt app bằng Ctrl+C.

Tùy chọn hay dùng:
- `--device cpu`: chạy bằng CPU.
- `--share`: tạo link công khai (khi chạy trên Colab/Kaggle).
- `--wandb online`: ghi log lên W&B.

## Log

Mỗi lần mở app sẽ tạo thư mục `demo/runs/ssd300_demo_<ngày-giờ>/`, lưu ảnh đầu vào, ảnh kết quả và file `predictions_log.csv` (số khung, score, thời gian xử lý của từng lần dự đoán). Với video thì lưu video kết quả và bảng từng khung hình trong `videos/`, kèm file `videos_log.csv`. Thư mục này không up lên GitHub.

Video chỉ được xử lý từng khung hình riêng lẻ, không theo dõi người qua thời gian, nên nhãn có thể đổi qua lại giữa Drowning và Swimming giữa các khung hình.

Lần chạy đã log lên W&B: https://wandb.ai/tiennguyen0712-saigon-univercity/pool-drowning-detection/runs/t7qlb4v3
