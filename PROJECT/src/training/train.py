"""Điểm chạy huấn luyện dùng chung cho các mô hình.

Ví dụ:
    python -m src.training.train --config configs/baselines/yolov3.yaml

Luồng dự kiến: đọc cấu hình -> đặt seed -> tạo dataset/loader -> tạo model
adapter -> huấn luyện -> validation -> ghi log, metric và checkpoint.
"""
def main() -> None:
    """Đọc tham số dòng lệnh và điều phối pipeline huấn luyện."""
    raise NotImplementedError("Cần kết nối dataset, model adapter và training engine.")

if __name__ == "__main__":
    main()
