"""Bộ đánh giá dùng chung cho các mô hình phát hiện đối tượng.

Ví dụ:
    results = evaluate(model, test_loader)
    print(results["map_50_95"])

mAP (mean Average Precision - độ chính xác trung bình) được tính theo
ngưỡng IoU (Intersection over Union - tỷ lệ giao trên hợp) đã thống nhất.
"""
def evaluate(model, dataloader, iou_thresholds=(0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)):
    """Đánh giá mô hình và trả dictionary metric chuẩn hóa.

    TODO:
        Kết nối thư viện đánh giá detection; không tự viết metric khác nhau
        cho từng kiến trúc vì sẽ làm mất tính công bằng khi so sánh.
    """
    raise NotImplementedError("Cần tích hợp evaluator chung cho bốn model.")
