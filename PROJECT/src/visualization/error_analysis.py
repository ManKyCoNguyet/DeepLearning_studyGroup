"""Thu thập các trường hợp dự đoán sai để phân tích lỗi.

Ví dụ:
    cases = collect_error_cases(predictions, ground_truths, score_threshold=0.5)

False positive là dự đoán có đối tượng nhưng thực tế không có; false negative
là trường hợp mô hình bỏ sót đối tượng thật.
"""
def collect_error_cases(predictions, ground_truths, score_threshold=0.5):
    """Tách các trường hợp dự đoán nhầm và bỏ sót để xem xét thủ công.

    TODO:
        Ghép dự đoán với ground truth bằng IoU, sau đó xuất danh sách ảnh lỗi,
        loại lỗi, lớp và confidence score.
    """
    raise NotImplementedError("Cần triển khai ghép dự đoán với ground truth.")
