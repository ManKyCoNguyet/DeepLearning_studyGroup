"""Ứng dụng demo Gradio ở mức khung.

Ví dụ chạy sau khi hoàn thiện adapter:
    python demo/app.py

Gradio là giao diện demo tùy chọn; không phải điều kiện bắt buộc để hoàn thành
phần huấn luyện và đánh giá mô hình.
"""
def main() -> None:
    """Khởi chạy giao diện sau khi kết nối hàm nạp mô hình và dự đoán."""
    try:
        import gradio as gr
    except ImportError as exc:
        raise RuntimeError("Cài gradio nếu nhóm quyết định triển khai demo.") from exc

    def predict_image(image):
        """Nhận ảnh và trả kết quả dự đoán; cần kết nối model adapter."""
        return {"trạng_thái": "TODO: kết nối mô hình đã chọn"}

    interface = gr.Interface(
        fn=predict_image,
        inputs=gr.Image(type="pil", label="Ảnh đầu vào"),
        outputs=gr.JSON(label="Kết quả dự đoán"),
        title="Demo phát hiện người bơi và tình huống đuối nước",
    )
    interface.launch()

if __name__ == "__main__":
    main()
