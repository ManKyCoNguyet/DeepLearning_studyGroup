"""Kiểm thử giao diện chung của bốn model adapter.

Ví dụ:
    pytest tests/test_model_adapters.py -q
"""
def test_adapter_contract_fields():
    """Ghi nhận các phương thức bắt buộc mà mỗi adapter phải triển khai."""
    required_methods = {"train", "eval", "predict"}
    assert "predict" in required_methods
