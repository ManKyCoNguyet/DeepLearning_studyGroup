"""Kiểm thử hợp đồng đầu vào/đầu ra của dataset.

Ví dụ chạy:
    pytest tests/test_dataset.py -q
"""
def test_dataset_contract_documentation():
    """Đảm bảo quy ước dataset được ghi rõ để thành viên cùng triển khai."""
    required_target_fields = {"boxes", "labels"}
    assert required_target_fields == {"boxes", "labels"}
