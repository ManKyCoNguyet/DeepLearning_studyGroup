"""Model factory (TV3 - task C01).

Các script train.py, evaluate.py, visualize_filters.py gọi build_model(name)
để tạo model theo tên trong config, không cần import từng class riêng.
"""
from .cnn_small import SmallCNN
from .cnn_medium import MediumCNN
from .cnn_medium01 import Medium01CNN
from .cnn_large import LargeCNN

# Tên model dùng trong config và tham số --model (theo docs/CONTRACT.md mục 3)
MODELS = {
    "small": SmallCNN,
    "medium": MediumCNN,
    "medium01": Medium01CNN,
    "large": LargeCNN,
}


def list_models():
    """Trả về danh sách tên model hợp lệ."""
    return list(MODELS.keys())


def build_model(name, num_classes=7):
    """Tạo model theo tên.

    Tham số:
        name:        một trong "small", "medium", "medium01", "large"
        num_classes: số lớp đầu ra (FER2013 có 7 lớp)

    Trả về:
        model nn.Module nhận input [B, 1, 48, 48] và trả về logits [B, num_classes]
    """
    # Kiểm tra tên model
    if not isinstance(name, str):
        raise TypeError(f"Tên model phải là chuỗi, nhận được: {type(name)}")
    name = name.strip().lower()
    if name not in MODELS:
        raise ValueError(f"Model không được hỗ trợ: {name}. Chọn một trong {list_models()}")

    # Kiểm tra số lớp
    if num_classes < 1:
        raise ValueError("num_classes phải lớn hơn 0")

    model_class = MODELS[name]
    model = model_class(num_classes=num_classes)
    return model
