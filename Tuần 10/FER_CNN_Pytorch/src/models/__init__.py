from .cnn_small import SmallCNN
from .cnn_medium import MediumCNN
from .cnn_medium01 import Medium01CNN
from .cnn_large import LargeCNN

def build_model(name, num_classes=7):
    """Factory khởi tạo mô hình theo tên cấu hình."""
    models = {
        "small": SmallCNN,
        "medium": MediumCNN,
        "medium01": Medium01CNN,
        "large": LargeCNN,
    }
    if name not in models:
        raise ValueError(f"Model không được hỗ trợ: {name}")
    return models[name](num_classes=num_classes)
