"""Các block CNN dùng chung."""
import torch.nn as nn

def conv_block(in_channels, out_channels, num_convs=2, dropout=0.2):
    """Tạo block gồm Conv2d-BN-ReLU lặp lại, MaxPool và Dropout."""
    layers = []
    for i in range(num_convs):
        layers += [
            nn.Conv2d(in_channels if i == 0 else out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
    layers += [nn.MaxPool2d(2), nn.Dropout2d(dropout)]
    return nn.Sequential(*layers)

def count_parameters(model):
    """Đếm số tham số có thể học."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def architecture_summary(model):
    """Trả về mô tả module và số tham số để lưu vào model card."""
    return f"{model.__class__.__name__}\\n{model}\\nTrainable parameters: {count_parameters(model):,}"
