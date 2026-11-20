"""LargeCNN (TV3 - task C03).

Mô hình lớn nhất trong 4 model, dùng để khảo sát khi mạng sâu và nhiều tham số
thì có hiệu quả trên ảnh nhỏ 48x48 hay không:
    Block 1: 4 conv, 64 channels
    Block 2: 4 conv, 128 channels
    Block 3: 4 conv, 256 channels
    Block 4: 4 conv, 512 channels
Mỗi block kết thúc bằng MaxPool 2x2 và Dropout2d(0.2) (xem conv_block trong common.py).

Kích thước feature map: 48x48 -> 24x24 -> 12x12 -> 6x6 -> 3x3

Chạy thử:  python -m src.models.cnn_large
"""
import torch
import torch.nn as nn
from .common import conv_block, architecture_summary


class LargeCNN(nn.Module):
    def __init__(self, num_classes=7):
        super().__init__()
        self.num_classes = num_classes

        # Cấu hình từng block: (số kênh vào, số kênh ra, số conv)
        block1 = conv_block(1, 64, num_convs=4)     # (1, 48, 48)   -> (64, 24, 24)
        block2 = conv_block(64, 128, num_convs=4)   # (64, 24, 24)  -> (128, 12, 12)
        block3 = conv_block(128, 256, num_convs=4)  # (128, 12, 12) -> (256, 6, 6)
        block4 = conv_block(256, 512, num_convs=4)  # (256, 6, 6)   -> (512, 3, 3)

        # Phần trích xuất đặc trưng: 4 block tích chập
        self.features = nn.Sequential(block1, block2, block3, block4)

        # Kích thước sau khi flatten: 512 kênh x 3 x 3
        flatten_size = 512 * 3 * 3  # = 4608

        # Phần phân loại: Flatten -> FC 2048 -> FC num_classes
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flatten_size, 2048),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(2048, num_classes),  # trả về logits, không dùng softmax
        )

    def forward(self, x):
        # x: [B, 1, 48, 48]
        x = self.features(x)    # -> [B, 512, 3, 3]
        x = self.classifier(x)  # -> [B, num_classes]
        return x

    def get_last_conv_layer(self):
        """Trả về lớp Conv2d cuối cùng (dùng khi trực quan hóa filter)."""
        last_conv = None
        for layer in self.features.modules():
            if isinstance(layer, nn.Conv2d):
                last_conv = layer
        return last_conv


if __name__ == "__main__":
    # Kiểm tra nhanh model: in kiến trúc và chạy thử 1 batch giả
    model = LargeCNN(num_classes=7)
    print(architecture_summary(model))

    x = torch.randn(2, 1, 48, 48)
    y = model(x)
    print("Input shape :", tuple(x.shape))
    print("Output shape:", tuple(y.shape))
