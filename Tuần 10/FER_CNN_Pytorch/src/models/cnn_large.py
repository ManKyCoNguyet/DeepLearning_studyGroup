"""Large CNN: bốn block tích chập, dùng để khảo sát năng lực mô hình."""
import torch.nn as nn
from .common import conv_block

class LargeCNN(nn.Module):
    def __init__(self, num_classes=7):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(1, 64, 4),
            conv_block(64, 128, 4),
            conv_block(128, 256, 4),
            conv_block(256, 512, 4),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(512 * 3 * 3, 2048),
            nn.ReLU(inplace=True), nn.Dropout(0.5),
            nn.Linear(2048, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))
