"""Medium_01 CNN: tăng số convolution trong từng block theo demo_report.pdf."""
import torch.nn as nn
from .common import conv_block

class Medium01CNN(nn.Module):
    def __init__(self, num_classes=7):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(1, 64, 3),
            conv_block(64, 128, 4),
            conv_block(128, 256, 4),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(256 * 6 * 6, 1024),
            nn.ReLU(inplace=True), nn.Dropout(0.5),
            nn.Linear(1024, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))
