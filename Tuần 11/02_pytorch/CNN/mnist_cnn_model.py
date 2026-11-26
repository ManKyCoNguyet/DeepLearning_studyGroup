"""PyTorch conversion of the original Keras CNN MNIST notebook."""
import torch
from torch import nn


class MNISTCNN(nn.Module):
    """CNN preserving the original Keras layer sequence and parameters."""
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 64, kernel_size=3, padding=1)
        self.pool1 = nn.MaxPool2d(2)
        self.conv_dropout1 = nn.Dropout(0.2)


        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.pool2 = nn.MaxPool2d(2)
        self.conv_dropout2 = nn.Dropout(0.2)


        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.pool3 = nn.MaxPool2d(2)
        self.conv_dropout3 = nn.Dropout(0.2)

        # 28 -> 14 -> 7 -> 3 spatial dimensions (MaxPool floor behavior)
        self.flatten = nn.Flatten(start_dim=1)
        self.fc1 = nn.Linear(256 * 3 * 3, 512)
        self.fc_dropout1 = nn.Dropout(0.2)
        self.fc2 = nn.Linear(512, 512)
        self.fc_dropout2 = nn.Dropout(0.2)
        self.fc3 = nn.Linear(512, num_classes)  # logits; CrossEntropyLoss includes softmax

    def forward_features(self, x):
        x = self.conv1(x).relu()
        x = self.pool1(x)
        x = self.conv_dropout1(x)
        x = self.conv2(x).relu()
        x = self.pool2(x)
        x = self.conv_dropout2(x)
        x = self.conv3(x).relu()
        x = self.pool3(x)
        x = self.conv_dropout3(x)
        return x

    def forward(self, x):
        x = self.forward_features(x)
        x = self.flatten(x)
        x = self.fc1(x).relu()
        x = self.fc_dropout1(x)
        x = self.fc2(x).relu()
        x = self.fc_dropout2(x)
        return self.fc3(x)

    def extract_fc2_features(self, x):
        """Features after fc2 activation (dropout is not applied for extraction)."""
        x = self.forward_features(x)
        x = self.flatten(x)
        x = self.fc1(x).relu()
        x = self.fc2(x).relu()
        return x
    def extract_pool3_features(self, x, global_average=True):
        """pool3 features; optionally apply GlobalAveragePooling2D equivalent."""
        x = self.forward_features(x)
        if global_average:
            return x.mean(dim=(2, 3))
        return x
