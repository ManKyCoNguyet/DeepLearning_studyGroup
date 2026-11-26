"""Prediction and feature-extraction functions for D03 MNIST CNN."""
import torch
from mnist_cnn_model import MNISTCNN



def load_model(checkpoint_path, device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = MNISTCNN(**checkpoint.get("model_config", {})).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, device



@torch.no_grad()
def predict(model, image, device):
    """Accept image shapes (28,28), (1,28,28), or NCHW and return class/probability."""
    image = torch.as_tensor(image, dtype=torch.float32)
    if image.ndim == 2:
        image = image.unsqueeze(0).unsqueeze(0)
    elif image.ndim == 3:
        image = image.unsqueeze(0)
    image = image.to(device)
    probabilities = torch.softmax(model(image), dim=1)
    return probabilities.argmax(dim=1), probabilities
