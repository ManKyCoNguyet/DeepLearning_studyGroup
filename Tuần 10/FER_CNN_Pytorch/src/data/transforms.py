"""Các tiện ích transform; augmentation giữ ở mức nhẹ cho ảnh khuôn mặt."""
import torch

def normalize_image(image):
    """Chuẩn hóa tensor ảnh [0,1] về khoảng [-1,1]."""
    return (image - 0.5) / 0.5

def random_horizontal_flip(image, probability=0.5):
    """Lật ngang ngẫu nhiên một ảnh tensor CHW."""
    if torch.rand(()) < probability:
        return torch.flip(image, dims=[2])
    return image
