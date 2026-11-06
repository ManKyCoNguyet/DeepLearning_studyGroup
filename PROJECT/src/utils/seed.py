"""Thiết lập seed để tăng khả năng tái lập thực nghiệm.

Ví dụ:
    set_seed(42)

Seed giúp giảm khác biệt do yếu tố ngẫu nhiên; không bảo đảm kết quả giống
tuyệt đối giữa các phần cứng hoặc phiên bản thư viện khác nhau.
"""
import random
import numpy as np
import torch

def set_seed(seed: int) -> None:
    """Đặt seed cho Python, NumPy và PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
