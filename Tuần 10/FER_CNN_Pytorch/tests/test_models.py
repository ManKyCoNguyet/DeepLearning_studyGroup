"""Unit test cho output contract của bốn kiến trúc."""
import torch
from src.models import build_model

def test_all_models_output_shape():
    x = torch.randn(2, 1, 48, 48)
    for name in ["small", "medium", "medium01", "large"]:
        model = build_model(name, 7)
        assert model(x).shape == (2, 7)

def test_smallcnn_output_shape():
    """Kiểm tra SmallCNN trả về đúng 7 logits cho mỗi ảnh."""
    model = build_model("small", num_classes=7)
    model.eval()

    x = torch.randn(2, 1, 48, 48)

    with torch.no_grad():
        output = model(x)

    assert output.shape == (2, 7)


def test_smallcnn_multiple_batch_sizes():
    """Kiểm tra SmallCNN hoạt động với nhiều batch size."""
    model = build_model("small", num_classes=7)
    model.eval()

    for batch_size in [1, 2, 8, 16]:
        x = torch.randn(batch_size, 1, 48, 48)

        with torch.no_grad():
            output = model(x)

        assert output.shape == (batch_size, 7)


def test_smallcnn_cpu_forward():
    """Kiểm tra SmallCNN chạy được trên CPU."""
    model = build_model("small", num_classes=7)
    model.eval()

    x = torch.randn(2, 1, 48, 48)

    with torch.no_grad():
        output = model(x)

    assert output.device.type == "cpu"
    assert output.shape == (2, 7)


def test_smallcnn_cross_entropy_backward():
    """Kiểm tra SmallCNN tương thích CrossEntropyLoss và backpropagation."""
    model = build_model("small", num_classes=7)
    model.train()

    x = torch.randn(4, 1, 48, 48)
    labels = torch.randint(0, 7, (4,))

    criterion = torch.nn.CrossEntropyLoss()

    output = model(x)
    loss = criterion(output, labels)

    loss.backward()

    assert output.shape == (4, 7)
    assert loss.ndim == 0
    assert all(
        p.grad is not None
        for p in model.parameters()
        if p.requires_grad
    )

def test_mediumcnn_output_shape():
        """Kiểm tra MediumCNN trả về đúng 7 logits."""
        model = build_model("medium", num_classes=7)
        model.eval()

        x = torch.randn(2, 1, 48, 48)

        with torch.no_grad():
            output = model(x)

        assert output.shape == (2, 7)


def test_mediumcnn_multiple_batch_sizes():
    """Kiểm tra MediumCNN với nhiều batch size."""
    model = build_model("medium", num_classes=7)
    model.eval()

    for batch_size in [1, 2, 8, 16]:
        x = torch.randn(batch_size, 1, 48, 48)

        with torch.no_grad():
            output = model(x)

        assert output.shape == (batch_size, 7)


def test_mediumcnn_cpu_forward():
    """Kiểm tra MediumCNN chạy được trên CPU."""
    model = build_model("medium", num_classes=7)
    model.eval()

    x = torch.randn(2, 1, 48, 48)

    with torch.no_grad():
        output = model(x)

    assert output.device.type == "cpu"
    assert output.shape == (2, 7)


def test_mediumcnn_cross_entropy_backward():
    """Kiểm tra MediumCNN tương thích CrossEntropyLoss."""
    model = build_model("medium", num_classes=7)
    model.train()

    x = torch.randn(4, 1, 48, 48)
    labels = torch.randint(0, 7, (4,))

    criterion = torch.nn.CrossEntropyLoss()

    output = model(x)
    loss = criterion(output, labels)

    loss.backward()

    assert output.shape == (4, 7)
    assert torch.isfinite(loss)
    assert all(
        p.grad is not None
        for p in model.parameters()
        if p.requires_grad
    )    