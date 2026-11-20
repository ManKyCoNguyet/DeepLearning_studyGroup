"""Các hàm dùng chung cho 4 model CNN (TV3 - task C01).

Gồm:
    - conv_block():            tạo 1 block tích chập dùng chung cho Small/Medium/Medium01/Large
    - count_parameters():      đếm số tham số của model
    - count_conv_layers():     đếm số lớp Conv2d trong model
    - get_feature_map_shapes(): kích thước feature map sau từng block
    - architecture_summary():  chuỗi mô tả model để ghi vào model card
"""
import torch
import torch.nn as nn


def conv_block(in_channels, out_channels, num_convs=2, dropout=0.2):
    """Tạo một block CNN.

    Cấu trúc:
        (Conv2d 3x3 -> BatchNorm2d -> ReLU) x num_convs
        -> MaxPool2d 2x2
        -> Dropout2d

    Tham số:
        in_channels:  số kênh đầu vào của block (ảnh xám thì = 1)
        out_channels: số kênh đầu ra (số bộ lọc của mỗi conv trong block)
        num_convs:    số lớp conv trong block
        dropout:      tỉ lệ dropout cuối block

    Ghi chú:
        - Conv dùng padding=1 nên giữ nguyên chiều cao, chiều rộng.
        - MaxPool 2x2 chia đôi kích thước: 48 -> 24 -> 12 -> 6 -> 3.
        - Conv để bias=False vì BatchNorm ngay sau đã có tham số dịch (beta).
    """
    # Kiểm tra tham số đầu vào
    if num_convs < 1:
        raise ValueError("num_convs phải lớn hơn hoặc bằng 1")
    if dropout < 0 or dropout >= 1:
        raise ValueError("dropout phải nằm trong khoảng [0, 1)")

    layers = []
    for i in range(num_convs):
        # Conv đầu tiên nhận in_channels, các conv sau nhận out_channels
        if i == 0:
            c_in = in_channels
        else:
            c_in = out_channels

        layers.append(nn.Conv2d(c_in, out_channels, kernel_size=3, padding=1, bias=False))
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))

    # Giảm kích thước và chống overfit ở cuối block
    layers.append(nn.MaxPool2d(kernel_size=2))
    layers.append(nn.Dropout2d(dropout))

    return nn.Sequential(*layers)


def count_parameters(model, trainable_only=True):
    """Đếm số tham số của model.

    trainable_only=True: chỉ đếm tham số có requires_grad=True (mặc định).
    """
    total = 0
    for p in model.parameters():
        if trainable_only and not p.requires_grad:
            continue
        total += p.numel()
    return total


def count_conv_layers(model):
    """Đếm số lớp Conv2d trong model."""
    count = 0
    for layer in model.modules():
        if isinstance(layer, nn.Conv2d):
            count += 1
    return count


def get_feature_map_shapes(model, image_size=48):
    """Cho 1 ảnh giả đi qua từng block trong model.features
    và trả về list kích thước (C, H, W) sau mỗi block.
    """
    # Lưu lại trạng thái train/eval để trả về như cũ sau khi chạy
    was_training = model.training
    model.eval()

    shapes = []
    x = torch.zeros(1, 1, image_size, image_size)
    with torch.no_grad():
        for block in model.features:
            x = block(x)
            shapes.append(tuple(x.shape[1:]))

    if was_training:
        model.train()
    return shapes


def architecture_summary(model):
    """Trả về chuỗi mô tả model: tên, các layer, feature map sau mỗi block và số tham số."""
    text = "Model: " + model.__class__.__name__ + "\n"
    text += str(model) + "\n"

    text += "Feature maps (C, H, W):\n"
    shapes = get_feature_map_shapes(model)
    for i, shape in enumerate(shapes):
        text += f"  Block {i + 1} output: {shape}\n"

    text += f"Number of Conv2d layers: {count_conv_layers(model)}\n"
    text += f"Trainable parameters: {count_parameters(model):,}"
    return text
