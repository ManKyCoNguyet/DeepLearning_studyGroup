"""Smoke test cho training engine (M02/M04): seed, device, DataLoader, train_one_run,
checkpoint, early stopping và tích hợp train -> evaluate. Chạy CPU, mỗi test vài giây.
"""

import inspect
import math
import os
import random

import numpy as np
import pytest
import torch
from torch import nn

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.evaluation.metrics import evaluate
from src.evaluation.predict import load_model_from_checkpoint, predict
from src.models.mlp import MLP
from src.training.engine import (
    EarlyStopping,
    evaluate_loss,
    get_device,
    set_seed,
    train_one_epoch,
)
from src.training.train import (
    HISTORY_FIELDS,
    make_dataloader,
    save_history,
    summarize_history,
    train_one_run,
)

CPU = torch.device("cpu")


def _loaders(d, batch_size=32, seed=0):
    return (
        make_dataloader(d["x_train"], d["y_train"], batch_size, shuffle=True, seed=seed),
        make_dataloader(d["x_val"], d["y_val"], 100),
    )


def _run(d, seed=0, **cfg):
    set_seed(seed)
    model = MLP(hidden_dims=(16, 16), activation="tanh")
    tl, vl = _loaders(d, seed=seed)
    return train_one_run(model, tl, vl, {"epochs": 25, "lr": 1e-2, **cfg}, CPU)


# ---------- seed / device ----------
def test_set_seed_makes_all_generators_repeat():
    def draw():
        return random.random(), float(np.random.rand()), float(torch.rand(1))

    set_seed(123)
    a = draw()
    set_seed(123)
    assert a == draw()


def test_get_device_defaults_to_cpu_and_never_requires_gpu():
    assert get_device() == CPU and get_device("cpu") == CPU
    assert get_device("cuda").type in ("cpu", "cuda")      # không có GPU thì tự về CPU
    assert get_device("auto").type in ("cpu", "cuda")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="không có GPU (tùy chọn)")
def test_training_runs_on_gpu_when_available(toy_split):
    tl, vl = _loaders(toy_split)
    model, hist = train_one_run(MLP(), tl, vl, {"epochs": 2}, get_device("cuda"))
    assert len(hist) == 2 and next(model.parameters()).device.type == "cuda"


# ---------- DataLoader ----------
def test_make_dataloader_shapes_dtype_and_seeded_shuffle(toy_split):
    x, y = toy_split["x_train"], toy_split["y_train"]
    xb, yb = next(iter(make_dataloader(x, y, 16)))
    assert xb.shape == (16, 2) and yb.shape == (16, 1)               # y (N,) -> (N,1)
    assert xb.dtype == yb.dtype == torch.float32

    def order(seed):
        return [b[0][0, 0].item() for b in make_dataloader(x, y, 16, True, seed)]

    assert order(5) == order(5) and order(5) != order(6)
    with pytest.raises(ValueError):
        make_dataloader(x, y[:-1])


# ---------- engine ----------
def test_train_one_epoch_trains_and_evaluate_loss_does_not(toy_split):
    tl, vl = _loaders(toy_split)
    model, loss_fn = MLP(hidden_dims=(8,)), nn.MSELoss()
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)

    before = [p.clone() for p in model.parameters()]
    train_one_epoch(model, tl, loss_fn, opt, CPU)
    assert model.training and any(not torch.equal(b, p) for b, p in zip(before, model.parameters()))

    for p in model.parameters():
        p.grad = None
    snap = [p.clone() for p in model.parameters()]
    evaluate_loss(model, vl, loss_fn, CPU)
    assert not model.training                                         # eval mode
    assert all(torch.equal(s, p) for s, p in zip(snap, model.parameters()))  # không đổi tham số
    assert all(p.grad is None for p in model.parameters())            # không tính gradient


def test_early_stopping_logic():
    es = EarlyStopping(patience=2, min_delta=0.0)
    assert es.step(1.0) and not es.should_stop
    assert not es.step(1.0) and not es.should_stop
    assert not es.step(2.0) and es.should_stop
    assert not EarlyStopping(patience=None).should_stop


# ---------- train_one_run ----------
def test_loss_decreases_and_history_schema(toy_split):
    model, hist = _run(toy_split)
    assert len(hist) == 25 and set(hist[0]) == set(HISTORY_FIELDS)
    assert [h["epoch"] for h in hist] == list(range(1, 26))
    assert hist[-1]["val_loss"] < 0.1 * hist[0]["val_loss"]
    assert all(h["duration"] > 0 and math.isfinite(h["train_loss"]) for h in hist)
    assert not model.training


def test_returned_model_is_best_epoch_not_last(toy_split):
    """Val có nhãn đảo dấu: val loss tăng dần khi model học train -> epoch tốt nhất sớm hơn epoch cuối."""
    d = toy_split
    set_seed(0)
    tl = make_dataloader(d["x_train"], d["y_train"], 32, shuffle=True, seed=0)
    vl = make_dataloader(d["x_val"], -d["y_val"], 100)
    model, hist = train_one_run(MLP(hidden_dims=(16, 16), activation="tanh"), tl, vl, {"epochs": 25, "lr": 1e-2}, CPU)

    best = summarize_history(hist)
    assert best["best_epoch"] < len(hist)                         # điều kiện để test có ý nghĩa
    assert hist[best["best_epoch"] - 1]["is_best"]
    assert hist[-1]["val_loss"] > best["best_val_mse"]
    # model trả về là bản tốt nhất, không phải bản epoch cuối
    assert evaluate_loss(model, vl, nn.MSELoss(), CPU) == pytest.approx(best["best_val_mse"], rel=1e-5)


def test_checkpoint_saved_at_best_val_and_reloadable(toy_split, tmp_path):
    ck = str(tmp_path / "nested" / "best.pt")
    model, hist = _run(toy_split, checkpoint_path=ck)
    ckpt = torch.load(ck)
    best = summarize_history(hist)
    assert ckpt["epoch"] == best["best_epoch"] and ckpt["val_loss"] == pytest.approx(best["best_val_mse"])
    reloaded = load_model_from_checkpoint(ck)
    x = toy_split["x_test"]
    assert np.allclose(predict(model, x), predict(reloaded, x), atol=1e-6)


def test_no_checkpoint_file_when_path_is_none(toy_split, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _run(toy_split, epochs=2)
    assert os.listdir(tmp_path) == []


def test_early_stopping_stops_before_max_epochs(toy_split):
    # min_delta=1.0: sau epoch 1 không còn cải thiện đủ lớn -> dừng ở epoch 1 + patience
    _, hist = _run(toy_split, epochs=50, patience=3, min_delta=1.0)
    assert len(hist) == 4


def test_same_seed_gives_identical_history(toy_split):
    a = [h["val_loss"] for h in _run(toy_split, seed=7, epochs=8)[1]]
    b = [h["val_loss"] for h in _run(toy_split, seed=7, epochs=8)[1]]
    assert a == b


def test_sgd_works_and_bad_arguments_are_rejected(toy_split):
    _run(toy_split, optimizer="sgd", lr=0.05, epochs=3)
    with pytest.raises(ValueError):
        _run(toy_split, optimizer="rmsprop", epochs=1)
    with pytest.raises(ValueError):
        _run(toy_split, epochs=0)


def test_diverging_run_does_not_crash(toy_split):
    _, hist = _run(toy_split, optimizer="sgd", lr=1e6, epochs=5)
    assert 1 <= len(hist) <= 5
    summarize_history(hist)  # xử lý được cả khi không có epoch hợp lệ


def test_training_never_receives_test_data():
    params = inspect.signature(train_one_run).parameters
    assert not any("test" in name for name in params)


def test_save_history_csv(toy_split, tmp_path):
    _, hist = _run(toy_split, epochs=3)
    path = str(tmp_path / "logs" / "h.csv")
    save_history(hist, path)
    lines = open(path).read().splitlines()
    assert lines[0] == ",".join(HISTORY_FIELDS) and len(lines) == 4


# ---------- tích hợp train -> evaluate ----------
def test_end_to_end_beats_constant_baseline_on_test(toy_split):
    model, _ = _run(toy_split)
    d = toy_split
    metrics = evaluate(model, make_dataloader(d["x_test"], d["y_test"], 40))
    assert set(metrics) == {"mse", "mae", "rmse"}
    baseline_mse = float(np.var(d["y_test"]))                         # luôn đoán trung bình
    assert metrics["mse"] < 0.2 * baseline_mse
    assert metrics["rmse"] == pytest.approx(math.sqrt(metrics["mse"]))
