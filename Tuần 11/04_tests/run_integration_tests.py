"""C10 - Tích hợp và kiểm thử code chuyển đổi Keras -> PyTorch (C01-C09).

Mỗi module được kiểm tra ở mức tối thiểu theo sheet PHÂN CÔNG / 04_tests/README.md:
  đường dẫn & dữ liệu -> import -> đọc 1 batch -> forward & shape -> loss/backward/step
  -> train/evaluate ngắn (vài batch) -> predict / lưu - nạp checkpoint (nếu module có).
Code được kiểm thử là code của từng thành viên:
  - module dạng .py: import trực tiếp;
  - module dạng notebook: nạp class/hàm bằng nb_loader.load_notebook_defs (không chạy cell train đầy đủ).
Dữ liệu dùng bản thật trong 03_data khi có; chỗ nào phải dùng dữ liệu giả lập thì ghi rõ trong kết quả.

Chạy (từ thư mục Tuần 11):
  python 03_data/prepare_data.py            # một lần, giải nén dữ liệu SegNet/Object Detection
  python 04_tests/run_integration_tests.py  # toàn bộ
  python 04_tests/run_integration_tests.py C03 C08
Kết quả: 04_tests/KET_QUA_KIEM_THU.md và log từng module 04_tests/<thư mục>/<mã>_integration.log
"""
import argparse
import contextlib
import datetime as dt
import importlib
import io
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import traceback
from itertools import islice
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parent
PT = ROOT / "02_pytorch"
DATA = ROOT / "03_data"
WORK = TESTS / "_work"
MNIST_DIR = DATA / "mnist"
SEG_ROOT = DATA / "depth_hand" / "data" / "segnet"
CAR_ROOT = DATA / "car_data" / "data" / "obj_detection"
TEST_JPG = DATA / "car_data" / "test.jpg"
sys.path.insert(0, str(TESTS))
from nb_loader import load_notebook_defs  # noqa: E402

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# Trong file .ipynb (JSON) mỗi dòng code là một chuỗi bắt đầu bằng dấu ".
FORBIDDEN = re.compile(r'(^|\n|")\s*(import|from)\s+(keras|tensorflow|tf_keras)\b')


# ----------------------------------------------------------------------------- khung ghi kết quả
class Abort(Exception):
    pass


class Recorder:
    """Ghi từng bước kiểm thử: PASS / FAIL / MISSING (thiếu chức năng) / NOTE."""

    def __init__(self):
        self.items = []

    def log(self, msg):
        print(msg, flush=True)

    def add(self, kind, name, detail=""):
        self.items.append((kind, name, detail))
        line = f"  [{kind}] {name}" + (f": {detail}" if detail else "")
        self.log(line)
        sys.__stdout__.write(line + "\n")  # luôn hiện trên console, kể cả khi stdout đang được ghi vào log
        sys.__stdout__.flush()

    @contextlib.contextmanager
    def step(self, name):
        """Bước bắt buộc: lỗi -> FAIL và dừng module (các bước sau phụ thuộc bước này)."""
        box = {"detail": ""}
        try:
            yield box
        except Exception as e:
            self.add("FAIL", name, f"{type(e).__name__}: {e}")
            self.log(traceback.format_exc())
            raise Abort() from e
        self.add("PASS", name, box["detail"])

    def status(self):
        kinds = {k for k, _, _ in self.items}
        if "FAIL" in kinds:
            return "LỖI"
        if "MISSING" in kinds:
            return "ĐẠT MỘT PHẦN"
        if any(k == "NOTE" and "giả lập" in d for k, _, d in self.items):
            return "ĐẠT (dữ liệu giả lập)"
        return "ĐẠT"


def shape(t):
    return tuple(t.shape)


def nparams(model):
    return sum(p.numel() for p in model.parameters())


def one_train_step(model, x, y, loss_fn, lr=1e-3):
    """forward + loss + backward + optimizer.step trên 1 batch; kiểm tra gradient và trọng số thay đổi."""
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    before = [p.detach().clone() for p in model.parameters()]
    opt.zero_grad()
    loss = loss_fn(model(x), y)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None for g in grads), "có tham số không nhận gradient"
    assert torch.isfinite(loss), f"loss không hữu hạn: {loss.item()}"
    opt.step()
    changed = sum(not torch.equal(b, p.detach()) for b, p in zip(before, model.parameters()))
    assert changed > 0, "optimizer.step không cập nhật tham số nào"
    return loss.item(), changed, len(before)


def subset_loader(ds, n, batch, shuffle=False):
    return DataLoader(Subset(ds, range(min(n, len(ds)))), batch_size=batch, shuffle=shuffle, num_workers=0)


def import_fresh(folder, names):
    d = str(PT / folder)
    if d not in sys.path:
        sys.path.insert(0, d)
    return [importlib.reload(importlib.import_module(n)) if n in sys.modules else importlib.import_module(n)
            for n in names]


# ----------------------------------------------------------------------------- C01, C02 (TV1, .py có --smoke)
def run_script_smoke(rec, script):
    with rec.step(f"chạy `python {script} --smoke`") as s:
        env = dict(os.environ, PYTHONIOENCODING="utf-8", MPLBACKEND="Agg")
        r = subprocess.run([sys.executable, script, "--smoke"], cwd=PT / "MLP", env=env, capture_output=True,
                           text=True, encoding="utf-8", errors="replace", timeout=900)
        rec.log(r.stdout + r.stderr)
        assert r.returncode == 0, f"exit code {r.returncode}"
        key = [l for l in r.stdout.splitlines() if "forward check" in l or "Test accuracy" in l or "MSE" in l]
        s["detail"] = "; ".join(k.strip() for k in key[:3])


def test_c01(rec):
    run_script_smoke(rec, "mnist_mlp.py")


def test_c02(rec):
    run_script_smoke(rec, "function_approximation.py")


# ----------------------------------------------------------------------------- C03 CNN MNIST (TV2, .py)
def test_c03(rec):
    with rec.step("import mnist_cnn_model / _train / _predict") as s:
        m_model, m_train, m_pred = import_fresh("CNN", ["mnist_cnn_model", "mnist_cnn_train", "mnist_cnn_predict"])
    with rec.step("đọc dữ liệu MNIST (get_loaders)") as s:
        m_train.seed_everything(42)
        train_loader, test_loader = m_train.get_loaders(128, str(MNIST_DIR))
        x, y = next(iter(train_loader))
        assert shape(x) == (128, 1, 28, 28) and shape(y) == (128,)
        assert 0.0 <= x.min() and x.max() <= 1.0
        s["detail"] = f"train {len(train_loader.dataset)} / test {len(test_loader.dataset)}, batch x{shape(x)} y{shape(y)}, pixel [{x.min():.0f}, {x.max():.0f}]"
    with rec.step("forward và shape output") as s:
        model = m_model.MNISTCNN().to(DEV)
        out = model(x[:4].to(DEV))
        assert shape(out) == (4, 10)
        s["detail"] = f"(4,1,28,28) -> {shape(out)}, params {nparams(model):,}"
    with rec.step("loss + backward + optimizer.step") as s:
        loss, ch, tot = one_train_step(model, x.to(DEV), y.to(DEV), nn.CrossEntropyLoss(), lr=0.01)
        s["detail"] = f"CrossEntropy={loss:.4f}, {ch}/{tot} tensor tham số được cập nhật"
    with rec.step("train/evaluate ngắn (2048 ảnh train, 1024 ảnh test)") as s:
        crit = nn.CrossEntropyLoss()
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        tl, ta = m_train.train_one_epoch(model, subset_loader(train_loader.dataset, 2048, 128, True), crit, opt, DEV)
        vl, va = m_train.evaluate(model, subset_loader(test_loader.dataset, 1024, 128), crit, DEV)
        assert np.isfinite([tl, vl]).all()
        s["detail"] = f"train loss {tl:.4f} acc {ta:.3f} | test loss {vl:.4f} acc {va:.3f}"
    with rec.step("predict + trích đặc trưng fc2/pool3") as s:
        preds, probs = m_pred.predict(model, x[:12], DEV)  # NCHW như notebook mnist_cnn.ipynb
        assert shape(probs)[1] == 10 and torch.allclose(probs.sum(1), torch.ones(len(probs), device=probs.device))
        model.eval()
        with torch.no_grad():
            f2 = model.extract_fc2_features(x[:3].to(DEV))
            p3 = model.extract_pool3_features(x[:3].to(DEV))
        assert shape(f2) == (3, 512) and shape(p3) == (3, 256)
        s["detail"] = f"probs {shape(probs)} (tổng = 1), fc2 {shape(f2)}, pool3-GAP {shape(p3)}"
    with rec.step("lưu checkpoint + load_model") as s:
        ck = WORK / "mnist_cnn.pth"
        torch.save({"model_state_dict": model.state_dict(), "model_config": {"num_classes": 10}}, ck)
        m2, _ = m_pred.load_model(ck, DEV)
        model.eval()
        with torch.no_grad():
            assert torch.allclose(model(x[:8].to(DEV)), m2(x[:8].to(DEV)), atol=1e-6)
        s["detail"] = "output trước/sau khi nạp lại trùng khớp"


# ----------------------------------------------------------------------------- C04 CNN-LSTM (TV2, .py)
def test_c04(rec):
    with rec.step("import mnist_cnn_lstm_data / _model / _train / _predict"):
        m_data, m_model, m_train, m_pred = import_fresh(
            "CNN_LSTM", ["mnist_cnn_lstm_data", "mnist_cnn_lstm_model", "mnist_cnn_lstm_train", "mnist_cnn_lstm_predict"])
    with rec.step("tạo dataset chuỗi (create_datasets)") as s:
        m_train.set_seed(2018)
        train_ds, test_ds = m_train.create_datasets(str(MNIST_DIR), seed=2018)
        seq, target = train_ds[0]
        n = int(train_ds.lengths[0])
        assert shape(seq) == (8, 1, 28, 28)
        assert 1 <= train_ds.lengths.min() and train_ds.lengths.max() <= 8
        exp = train_ds.labels[train_ds.sequence_indices[0, :n]].sum().item()
        assert target.item() == exp, "target khác tổng nhãn"
        assert torch.count_nonzero(seq[n:]) == 0, "phần đệm sau độ dài chuỗi không bằng 0"
        s["detail"] = (f"train {len(train_ds)} / test {len(test_ds)}, mẫu 0: {n} ảnh, x{shape(seq)}, "
                       f"target {target.item():.0f} = tổng nhãn; độ dài chuỗi 1..8; đệm 0")
    with rec.step("forward CNN -> LSTM và shape output") as s:
        model = m_model.MNISTCNNLSTM().to(DEV)
        loader = subset_loader(train_ds, 1024, 128, True)
        xb, yb = next(iter(loader))
        out = model(xb[:4].to(DEV))
        out_nhwc = model(xb[:4].permute(0, 1, 3, 4, 2).to(DEV))  # dạng (B,T,H,W,C) như Keras
        assert shape(out) == (4, 1) and shape(out_nhwc) == (4, 1)
        s["detail"] = f"{shape(xb[:4])} -> {shape(out)}; nhận cả (B,T,H,W,C); params {nparams(model):,}"
    with rec.step("loss (MAE) + backward + optimizer.step") as s:
        loss, ch, tot = one_train_step(model, xb.to(DEV), yb.view(-1, 1).to(DEV), nn.L1Loss(), lr=0.01)
        s["detail"] = f"L1Loss={loss:.4f}, {ch}/{tot} tensor tham số được cập nhật"
    with rec.step("train/evaluate ngắn (1024 chuỗi train, 512 chuỗi test)") as s:
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        tr = m_train.run_epoch(model, loader, nn.L1Loss(), DEV, opt)
        te = m_train.run_epoch(model, subset_loader(test_ds, 512, 128), nn.L1Loss(), DEV)
        s["detail"] = f"train MAE {tr:.3f} | test MAE {te:.3f}"
    with rec.step("predict + lưu checkpoint + load_model") as s:
        ck = WORK / "mnist_cnn_lstm.pth"
        torch.save({"model_state_dict": model.state_dict()}, ck)
        m2, _ = m_pred.load_model(ck, DEV)
        p1 = m_pred.predict(model, xb[:6], DEV)
        p2 = m_pred.predict(m2, xb[:6], DEV)
        assert shape(p1) == (6,) and torch.allclose(p1, p2, atol=1e-5)
        s["detail"] = f"predict {shape(p1)}; output trước/sau khi nạp lại trùng khớp"


# ----------------------------------------------------------------------------- C05 Gender (TV3, notebook)
GENDER_NB = PT / "CNN" / "gender_cnn.ipynb"
EMO_NB = PT / "CNN" / "emotion_regression.ipynb"
GENDER_FILES = ("64_64_11938_4098_train_x_onehot.npy", "64_64_11938_4098_train_y_onehot.npy",
                "64_64_5968_4098_val_x_onehot.npy", "64_64_5968_4098_val_y_onehot.npy")


def gender_data(rec, n_train=256, n_val=128):
    """Tìm file .npy thật (03_data/gender); không có thì tạo file giả lập đúng tên và định dạng gốc."""
    real = DATA / "gender"
    if all((real / f).exists() for f in GENDER_FILES):
        rec.add("NOTE", "dữ liệu", f"dùng dữ liệu thật trong {real}")
        return [str(real / f) for f in GENDER_FILES], False
    rng = np.random.default_rng(0)
    out = []
    for f, n in zip(GENDER_FILES, (n_train, n_train, n_val, n_val)):
        if "_x_" in f:
            arr = rng.random((n, 64, 64), dtype=np.float32)
        else:
            arr = np.eye(2, dtype=np.float32)[rng.integers(0, 2, n)]
        np.save(WORK / f, arr)
        out.append(str(WORK / f))
    rec.add("NOTE", "dữ liệu",
            "dữ liệu giả lập: không có 4 file .npy gốc (Google Drive của giảng viên, notebook tải bằng Colab auth); "
            f"tạo {n_train}/{n_val} ảnh ngẫu nhiên (N,64,64) + nhãn one-hot (N,2) đúng định dạng gốc")
    return out, True


def test_c05(rec):
    with rec.step("nạp class/hàm từ gender_cnn.ipynb") as s:
        ns, loaded, skipped = load_notebook_defs(GENDER_NB)
        need = ["load_split_from_npy", "build_dataloaders", "PortraitCNN", "train_one_epoch",
                "evaluate_model", "train_and_evaluate", "predict_random_test_image"]
        assert all(n in ns for n in need), f"thiếu {[n for n in need if n not in ns]}"
        s["detail"] = f"bỏ qua import chỉ có trên Colab: {', '.join(skipped)}"
    files, _ = gender_data(rec)
    with rec.step("đọc dữ liệu (build_dataloaders, rot90, one-hot -> class index)") as s:
        tl, vl, ncls = ns["build_dataloaders"](*files, batch_size=32, rot90_k=3, num_workers=0)
        x, y = next(iter(tl))
        raw = np.load(files[0])
        xt, _, _ = ns["load_split_from_npy"](files[0], files[1])
        assert np.allclose(xt[0, 0].numpy(), np.rot90(raw[0], k=3)), "rot90 không khớp code Keras gốc"
        assert shape(x)[1:] == (1, 64, 64) and y.dtype == torch.long and ncls == 2
        s["detail"] = f"batch x{shape(x)} y{shape(y)} {y.dtype}, num_classes={ncls}, rot90(k=3) khớp np.rot90 gốc"
    with rec.step("forward và shape output") as s:
        model = ns["PortraitCNN"](num_classes=2).to(DEV)
        out = model(x[:4].to(DEV))
        assert shape(out) == (4, 2)
        s["detail"] = f"(4,1,64,64) -> {shape(out)}, params {nparams(model):,}"
    with rec.step("loss + backward + optimizer.step") as s:
        loss, ch, tot = one_train_step(model, x.to(DEV), y.to(DEV), nn.CrossEntropyLoss())
        s["detail"] = f"CrossEntropy={loss:.4f}, {ch}/{tot} tensor tham số được cập nhật"
    with rec.step("train_and_evaluate 2 epoch + checkpoint tốt nhất") as s:
        ck = WORK / "checkpoints" / "best_portrait_cnn.pt"
        _, metrics = ns["train_and_evaluate"](tl, vl, num_classes=2, epochs=2, lr=1e-3, checkpoint_path=str(ck))
        assert ck.exists() and {"loss", "accuracy", "f1_macro", "confusion_matrix"} <= set(metrics)
        s["detail"] = f"val acc {metrics['accuracy']:.3f}, F1 {metrics['f1_macro']:.3f}; checkpoint {ck.name} được ghi"
    with rec.step("nạp checkpoint + predict_random_test_image") as s:
        ckpt = torch.load(ck, map_location=DEV)
        m2 = ns["PortraitCNN"](num_classes=ckpt["num_classes"]).to(DEV)
        m2.load_state_dict(ckpt["model_state_dict"])
        r = ns["predict_random_test_image"](m2, np.load(files[2]), np.load(files[3]), DEV)
        assert r["pred_label"] in (0, 1) and 0 <= r["confidence"] <= 1
        s["detail"] = f"{r}"


# ----------------------------------------------------------------------------- C06 Emotion (TV3, notebook)
def emotion_frames(rec, n_train=512, n_val=256):
    import pandas as pd
    try:
        from datasets import load_dataset
        frames = []
        for split, n in (("train", n_train), ("validation", n_val)):
            it = load_dataset("abhilash88/fer2013-enhanced", split=split, streaming=True)
            frames.append(pd.DataFrame(list(islice(it, n))))
        rec.add("NOTE", "dữ liệu", f"dữ liệu thật: {n_train} mẫu train + {n_val} mẫu validation đầu tiên của "
                                   "HuggingFace abhilash88/fer2013-enhanced (nguồn notebook đang dùng), tải dạng streaming")
        return frames
    except Exception as e:
        rng = np.random.default_rng(0)
        mk = lambda n: pd.DataFrame({"pixels": [" ".join(map(str, rng.integers(0, 256, 48 * 48))) for _ in range(n)],
                                     "emotion": rng.integers(0, 7, n)})
        rec.add("NOTE", "dữ liệu", f"dữ liệu giả lập (không tải được HuggingFace: {type(e).__name__})")
        return [mk(n_train), mk(n_val)]


def test_c06(rec):
    with rec.step("nạp class/hàm từ emotion_regression.ipynb") as s:
        ns, loaded, skipped = load_notebook_defs(EMO_NB, overrides={"device": DEV},
                                                 keep_assign={"train_transform", "val_transform", "emotion_labels"})
        need = ["FER2013Dataset", "EmoCNN", "train_one_epoch", "evaluate_emo_cnn", "fit_emo_cnn", "predict_emotion",
                "train_transform", "val_transform"]
        assert all(n in ns for n in need), f"thiếu {[n for n in need if n not in ns]}"
    train_df, val_df = emotion_frames(rec)
    with rec.step("đọc dữ liệu (FER2013Dataset + transform)") as s:
        tr_ds = ns["FER2013Dataset"](train_df, ns["train_transform"])
        va_ds = ns["FER2013Dataset"](val_df, ns["val_transform"])
        tl = DataLoader(tr_ds, batch_size=64, shuffle=True, num_workers=0)
        vl = DataLoader(va_ds, batch_size=64, shuffle=False, num_workers=0)
        x, y = next(iter(tl))
        assert shape(x)[1:] == (1, 48, 48) and x.min() >= -1 and x.max() <= 1 and int(y.max()) < 7
        s["detail"] = f"batch x{shape(x)} y{shape(y)}, pixel [{x.min():.2f}, {x.max():.2f}] (Normalize 0.5/0.5), nhãn 0..6"
    with rec.step("forward và shape output") as s:
        model = ns["EmoCNN"](num_classes=7).to(DEV)
        out = model(x[:4].to(DEV))
        assert shape(out) == (4, 7)
        s["detail"] = f"(4,1,48,48) -> {shape(out)}, params {nparams(model):,}"
    with rec.step("loss + backward + optimizer.step") as s:
        loss, ch, tot = one_train_step(model, x.to(DEV), y.long().to(DEV), nn.CrossEntropyLoss())
        s["detail"] = f"CrossEntropy={loss:.4f}, {ch}/{tot} tensor tham số được cập nhật"
    with rec.step("fit_emo_cnn 2 epoch + checkpoint tốt nhất") as s:
        ck = WORK / "checkpoints" / "best_emo_cnn_48x48.pt"
        model, metrics = ns["fit_emo_cnn"](ns["EmoCNN"](7), tl, vl, num_classes=7, epochs=2, checkpoint_path=str(ck))
        assert ck.exists() and len(metrics["f1_per_class"]) == 7
        s["detail"] = f"val acc {metrics['accuracy']:.3f}, macro F1 {metrics['f1_macro']:.3f}; checkpoint được ghi"
    with rec.step("predict_emotion trên 1 ảnh validation") as s:
        emo, probs = ns["predict_emotion"](va_ds.images[0], model)
        assert emo in ns["emotion_labels"] and probs.shape == (1, 7) and abs(probs.sum() - 1) < 1e-4
        s["detail"] = f"dự đoán '{emo}', xác suất {probs.shape} tổng = 1"


# ----------------------------------------------------------------------------- C07 Training Utilities (TV3)
def nb_text(path):
    import json
    return "\n".join("".join(c["source"]) for c in json.loads(path.read_text(encoding="utf-8"))["cells"]
                     if c["cell_type"] == "code")


def test_c07(rec):
    """Keras gốc (4. Training Utilities): ModelCheckpoint(save_best_only, val_loss), EarlyStopping(val_loss, patience 5),
    ReduceLROnPlateau(val_loss, factor 0.1, patience 5), TensorBoard(log_dir) + ImageDataGenerator (Emotion)."""
    utils_files = [p for p in (PT / "CNN").glob("*") if re.search(r"util|callback", p.name, re.I)]
    rec.add("NOTE", "vị trí code", "không có file tiện ích riêng; tiện ích nằm trong gender_cnn.ipynb và "
                                   "emotion_regression.ipynb" if not utils_files else f"file: {utils_files}")
    src = nb_text(GENDER_NB) + "\n" + nb_text(EMO_NB)
    files, _ = gender_data(rec, 128, 64)
    with rec.step("ModelCheckpoint: lưu checkpoint tốt nhất và nạp lại cho cùng kết quả") as s:
        ns, _, _ = load_notebook_defs(GENDER_NB)
        tl, vl, _ = ns["build_dataloaders"](*files, batch_size=32, num_workers=0)
        ck = WORK / "c07" / "best.pt"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            model, m = ns["train_and_evaluate"](tl, vl, num_classes=2, epochs=3, lr=1e-3, checkpoint_path=str(ck))
        rec.log(buf.getvalue())
        ckpt = torch.load(ck, map_location=DEV)
        m2 = ns["PortraitCNN"](num_classes=2).to(DEV)
        m2.load_state_dict(ckpt["model_state_dict"])
        m_re = ns["evaluate_model"](m2, vl, nn.CrossEntropyLoss(), DEV, 2)
        assert abs(m_re["accuracy"] - ckpt["val_accuracy"]) < 1e-9
        lrs = [float(v) for v in re.findall(r"lr=([0-9.e+-]+)", buf.getvalue())]
        s["detail"] = (f"lưu theo val accuracy (gốc: val_loss), best epoch {ckpt['epoch']}, nạp lại cho cùng "
                       f"val acc {m_re['accuracy']:.3f}; lr qua các epoch {lrs}")
    with rec.step("Scheduler giảm learning rate") as s:
        assert len(lrs) >= 2 and lrs[-1] < lrs[0], "lr không giảm"
        has_plateau = "ReduceLROnPlateau" in src
        s["detail"] = (f"Gender: CosineAnnealingLR, lr {lrs[0]:.2e} -> {lrs[-1]:.2e} (đã chạy); "
                       f"Emotion: {'có ReduceLROnPlateau(mode=max, factor=0.5, patience=3) theo val F1' if has_plateau else 'không có'} "
                       "(gốc: ReduceLROnPlateau theo val_loss, factor 0.1, patience 5)")
    if not re.search(r"early.?stop", src, re.I):
        rec.add("MISSING", "EarlyStopping", "không có trong code PyTorch (gốc: EarlyStopping(monitor='val_loss', patience=5) "
                                             "ở cả 2 notebook Training Utilities)")
    if not re.search(r"SummaryWriter|tensorboard", src, re.I):
        rec.add("MISSING", "TensorBoard", "không có SummaryWriter/TensorBoard (gốc: TensorBoard(log_dir='./logs'))")
    if re.search(r"RandomHorizontalFlip|RandomAffine", src):
        rec.add("NOTE", "Data augmentation", "Emotion dùng transforms RandomHorizontalFlip/Rotation/Affine "
                                             "(tương ứng ImageDataGenerator của notebook gốc)")


# ----------------------------------------------------------------------------- C08 SegNet (TV4, notebook)
SEG_NB = PT / "Segmentation" / "01-segnet-hand-parts-segmentation-pytorch.ipynb"


def test_c08(rec):
    with rec.step("đường dẫn dữ liệu depth_hand") as s:
        assert SEG_ROOT.exists(), f"chưa có {SEG_ROOT} - chạy python 03_data/prepare_data.py"
        s["detail"] = f"{SEG_ROOT.relative_to(ROOT).as_posix()} (notebook gốc trỏ /kaggle/input/..., bộ test thay ROOT)"
    with rec.step("nạp class/hàm từ notebook SegNet") as s:
        ns, loaded, _ = load_notebook_defs(SEG_NB, overrides={"ROOT": SEG_ROOT, "DEVICE": DEV})
        need = ["get_pairs", "encode_mask", "HandDataset", "SegNet", "run_epoch", "atomic_save_checkpoint"]
        assert all(n in ns for n in need), f"thiếu {[n for n in need if n not in ns]}"
    with rec.step("ghép cặp ảnh depth - mask") as s:
        tr_pairs, te_pairs = ns["get_pairs"]("train"), ns["get_pairs"]("test")
        assert len(tr_pairs) == 2450 and len(te_pairs) == 1050
        s["detail"] = f"train {len(tr_pairs)} cặp, test {len(te_pairs)} cặp"
    with rec.step("đọc batch, mã hóa mask") as s:
        tr_ds, te_ds = ns["HandDataset"](tr_pairs), ns["HandDataset"](te_pairs)
        tl = subset_loader(tr_ds, 64, 8, True)
        x, y = next(iter(tl))
        vals = set(torch.unique(y).tolist())
        assert shape(x) == (8, 1, 96, 96) and shape(y) == (8, 96, 96)
        assert vals <= set(range(7)) | {ns["IGNORE_INDEX"]}
        ign = (y == ns["IGNORE_INDEX"]).float().mean().item()
        s["detail"] = f"x{shape(x)} [{x.min():.0f}, {x.max():.0f}], mask{shape(y)} giá trị {sorted(vals)}, pixel bỏ qua {ign:.2%}"
    with rec.step("forward và spatial shape output = mask") as s:
        model = ns["SegNet"](ns["NUM_CLASSES"]).to(DEV)
        out = model(x.to(DEV))
        assert shape(out) == (8, 7, 96, 96) and shape(out)[-2:] == shape(y)[-2:]
        s["detail"] = f"{shape(x)} -> {shape(out)}, params {nparams(model):,}"
    with rec.step("loss + backward + step, train/evaluate ngắn (64 + 64 ảnh) qua run_epoch của notebook") as s:
        ns["model"] = model
        ns["criterion"] = nn.CrossEntropyLoss(ignore_index=ns["IGNORE_INDEX"])
        ns["optimizer"] = torch.optim.Adam(model.parameters(), lr=ns["LEARNING_RATE"])
        loss, ch, tot = one_train_step(model, x.to(DEV), y.to(DEV), ns["criterion"], lr=1e-4)
        trl, tra = ns["run_epoch"](tl, True)
        tel, tea = ns["run_epoch"](subset_loader(te_ds, 64, 8), False)
        s["detail"] = (f"1 bước: loss {loss:.4f}, {ch}/{tot} tensor cập nhật; train loss {trl:.4f} pixel acc {tra:.3f} | "
                       f"test loss {tel:.4f} pixel acc {tea:.3f}")
    with rec.step("atomic_save_checkpoint + nạp lại") as s:
        ck = WORK / "segnet_test.pth"
        ns["atomic_save_checkpoint"]({"model_state_dict": model.state_dict()}, ck)
        m2 = ns["SegNet"](7).to(DEV)
        m2.load_state_dict(torch.load(ck, map_location=DEV)["model_state_dict"])
        model.eval(); m2.eval()
        with torch.no_grad():
            assert torch.allclose(model(x.to(DEV)), m2(x.to(DEV)), atol=1e-5)
        s["detail"] = f"{ck.stat().st_size / 2**20:.0f} MB, output trước/sau khi nạp lại trùng khớp"


# ----------------------------------------------------------------------------- C09 Object Detection (TV4, notebook)
DET_NB = PT / "Object_Detection" / "02-vehicle-detection-cnn-pytorch-training.ipynb"
DET_CKPT = PT / "Object_Detection" / "vehicle_cnn_best.zip"


def test_c09(rec):
    from PIL import Image
    from sklearn.model_selection import train_test_split
    with rec.step("đường dẫn dữ liệu car_data") as s:
        assert (CAR_ROOT / "vehicles").exists() and (CAR_ROOT / "non-vehicles").exists(), \
            f"chưa có {CAR_ROOT} - chạy python 03_data/prepare_data.py"
        s["detail"] = f"{CAR_ROOT.relative_to(ROOT).as_posix()} (notebook gốc trỏ /kaggle/input/..., bộ test thay ROOT)"
    with rec.step("nạp class/hàm từ notebook detection") as s:
        ns, _, _ = load_notebook_defs(DET_NB, overrides={"ROOT": CAR_ROOT, "DEVICE": DEV})
        need = ["VehiclePatchDataset", "VehicleCNN", "run_epoch", "atomic_save_checkpoint"]
        assert all(n in ns for n in need), f"thiếu {[n for n in need if n not in ns]}"
    with rec.step("liệt kê ảnh và chia train/test (theo cell 2 của notebook)") as s:
        exts = ns["EXTS"]
        cars = sorted(p for p in (CAR_ROOT / "vehicles").rglob("*") if p.is_file() and p.suffix.lower() in exts)
        noncars = sorted(p for p in (CAR_ROOT / "non-vehicles").rglob("*") if p.is_file() and p.suffix.lower() in exts)
        labels = np.array([1.0] * len(cars) + [-1.0] * len(noncars), dtype=np.float32)
        trp, tep, ytr, yte = train_test_split(cars + noncars, labels, test_size=ns["TEST_SIZE"],
                                              random_state=ns["SEED"], stratify=labels)
        s["detail"] = f"vehicles {len(cars)}, non-vehicles {len(noncars)}; train {len(trp)} / test {len(tep)}"
    with rec.step("đọc batch, nhãn +1/-1") as s:
        tr_ds, te_ds = ns["VehiclePatchDataset"](trp, ytr), ns["VehiclePatchDataset"](tep, yte)
        tl = subset_loader(tr_ds, 1024, 128, True)
        x, y = next(iter(tl))
        assert shape(x) == (128, 3, 64, 64) and -1 <= x.min() and x.max() <= 1
        assert set(torch.unique(y).tolist()) <= {-1.0, 1.0}
        s["detail"] = f"x{shape(x)} [{x.min():.2f}, {x.max():.2f}] (x/127.5 - 1 như Lambda gốc), y{shape(y)} giá trị {sorted(set(torch.unique(y).tolist()))}"
    with rec.step("forward và shape output") as s:
        model = ns["VehicleCNN"]().to(DEV)
        out = model(x[:4].to(DEV))
        assert shape(out) == (4,) and out.abs().max() <= 1
        s["detail"] = f"(4,3,64,64) -> {shape(out)} trong [-1, 1] (tanh), params {nparams(model):,}"
    with rec.step("loss (MSE) + backward + step, train/evaluate ngắn qua run_epoch của notebook") as s:
        ns["model"] = model
        ns["criterion"] = nn.MSELoss()
        ns["optimizer"] = torch.optim.Adam(model.parameters(), lr=ns["LEARNING_RATE"])
        loss, ch, tot = one_train_step(model, x.to(DEV), y.to(DEV), ns["criterion"])
        with contextlib.redirect_stderr(io.StringIO()):
            trl, tra = ns["run_epoch"](tl, training=True, epoch=1, phase="Train")
            tel, tea = ns["run_epoch"](subset_loader(te_ds, 1024, 128), training=False, phase="Val")
        s["detail"] = f"1 bước: MSE {loss:.4f}; train MSE {trl:.4f} acc {tra:.3f} | test MSE {tel:.4f} acc {tea:.3f} (1024 ảnh mỗi tập)"
    with rec.step("nạp checkpoint bàn giao vehicle_cnn_best.zip, đánh giá trên toàn bộ tập test") as s:
        assert DET_CKPT.exists(), f"không thấy {DET_CKPT.name}"
        ckpt = torch.load(DET_CKPT, map_location=DEV, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        with contextlib.redirect_stderr(io.StringIO()):
            mse, acc = ns["run_epoch"](DataLoader(te_ds, batch_size=256, num_workers=0), training=False, phase="Test")
        s["detail"] = (f"file .zip thực chất là checkpoint torch.save (.pth); epoch {ckpt.get('epoch')}, "
                       f"best_val_loss {ckpt.get('best_val_loss', float('nan')):.5f}; chạy lại trên {len(te_ds)} ảnh test: "
                       f"MSE {mse:.5f}, patch accuracy {acc:.4f}")
    with rec.step("chạy mô hình fully-convolutional trên ảnh lớn test.jpg (heatmap)") as s:
        img = np.asarray(Image.open(TEST_JPG).convert("RGB"), dtype=np.float32) / 127.5 - 1.0
        t = torch.from_numpy(img.transpose(2, 0, 1).copy()).unsqueeze(0).to(DEV)
        model.eval()
        with torch.no_grad():
            hm = model.features(t)[0, 0].cpu().numpy()
        n_hot = int((hm > 0.99).sum())
        s["detail"] = f"ảnh {img.shape[:2]} -> heatmap {hm.shape}, {n_hot} ô > 0.99 (ngưỡng của notebook gốc)"
    rec.add("MISSING", "định vị xe trên test.jpg (heatmap -> vẽ khung)",
            "notebook gốc có get_conv(input_shape=(None,None,3)) + locate() vẽ bounding box; bản PyTorch bàn giao chỉ "
            "có phần huấn luyện bộ phân loại patch, phần định vị nhắc tới 'Notebook 03' nhưng không có trong thư mục")


# ----------------------------------------------------------------------------- điều phối
MODULES = {
    "C01": ("MLP MNIST", "TV1", "MLP", "02_pytorch/MLP/mnist_mlp.py", test_c01),
    "C02": ("MLP Function Approximation", "TV1", "MLP", "02_pytorch/MLP/function_approximation.py", test_c02),
    "C03": ("CNN MNIST", "TV2", "CNN", "02_pytorch/CNN/mnist_cnn_*.py (+ mnist_cnn.ipynb)", test_c03),
    "C04": ("CNN-LSTM MNIST", "TV2", "CNN_LSTM", "02_pytorch/CNN_LSTM/mnist_cnn_lstm_*.py (+ .ipynb)", test_c04),
    "C05": ("Human Gender CNN", "TV3", "CNN", "02_pytorch/CNN/gender_cnn.ipynb", test_c05),
    "C06": ("Emotion Recognition CNN", "TV3", "CNN", "02_pytorch/CNN/emotion_regression.ipynb", test_c06),
    "C07": ("Training Utilities", "TV3", "CNN", "(trong gender_cnn.ipynb, emotion_regression.ipynb)", test_c07),
    "C08": ("SegNet", "TV4", "Segmentation", "02_pytorch/Segmentation/01-segnet-...-pytorch.ipynb", test_c08),
    "C09": ("Object Detection", "TV4", "Object_Detection", "02_pytorch/Object_Detection/02-vehicle-...-training.ipynb", test_c09),
}


def scan_keras(folder):
    bad = []
    for p in (PT / folder).rglob("*"):
        if p.suffix in (".py", ".ipynb") and "outputs" not in p.parts:
            if FORBIDDEN.search(p.read_text(encoding="utf-8", errors="ignore")):
                bad.append(p.name)
    return bad


def env_info():
    import torchvision
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "không có GPU"
    return (f"{platform.system()} {platform.release()}, Python {platform.python_version()}, torch {torch.__version__}, "
            f"torchvision {torchvision.__version__}, numpy {np.__version__}, thiết bị {DEV} ({gpu})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("modules", nargs="*")
    ap.add_argument("--keep-work", action="store_true", help="giữ thư mục 04_tests/_work (checkpoint tạm)")
    args = ap.parse_args()
    selected = [m.upper() for m in args.modules] or list(MODULES)
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    envs = env_info()
    print(f"[{now}] {envs}\n")
    results = {}
    cwd0 = os.getcwd()
    for mid in selected:
        name, owner, folder, files, fn = MODULES[mid]
        rec = Recorder()
        buf = io.StringIO()
        if WORK.exists():
            shutil.rmtree(WORK)
        WORK.mkdir(parents=True)
        os.chdir(WORK)  # checkpoint đường dẫn tương đối của notebook được ghi vào thư mục tạm
        torch.manual_seed(0)
        np.random.seed(0)
        t0 = time.time()

        print(f"== {mid} {name} ({owner})")
        with contextlib.redirect_stdout(buf):
            bad = scan_keras(folder)
            if bad:
                rec.add("FAIL", "không import Keras/TensorFlow", ", ".join(bad))
            else:
                rec.add("PASS", "không import Keras/TensorFlow", f"quét 02_pytorch/{folder}/")
            try:
                fn(rec)
            except Abort:
                pass
            except Exception as e:
                rec.add("FAIL", "lỗi ngoài dự kiến", f"{type(e).__name__}: {e}")
                rec.log(traceback.format_exc())
        os.chdir(cwd0)
        secs = time.time() - t0
        results[mid] = (rec, secs)
        log_dir = TESTS / folder
        log_dir.mkdir(exist_ok=True)
        (log_dir / f"{mid}_integration.log").write_text(
            f"# {mid} {name} ({owner}) | {now}\n# {envs}\n# trạng thái: {rec.status()} | {secs:.1f}s\n\n{buf.getvalue()}",
            encoding="utf-8")
        print(f"   -> {rec.status()} ({secs:.1f}s)\n")
    if not args.keep_work and WORK.exists():
        shutil.rmtree(WORK, ignore_errors=True)
    write_report(results, selected, now, envs, args.modules)


def write_report(results, selected, now, envs, argv):
    icon = {"PASS": "Đạt", "FAIL": "**LỖI**", "MISSING": "**Thiếu**", "NOTE": "Ghi chú"}
    n_ok = sum(r.status().startswith("ĐẠT") and r.status() != "ĐẠT MỘT PHẦN" for r, _ in results.values())
    L = ["# Kết quả kiểm thử tích hợp (C10)", "",
         f"- Thời điểm chạy: {now}",
         f"- Môi trường: {envs}",
         "- Lệnh: `" + " ".join(["python 04_tests/run_integration_tests.py"] + argv) + "`",
         f"- Tổng hợp: {n_ok}/{len(results)} module đạt toàn bộ bước kiểm thử", "",
         "Phạm vi: kiểm thử tối thiểu theo sheet PHÂN CÔNG (đường dẫn, import, đọc dữ liệu, forward, shape, "
         "loss/backward, train/evaluate ngắn vài batch, predict, lưu/nạp checkpoint). Đây không phải huấn luyện đầy đủ; "
         "số liệu train/evaluate ngắn chỉ chứng minh luồng chạy, không dùng để đánh giá chất lượng mô hình.", "",
         "| Mã | Module | TV | Code được kiểm thử | Trạng thái | Thời gian (s) |", "|---|---|---|---|---|---|"]
    for mid in selected:
        rec, secs = results[mid]
        name, owner, _, files, _ = MODULES[mid]
        L.append(f"| {mid} | {name} | {owner} | `{files}` | {rec.status()} | {secs:.0f} |")
    L += ["", "## Chi tiết từng bước", ""]
    for mid in selected:
        rec, _ = results[mid]
        name, owner, folder, _, _ = MODULES[mid]
        L += [f"### {mid} – {name} ({owner}) – {rec.status()}", "",
              f"Log: `04_tests/{folder}/{mid}_integration.log`", "", "| Bước | Kết quả | Chi tiết |", "|---|---|---|"]
        for kind, step, detail in rec.items:
            L.append(f"| {step} | {icon[kind]} | {detail.replace('|', '/')} |")
        L.append("")
    (TESTS / "KET_QUA_KIEM_THU.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"{n_ok}/{len(results)} module đạt toàn bộ -> {TESTS / 'KET_QUA_KIEM_THU.md'}")


if __name__ == "__main__":
    main()
