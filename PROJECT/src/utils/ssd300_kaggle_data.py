"""Tải bộ dữ liệu chung của nhóm từ Kaggle (người viết: Danh).

Nguồn: https://www.kaggle.com/datasets/monika125/deep-learning-based-drowning-detection
(bản lưu của nhóm, xem data/README.md). Dữ liệu gốc là bộ Drowning Detection của Mibugi;
phần chuẩn hóa nhãn COCO, video mapping và chia split do Nghi làm.

Script KHÔNG ghi đè thư mục đang có dữ liệu. Mặc định tải vào data_kaggle/.

Chạy từ thư mục PROJECT:
    python -m src.utils.ssd300_kaggle_data                  # tải về data_kaggle/
    python -m src.utils.ssd300_kaggle_data --out data_moi   # tải về thư mục khác
Sau đó train bằng:  python -m src.tuning.ssd300_tuning ... --data-root data_kaggle

Dataset công khai nên tải được không cần đăng nhập. Nếu Kaggle báo lỗi 401/403 thì dùng cách có token:
    kaggle datasets download -d monika125/deep-learning-based-drowning-detection --unzip -p data_kaggle
"""
import argparse
import shutil
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

DATASET = "monika125/deep-learning-based-drowning-detection"
DOWNLOAD_URL = "https://www.kaggle.com/api/v1/datasets/download/" + DATASET

# Những file/thư mục SSD300 cần đọc (xem make_loaders trong src/tuning/ssd300_tuning.py)
REQUIRED = [
    "raw/images",
    "processed/annotations_coco.json",
    "splits/video_group_manifest.csv",
    "metadata/video_mapping.csv",
]


def download_zip(zip_path):
    """Tải file zip của dataset (không cần token với dataset công khai)."""
    print("Đang tải:", DOWNLOAD_URL)
    req = urllib.request.Request(DOWNLOAD_URL, headers={"User-Agent": "python-urllib"})
    try:
        with urllib.request.urlopen(req) as resp, open(zip_path, "wb") as f:
            shutil.copyfileobj(resp, f)
    except urllib.error.HTTPError as e:
        raise SystemExit(f"Tải thất bại (HTTP {e.code}). Dùng lệnh kaggle có token như ghi chú đầu file.")
    print("Tải xong:", round(zip_path.stat().st_size / 1e6, 1), "MB")


def find_data_root(folder):
    """Zip có thể có thêm 1 cấp thư mục bên trong; tìm thư mục chứa processed/annotations_coco.json."""
    for coco in folder.rglob("annotations_coco.json"):
        if coco.parent.name == "processed":
            return coco.parent.parent
    return None


def main():
    p = argparse.ArgumentParser(description="Tải dữ liệu của nhóm từ Kaggle")
    p.add_argument("--out", default="data_kaggle", help="thư mục lưu dữ liệu (mặc định data_kaggle)")
    args = p.parse_args()

    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} đã có dữ liệu. Xoá tay hoặc chọn --out khác (script không ghi đè).")
    out.mkdir(parents=True, exist_ok=True)

    zip_path = out / "dataset.zip"
    download_zip(zip_path)
    print("Đang giải nén...")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(out)
    zip_path.unlink()

    root = find_data_root(out)
    if root is None:
        raise SystemExit(f"Không tìm thấy processed/annotations_coco.json trong {out}")
    # nếu zip có thêm 1 cấp thư mục (vd data_kaggle/data/...) thì đưa lên cho gọn
    if root != out:
        for item in root.iterdir():
            shutil.move(str(item), str(out / item.name))
        shutil.rmtree(root)

    missing = [rel for rel in REQUIRED if not (out / rel).exists()]
    if missing:
        print("THIẾU:", ", ".join(missing))
    else:
        print(f"Đủ dữ liệu. Dùng khi train: --data-root {out.as_posix()}")


if __name__ == "__main__":
    main()
