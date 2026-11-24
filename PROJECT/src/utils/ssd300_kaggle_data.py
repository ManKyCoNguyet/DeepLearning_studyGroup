"""Tải bộ dữ liệu chung của nhóm từ Kaggle và kiểm tra cấu trúc (người viết: Danh).

Nguồn: https://www.kaggle.com/datasets/monika125/deep-learning-based-drowning-detection
(bản lưu của nhóm, xem data/README.md). Dữ liệu gốc là bộ Drowning Detection của Mibugi;
phần chuẩn hóa nhãn COCO, video mapping và chia split do Nghi làm.

Script KHÔNG ghi đè thư mục data/ đang có. Mặc định tải vào data_kaggle/ rồi:
    1. kiểm tra đủ các file mà SSD300 cần (ảnh, annotations_coco.json, manifest, video_mapping)
    2. so sánh với data/ hiện có (số ảnh + mã băm các file nhãn/split) để biết 2 bản có giống nhau không

Chạy từ thư mục PROJECT:
    python -m src.utils.ssd300_kaggle_data                       # tải về data_kaggle/ và so với data/
    python -m src.utils.ssd300_kaggle_data --skip-download --out data   # chỉ kiểm tra thư mục có sẵn
Sau đó train bằng:  python -m src.tuning.ssd300_tuning ... --data-root data_kaggle

Dataset công khai nên tải được không cần đăng nhập. Nếu Kaggle báo lỗi 401/403 thì dùng cách có token:
    kaggle datasets download -d monika125/deep-learning-based-drowning-detection --unzip -p data_kaggle
rồi chạy lại script với --skip-download.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

DATASET = "monika125/deep-learning-based-drowning-detection"
DOWNLOAD_URL = f"https://www.kaggle.com/api/v1/datasets/download/{DATASET}"

# Những file/thư mục SSD300 thực sự đọc (xem make_loaders trong src/tuning/ssd300_tuning.py)
REQUIRED = [
    "raw/images",
    "processed/annotations_coco.json",
    "splits/video_group_manifest.csv",
    "metadata/video_mapping.csv",
]
# File nhỏ dùng để so sánh 2 bản dữ liệu
COMPARE_FILES = [
    "processed/annotations_coco.json",
    "splits/video_group_manifest.csv",
    "splits/split_config.yaml",
    "metadata/video_mapping.csv",
]
IMAGE_EXT = (".jpg", ".jpeg", ".png")


def download_zip(zip_path: Path) -> None:
    """Tải file zip của dataset (không cần token với dataset công khai)."""
    print("Đang tải:", DOWNLOAD_URL)
    req = urllib.request.Request(DOWNLOAD_URL, headers={"User-Agent": "python-urllib"})
    try:
        with urllib.request.urlopen(req) as resp, open(zip_path, "wb") as f:
            total = int(resp.headers.get("Content-Length", 0))
            done = 0
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r  {done / 1e6:.1f} / {total / 1e6:.1f} MB", end="")
        print()
    except urllib.error.HTTPError as e:
        raise SystemExit(f"Tải thất bại (HTTP {e.code}). Dùng lệnh kaggle có token như ghi chú đầu file.")


def safe_extract(zip_path: Path, out_dir: Path) -> None:
    """Giải nén, bỏ qua file có đường dẫn đi ra ngoài out_dir (tránh zip độc)."""
    out_dir = out_dir.resolve()
    with zipfile.ZipFile(zip_path) as z:
        for member in z.infolist():
            target = (out_dir / member.filename).resolve()
            if out_dir not in target.parents and target != out_dir:
                print("  bỏ qua file lạ:", member.filename)
                continue
            z.extract(member, out_dir)


def find_data_root(folder: Path) -> Path | None:
    """Zip có thể có sẵn thư mục data/ bên trong; tìm thư mục chứa processed/annotations_coco.json."""
    for coco in folder.rglob("annotations_coco.json"):
        if coco.parent.name == "processed":
            return coco.parent.parent
    return None


def count_images(root: Path) -> int:
    img_dir = root / "raw/images"
    if not img_dir.exists():
        return 0
    return sum(1 for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXT)


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def check_structure(root: Path) -> bool:
    print(f"\nKiểm tra cấu trúc: {root}")
    ok = True
    for rel in REQUIRED:
        exists = (root / rel).exists()
        ok = ok and exists
        print(f"  [{'OK' if exists else 'THIẾU'}] {rel}")
    print(f"  Số ảnh trong raw/images: {count_images(root)}")
    return ok


def compare(new_root: Path, old_root: Path) -> None:
    print(f"\nSo sánh {new_root}  với  {old_root}")
    if not old_root.exists():
        print("  Không có thư mục cũ để so.")
        return
    print(f"  Số ảnh: {count_images(new_root)} (bản mới) / {count_images(old_root)} (đang dùng)")
    same_all = True
    for rel in COMPARE_FILES:
        a, b = new_root / rel, old_root / rel
        if not a.exists() or not b.exists():
            print(f"  [?]     {rel} (thiếu ở một bên)")
            same_all = False
            continue
        same = md5(a) == md5(b)
        same_all = same_all and same
        print(f"  [{'GIỐNG' if same else 'KHÁC'}] {rel}")
    if same_all:
        print("  => Nhãn/split của 2 bản giống nhau (nếu bản mới vừa tải từ Kaggle thì D01–D02 đã dùng đúng bản Kaggle).")
    else:
        print("  => Có file khác: kiểm tra lại với Nghi trước khi chạy tiếp (D03).")


def main() -> None:
    p = argparse.ArgumentParser(description="Tải dữ liệu nhóm từ Kaggle và kiểm tra")
    p.add_argument("--out", default="data_kaggle", help="thư mục lưu dữ liệu tải về (mặc định data_kaggle)")
    p.add_argument("--compare-with", default="data", help="thư mục dữ liệu đang dùng để so sánh")
    p.add_argument("--skip-download", action="store_true", help="không tải, chỉ kiểm tra thư mục --out")
    args = p.parse_args()

    out = Path(args.out)
    if not args.skip_download:
        if out.exists() and any(out.iterdir()):
            raise SystemExit(f"{out} đã có dữ liệu. Xoá tay hoặc chọn --out khác (script không ghi đè).")
        out.mkdir(parents=True, exist_ok=True)
        zip_path = out / "dataset.zip"
        download_zip(zip_path)
        print("Đang giải nén...")
        safe_extract(zip_path, out)
        zip_path.unlink()

    root = find_data_root(out)
    if root is None:
        raise SystemExit(f"Không tìm thấy processed/annotations_coco.json trong {out}")
    # nếu zip có thêm 1 cấp thư mục (vd data_kaggle/data/...) thì đưa lên cho gọn
    if root != out and not args.skip_download:
        for item in root.iterdir():
            shutil.move(str(item), str(out / item.name))
        shutil.rmtree(root)
        root = out

    ok = check_structure(root)
    if Path(args.compare_with).resolve() != root.resolve():
        compare(root, Path(args.compare_with))
    print(f"\n{'Đủ dữ liệu' if ok else 'THIẾU dữ liệu'}. Dùng khi train: --data-root {root.as_posix()}")


if __name__ == "__main__":
    main()
