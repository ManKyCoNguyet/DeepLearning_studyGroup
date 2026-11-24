"""Nạp class/hàm từ notebook PyTorch của các thành viên để kiểm thử mà không chạy toàn bộ notebook.

Nhiều notebook được viết cho Kaggle/Colab (đường dẫn /kaggle/input, google.colab, huấn luyện đủ epoch
ngay trong cell). Hàm `load_notebook_defs` chỉ lấy từ các code cell:
  - lệnh import (bỏ các thư viện chỉ có trên Colab: google.colab, googleapiclient, gdown, torchsummary),
  - định nghĩa class và hàm,
  - phép gán hằng số (literal) như IMG_SIZE, GRAY_TO_CLASS, và các tên được chỉ định thêm (keep_assign),
rồi exec trong một namespace riêng. Các lệnh chạy (tải dữ liệu, train, vẽ hình) bị bỏ qua, nên code
được kiểm thử chính là code trong notebook, nhưng dữ liệu và cấu hình do bộ test cung cấp.
"""
import ast
import json
from pathlib import Path

SKIP_IMPORT_ROOTS = {"google", "googleapiclient", "gdown", "torchsummary", "IPython"}


def _clean_source(src):
    # Bỏ magic của Jupyter (!pip, %matplotlib) để ast.parse được.
    return "\n".join(l for l in src.splitlines() if not l.lstrip().startswith(("!", "%")))


def _is_literal(node):
    try:
        ast.literal_eval(node)
        return True
    except Exception:
        return False


def load_notebook_defs(path, overrides=None, keep_assign=()):
    """Trả về (namespace, danh sách tên đã nạp, danh sách import bị bỏ qua)."""
    overrides = dict(overrides or {})
    nb = json.loads(Path(path).read_text(encoding="utf-8"))
    body, loaded, skipped = [], [], []
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        try:
            tree = ast.parse(_clean_source("".join(cell["source"])))
        except SyntaxError:
            continue
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                if any(m.split(".")[0] in SKIP_IMPORT_ROOTS for m in mods):
                    skipped.append(ast.unparse(node))
                    continue
                body.append(node)
            elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                body.append(node)
                loaded.append(node.name)
            elif isinstance(node, ast.Assign):
                names = [t.id for t in node.targets if isinstance(t, ast.Name)]
                if not names or len(names) != len(node.targets) or any(n in overrides for n in names):
                    continue
                if all(n in keep_assign for n in names) or _is_literal(node.value):
                    body.append(node)
                    loaded.extend(names)
    ns = {"__name__": "nb_" + Path(path).stem.replace("-", "_")}
    # Tên file ảo: tránh việc warnings in nhầm một dòng JSON của file .ipynb làm "dòng code".
    exec(compile(ast.Module(body=body, type_ignores=[]), f"<notebook {Path(path).name}>", "exec"), ns)
    ns.update(overrides)
    return ns, loaded, skipped
