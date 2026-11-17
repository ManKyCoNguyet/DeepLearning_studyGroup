
"""
Early Stopping - Theo dõi sự cải thiện của validation metric và dừng sớm.

MỤC ĐÍCH
--------
Cung cấp cơ chế phát hiện tình trạng mô hình không còn cải thiện trên tập
validation trong một số epoch liên tiếp, từ đó quyết định có nên dừng
quá trình huấn luyện hay không.

PHẠM VI TRÁCH NHIỆM
-------------------
1. Theo dõi validation metric:
   - Nhận metric sau mỗi epoch.
   - So sánh với giá trị tốt nhất trước đó.
   - Xác định metric có cải thiện hay không.
   - Cập nhật số epoch liên tiếp không cải thiện.

2. Xác định điều kiện dừng:
   - Sử dụng patience để quy định số epoch tối đa được phép không cải thiện.
   - Sử dụng min_delta để xác định mức cải thiện tối thiểu.
   - Hỗ trợ chế độ min hoặc max tùy loại metric.

3. Hỗ trợ khôi phục trạng thái:
   - Lưu best value.
   - Lưu số epoch không cải thiện.
   - Lưu cấu hình patience, min_delta và mode.
   - Lưu trạng thái should_stop.
   - Cho phép khôi phục trạng thái khi resume training.

QUY ƯỚC TRONG DỰ ÁN
-------------------
- Metric mặc định dùng để theo dõi là val_loss.
- Mode mặc định là min.
- Validation loss thấp hơn được xem là tốt hơn.
- Patience và min_delta được lấy từ cấu hình thực nghiệm.
- Không sử dụng test set để quyết định dừng sớm.

ĐẦU VÀO VÀ ĐẦU RA
-----------------
- Đầu vào:
  + Giá trị validation metric sau mỗi epoch.

- Đầu ra:
  + Trạng thái cho biết metric có cải thiện hay không.
  + Trạng thái cho biết quá trình training có cần dừng hay không.

KHÔNG THUỘC PHẠM VI
------------------
- Không trực tiếp dừng hoặc điều khiển vòng lặp training.
- Không lưu checkpoint.
- Không khôi phục model weights.
- Không tính validation loss.
- Không điều chỉnh learning rate.
- Không triển khai logic riêng cho từng kiến trúc model.

PHỤ THUỘC MODEL
---------------
EarlyStopping không phụ thuộc vào model architecture.

Có thể sử dụng chung cho YOLOv3, DETR, SSD300 và Faster R-CNN,
miễn là pipeline cung cấp được validation metric thống nhất.

CÁC THÀNH PHẦN LIÊN QUAN
------------------------
- src/training/engine.py: tính validation loss.
- src/training/experiment_runner.py: gọi EarlyStopping sau mỗi epoch.
- src/training/checkpoint.py: lưu và khôi phục trạng thái EarlyStopping.
"""

import math
from numbers import Integral, Real
from typing import Any


class EarlyStopping:
    """
    Theo dõi validation metric và xác định điều kiện dừng sớm.

    Parameters
    ----------
    patience : int, default=10
        Số epoch liên tiếp không cải thiện được phép trước khi dừng.

    min_delta : float, default=0.0
        Mức cải thiện tối thiểu để được xem là tiến bộ.

    mode : str, default="min"
        - "min": metric càng thấp càng tốt.
        - "max": metric càng cao càng tốt.
    """

    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 0.0,
        mode: str = "min",
    ):
        # Kiểm tra patience
        if not isinstance(patience, Integral) or isinstance(patience, bool):
            raise TypeError("patience phải là số nguyên.")

        if patience < 1:
            raise ValueError("patience phải >= 1.")

        # Kiểm tra min_delta
        if (
            not isinstance(min_delta, Real)
            or isinstance(min_delta, bool)
        ):
            raise TypeError("min_delta phải là số.")

        min_delta = float(min_delta)

        if not math.isfinite(min_delta) or min_delta < 0:
            raise ValueError("min_delta phải hữu hạn và >= 0.")

        # Kiểm tra mode
        if mode not in {"min", "max"}:
            raise ValueError("mode phải là 'min' hoặc 'max'.")

        self.patience = int(patience)
        self.min_delta = min_delta
        self.mode = mode

        # Trạng thái theo dõi
        self.best = None
        self.bad_epochs = 0
        self.should_stop = False

    def step(self, value: float) -> bool:
        """
        Cập nhật trạng thái sau mỗi epoch.

        Parameters
        ----------
        value : float
            Giá trị validation metric hiện tại.

        Returns
        -------
        bool
            True nếu cần dừng training, False nếu tiếp tục.

        Notes
        -----
        Metric NaN hoặc Inf được xem là một epoch không cải thiện.
        """
        if isinstance(value, bool):
            raise TypeError("Validation metric phải là số.")

        try:
            value = float(value)
        except (TypeError, ValueError) as exc:
            raise TypeError(
                "Validation metric phải chuyển đổi được sang float."
            ) from exc

        # Metric không hữu hạn được xem là một epoch không cải thiện.
        if not math.isfinite(value):
            self.bad_epochs += 1
            self.should_stop = self.bad_epochs >= self.patience
            return self.should_stop

        # Kiểm tra cải thiện
        if self.best is None:
            improved = True

        elif self.mode == "min":
            improved = value < self.best - self.min_delta

        else:
            improved = value > self.best + self.min_delta

        # Cập nhật trạng thái
        if improved:
            self.best = value
            self.bad_epochs = 0
            self.should_stop = False

        else:
            self.bad_epochs += 1
            self.should_stop = self.bad_epochs >= self.patience

        return self.should_stop

    def state_dict(self) -> dict[str, Any]:
        """
        Trả về trạng thái hiện tại để lưu vào checkpoint.

        Returns
        -------
        dict
            Trạng thái gồm patience, min_delta, mode, best,
            bad_epochs và should_stop.
        """
        return {
            "patience": self.patience,
            "min_delta": self.min_delta,
            "mode": self.mode,
            "best": self.best,
            "bad_epochs": self.bad_epochs,
            "should_stop": self.should_stop,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """
        Khôi phục trạng thái EarlyStopping từ checkpoint.

        Parameters
        ----------
        state : dict
            Dictionary được tạo bởi state_dict().

        Notes
        -----
        Cấu hình được khôi phục từ checkpoint để bảo đảm quá trình
        resume tiếp tục với cùng patience, min_delta và mode.
        """
        if not isinstance(state, dict):
            raise TypeError("state phải là dictionary.")

        required_keys = {
            "patience",
            "min_delta",
            "mode",
            "best",
            "bad_epochs",
        }

        missing_keys = required_keys - state.keys()

        if missing_keys:
            raise ValueError(
                f"Checkpoint thiếu các trường: {sorted(missing_keys)}"
            )

        # Kiểm tra và chuẩn hóa cấu hình
        patience = state["patience"]
        min_delta = state["min_delta"]
        mode = state["mode"]
        best = state["best"]
        bad_epochs = state["bad_epochs"]
        should_stop = state.get("should_stop", False)

        if (
            not isinstance(patience, Integral)
            or isinstance(patience, bool)
            or patience < 1
        ):
            raise ValueError("patience trong checkpoint không hợp lệ.")

        if (
            not isinstance(min_delta, Real)
            or isinstance(min_delta, bool)
            or not math.isfinite(float(min_delta))
            or min_delta < 0
        ):
            raise ValueError("min_delta trong checkpoint không hợp lệ.")

        if mode not in {"min", "max"}:
            raise ValueError("mode trong checkpoint không hợp lệ.")

        if (
            not isinstance(bad_epochs, Integral)
            or isinstance(bad_epochs, bool)
            or bad_epochs < 0
        ):
            raise ValueError("bad_epochs trong checkpoint không hợp lệ.")

        if best is not None:
            if isinstance(best, bool):
                raise ValueError("best trong checkpoint không hợp lệ.")

            best = float(best)

            if not math.isfinite(best):
                raise ValueError("best trong checkpoint phải hữu hạn.")

        if not isinstance(should_stop, bool):
            raise ValueError("should_stop trong checkpoint phải là bool.")

        # Khôi phục trạng thái
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.mode = mode
        self.best = best
        self.bad_epochs = int(bad_epochs)
        self.should_stop = should_stop

    def reset(self) -> None:
        """Đặt EarlyStopping về trạng thái ban đầu."""
        self.best = None
        self.bad_epochs = 0
        self.should_stop = False


def early_stop(
    early_stopping: EarlyStopping,
    value: float,
) -> bool:
    """
    Hàm tiện ích tương thích với API early_stop().

    Parameters
    ----------
    early_stopping : EarlyStopping
        Đối tượng theo dõi dừng sớm.

    value : float
        Validation metric hiện tại.

    Returns
    -------
    bool
        True nếu cần dừng training.
    """
    if not isinstance(early_stopping, EarlyStopping):
        raise TypeError(
            "early_stopping phải là một đối tượng EarlyStopping."
        )

    return early_stopping.step(value)
