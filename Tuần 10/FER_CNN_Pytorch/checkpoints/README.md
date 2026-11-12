# Checkpoints

Lưu checkpoint tốt nhất theo `val_loss`. Quy ước:
`EXPxx_<model>_<purpose>_seed<seed>_best.pt`.
Không ghi đè checkpoint của run khác. Chỉ chọn checkpoint cuối cùng sau khi đối chiếu run ID trên W&B.
