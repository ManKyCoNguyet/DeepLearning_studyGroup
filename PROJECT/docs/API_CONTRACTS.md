# API Contracts — Drowning Detection

## 1. Ownership and hand-off
- Nghi owns `src/data/**` and hands the canonical Dataset, transforms, COCO
  annotations and video-group manifest to all members.
- Danh owns SSD300 files; Nghi owns Faster R-CNN files; Phương owns YOLOv3
  files; Tiến owns DETR files. Model code and search spaces are model-namespaced.
- Phương owns `src/training/**` and experiment orchestration.
- Tiến owns `src/evaluation/**`, logging schema integration and result aggregation.
- `src/models/interface.py` and shared contracts are changed only after agreement.

## 2. Dataset contract
`DrowningDetectionDataset.__getitem__` returns `(image, target)`.
`image`: float Tensor `[C,H,W]`.
`target`: `boxes` float Tensor `[N,4]` in xyxy pixel coordinates,
`labels` int64 Tensor `[N]`, `image_id` int64 Tensor `[1]`.
`collate_fn(batch)` returns `(list[image], list[target])`.

Example:
```python
from torch.utils.data import DataLoader
from src.data.dataset import DrowningDetectionDataset
from src.data.collate import collate_fn
loader = DataLoader(dataset, batch_size=4, collate_fn=collate_fn)
images, targets = next(iter(loader))
```

## 3. Model contract
Each model builder is named and model-specific:
`build_ssd300(config)`, `build_faster_rcnn(config)`,
`build_yolov3(config)`, `build_detr(config)`.
Each returns a `torch.nn.Module` implementing:
- `forward(images, targets=None)`: train mode returns `dict[str, Tensor]`
  losses; eval mode returns raw predictions or a documented native output.
- `predict(images, score_threshold=0.25)`: list of dicts with `boxes` xyxy,
  `labels` int64, `scores` float. One dict per image.
The adapter must inherit `nn.Module`; do not implement a standalone `__call__`.

## 4. Evaluation contract
The evaluator consumes normalized predictions. Internal category IDs must be
consistent with the approved class mapping. COCO JSON bbox remains xywh;
model target/prediction bbox is xyxy. Conversion happens at the adapter boundary.

## 5. Training and history contract
One history row per epoch. Canonical columns:
`experiment_id,epoch,train_loss,val_loss,val_map_50,val_map_50_95,
val_precision,val_recall,learning_rate,epoch_time_sec,cumulative_time_sec,
seed,fold,model`.
Unavailable metrics are NA/null, never fabricated as zero.

## 6. Split and Test policy
Only verified `video_id` values may enter splits. No random frame split.
Development uses group-aware 3-fold CV. Test is held out by video and is
opened only after model/config/checkpoint/threshold are locked.

## 7. Git policy
No member edits another member's model-specific files. Shared files require
review from owner and downstream consumers. Keep model names in filenames,
config names, experiment folders, run names and artifact names.
