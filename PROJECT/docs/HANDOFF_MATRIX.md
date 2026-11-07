# Handoff matrix — who receives what, from whom, and how

| Producer | Deliverable | Receiver | How receiver uses it |
|---|---|---|---|
| Nghi | `data/metadata/video_mapping.csv` | Phương, Tiến, Danh | Join frame to verified video; never infer unresolved IDs |
| Nghi | `data/processed/annotations_coco.json` | All model owners | Dataset source; COCO xywh converted to target xyxy |
| Nghi | `data/splits/video_group_manifest.csv` + split config | All model owners | Filter image IDs for train/val folds; same folds for all models |
| Nghi | `src/data/dataset.py`, transforms, collate | Phương, Tiến, Danh | Import shared Dataset/DataLoader; do not fork a loader |
| Model owner | `build_<model>(config)` and `predict()` | Phương, Tiến | Phương trains; Tiến evaluates normalized outputs |
| Phương | training engine, checkpoints, experiment runner | Model owners | Supply model, loaders, optimizer and config; run common fold loop |
| Tiến | evaluator, metrics, history schema | All model owners + Phương | Evaluate/log using common field names |
| Model owner | model-qualified search-space module | Tiến/shared Optuna runner | Pass search function to `make_objective()` |
| Tiến | aggregated Development tables/plots | Phương + whole group | Select candidate and explain RQ1; no Test metrics |
| Phương + Tiến | Test lock record | Tiến | One final locked Test evaluation only |
