# Model ownership and Git conflict policy

| Owner | Model-specific implementation | Baseline config | Search space |
|---|---|---|---|
| Danh | `src/models/ssd300.py` | `configs/baselines/ssd300.yaml` | `src/tuning/ssd300_search_space.py` |
| Nghi | `src/models/faster_rcnn.py` | `configs/baselines/faster_rcnn.yaml` | `src/tuning/faster_rcnn_search_space.py` |
| Phương | `src/models/yolov3.py` | `configs/baselines/yolov3.yaml` | `src/tuning/yolov3_search_space.py` |
| Tiến | `src/models/detr.py` | `configs/baselines/detr.yaml` | `src/tuning/detr_search_space.py` |

Do not create generic files such as `model.py`, `objective.py` or
`search_space.py` in a member branch. Use the model-qualified filenames above.
Shared contracts are changed only by agreement and a pull request reviewed by
the users of that contract.
