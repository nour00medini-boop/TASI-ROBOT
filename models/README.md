# Model weights

Trained YOLO weights are **not stored in git** (`*.pt` is ignored). Put them here:

| File | Used by | How to get it |
|---|---|---|
| `best_B.pt` | `webots/controllers/Campagne` (the robot's detector) | Train it: `python training/train_B.py`, then copy `runs/detect/runs_tasi/B_taco_webots/weights/best.pt` here as `best_B.pt` |

`yolov8n.pt` (the pre-trained starting point) is downloaded automatically by Ultralytics on first training.
