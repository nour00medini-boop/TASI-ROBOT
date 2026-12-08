from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
base = ROOT / "runs" / "detect" / "runs_tasi"
for nom in ["A_taco_seul", "B_taco_webots"]:
    m = YOLO(str(base / nom / "weights" / "best.pt"))
    print(nom, "->", m.names)