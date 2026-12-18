"""Entraînement YOLOv8n — modèle B (TACO + Webots).
Lancer depuis n'importe où :  python training/train_B.py
Résultats : runs/detect/runs_tasi/B_taco_webots/weights/best.pt
"""
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent

if __name__ == "__main__":
    model = YOLO("yolov8n.pt")
    model.train(
        data=str(ROOT / "configs" / "data_B.yaml"),
        epochs=80,
        patience=20,                # arrêt si pas d'amélioration
        imgsz=640,
        batch=16,                   # si "CUDA out of memory" -> 8
        device=0,                   # "cpu" si pas de GPU NVIDIA
        workers=4,                  # si erreurs / blocages -> 0
        cache="ram",                # images en RAM (retirer si peu de mémoire)
        seed=42,
        deterministic=True,
        project=str(ROOT / "runs" / "detect" / "runs_tasi"),
        name="B_taco_webots",
        exist_ok=False,
    )
