"""Train a separate baseline without overwriting the submitted checkpoint."""
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent


if __name__ == "__main__":
    model = YOLO(str(ROOT / "yolo11n.pt"))
    model.train(
        data=str(ROOT / "dataset/data.yaml"), device=0, epochs=100, batch=8,
        imgsz=640, workers=0, amp=False, project=str(ROOT / "runs"),
        name="baseline", plots=False, seed=42, deterministic=True,
        optimizer="AdamW", lr0=0.001429, momentum=0.9, patience=100,
    )
