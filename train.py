"""Train either selected model in a separate run directory."""
import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", choices=["exp1", "exp2"], default="exp1")
    exp2 = parser.parse_args().experiment == "exp2"
    model = YOLO(str(ROOT / ("yolo26s.pt" if exp2 else "yolo11n.pt")))
    model.train(
        data=str(ROOT / "dataset/data.yaml"), device=0, epochs=100, batch=8,
        imgsz=640, workers=0, amp=False, project=str(ROOT / "runs"),
        name="exp2" if exp2 else "baseline", save_period=10 if exp2 else -1,
        plots=False, seed=42, deterministic=True,
        optimizer="AdamW", lr0=0.001429, momentum=0.9, patience=100,
    )
