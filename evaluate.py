"""Evaluate a trusted checkpoint on validation images only."""
import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("weights", nargs="?", default=str(ROOT / "weights/exp1_best.pt"))
    args = parser.parse_args()
    YOLO(args.weights).val(
        data=str(ROOT / "dataset/data.yaml"), split="val", imgsz=640,
        batch=8, workers=0, project=str(ROOT / "runs"), name="validation",
        plots=False,
    )
