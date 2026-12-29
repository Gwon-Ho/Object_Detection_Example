"""학습 설정. 1차와 2차는 이 파일의 차이로 비교한다."""
from pathlib import Path

from ultralytics import YOLO

NAME = "exp1"
IMGSZ = 640
BATCH = 16

if __name__ == "__main__":
    YOLO("yolo11s.pt").train(
        data="dataset/data.yaml",
        imgsz=IMGSZ,
        batch=BATCH,
        epochs=100,
        patience=20,
        seed=0,
        workers=4,
        cache="ram",
        project=str(Path("runs").resolve()),
        name=NAME,
    )
