"""2차 비교 실험의 학습 설정.

사용법: python train_exp2.py yolo26s_pos
dataset_auto, dataset_neg, dataset_pos는 저장소에 없다. 만드는 방법은 README를 본다.
"""
import sys
from pathlib import Path

from ultralytics import RTDETR, YOLO

BASE = dict(epochs=100, patience=20, imgsz=640, batch=16, seed=0, workers=4, cache="ram")

# 이름: (시작 가중치, 데이터, 기본 설정에서 바꾼 것)
RUNS = {
    "input960": ("yolo11s.pt", "dataset", dict(imgsz=960, batch=8)),
    "scale09": ("yolo11s.pt", "dataset", dict(scale=0.9)),
    "autolabel": ("yolo11s.pt", "dataset_auto", {}),
    # 배치 8로 시작했고, 중간에 멈춘 뒤 배치 4로 이어서 학습했다.
    "rtdetr_l": ("rtdetr-l.pt", "dataset", dict(epochs=72, batch=8, optimizer="AdamW", lr0=1e-4)),
    "yolo11s_neg": ("yolo11s.pt", "dataset_neg", {}),
    "yolo26s": ("yolo26s.pt", "dataset", {}),
    "yolo26s_neg": ("yolo26s.pt", "dataset_neg", {}),
    "yolo26s_pos": ("yolo26s.pt", "dataset_pos", {}),
    "yolo26s_neg_seed1": ("yolo26s.pt", "dataset_neg", dict(seed=1)),
    "yolo26s_pos_seed1": ("yolo26s.pt", "dataset_pos", dict(seed=1)),
}

if __name__ == "__main__":
    name = sys.argv[1]
    weights, data, changes = RUNS[name]
    model = (RTDETR if weights.startswith("rtdetr") else YOLO)(weights)
    model.train(data=f"{data}/data.yaml", project=str(Path("runs").resolve()), name=name, **{**BASE, **changes})
