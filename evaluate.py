"""검증 사진 150장으로 장비별 점수를 낸다. 테스트 사진은 최종 모델에만 한 번 쓴다.

사용법: python evaluate.py runs/exp1/weights/best.pt 640
"""
import sys

from ultralytics import YOLO

if __name__ == "__main__":
    box = YOLO(sys.argv[1]).val(data="dataset/data.yaml", split="val", imgsz=int(sys.argv[2]), batch=8, workers=0).box
    print("구분 정밀도 재현율 mAP50 mAP50-95")
    print("전체", *[f"{v:.3f}" for v in (box.mp, box.mr, box.map50, box.map)])
    for i, name in enumerate(["굴착기", "덤프트럭", "휠로더"]):
        print(name, *[f"{v:.3f}" for v in box.class_result(i)])
