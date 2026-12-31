# 중장비 객체 탐지 | 2차 모델 선정

**2차 실험에서 YOLO26s를 후속 학습의 기준 모델로 선정했다.** 굴착기·덤프트럭·휠로더를 탐지하는 7개 실험 조건 중 mAP50–95와 F1이 가장 높았고, 오검출은 36건으로 가장 적었다.

[YOLO26s 가중치](weights/exp2_best.pt) · [선정 근거와 학습 기록](results/exp2/) · [비교표 CSV](results/exp2/comparison.csv) · [실행 방법](#실행-방법)

## 실험 흐름

1. [1차 기준 모델](results/exp1/)에서 검증 라벨을 재검토하고, 수정된 정답으로 YOLO11n을 다시 평가했다.
2. [2차 모델 선정](results/exp2/)에서 입력 크기와 모델을 바꿔 비교하고, YOLO26s의 95회차 가중치를 선택했다.

## 2차 모델 비교

![일곱 실험 조건의 mAP50–95와 F1 비교](results/exp2/모델별성능비교.png)

모든 모델을 동일한 검증 사진 222장과 수정된 정답 326개로 평가했다. 1차 YOLO11n 대비 YOLO26s의 **mAP50–95는 3.50%p, F1은 5.47%p 상승**했다. 오검출은 78건에서 36건으로 줄었고 미검출은 67건에서 66건으로 1건 줄었다.

| 실험 | 모델 | 입력 | mAP50–95 | F1 | 오검출 | 미검출 | 작은 장비 검출 / 94 |
|---|---|---:|---:|---:|---:|---:|---:|
| 1차 | YOLO11n | 640 | 67.21% | 78.13% | 78 | 67 | 56 |
| 2차-A | YOLO11n | 896 | 66.64% | 80.44% | 56 | 69 | 56 |
| 2차-B | YOLO11s | 640 | 67.20% | 81.41% | 60 | 61 | 57 |
| 2차-C | RT-DETR-L | 640 | 66.36% | 77.91% | 119 | 42 | 65 |
| **2차-D** | **YOLO26s** | **640** | **70.71%** | **83.60%** | **36** | **66** | **53** |
| 2차-E | YOLO26m | 640 | 67.45% | 82.48% | 43 | 67 | 57 |
| 2차-F | YOLO26l | 640 | 67.03% | 82.00% | 51 | 64 | 61 |

F1과 검출 건수는 신뢰도 0.25, IoU 0.50에서 전체 객체를 합산해 계산했다. 작은 장비는 정답 박스가 사진 면적의 10% 미만인 경우다. mAP50–95는 신뢰도에 따른 성능을 여러 IoU 기준에서 평가한 값이다.

### 왜 YOLO26s를 선택했나?

- **모델 버전** · 입력 640과 배치 8을 유지한 YOLO11s 대비 오검출이 24건 줄었고 미검출은 5건 늘었다. 두 오류를 함께 반영한 F1은 81.41%에서 83.60%로 올랐다.
- **모델 크기** · YOLO26m과 YOLO26l도 비교했으나 두 모델 모두 YOLO26s보다 mAP50–95와 F1이 낮았다. GPU 메모리 제약으로 M과 L은 배치 2를 사용했으므로 모델 크기만의 효과로 해석하기는 어렵다.
- **미검출과 오검출** · RT-DETR-L은 YOLO26s보다 작은 장비를 12대 더 찾고 전체 미검출이 24건 적었지만, 오검출은 83건 많았다. 이번 모델 선정에서는 전체 탐지 성능과 오검출 감소를 우선했다.

이 비교는 100에포크 학습에서 선정한 가중치를 사용했다. 내부 테스트 222장과 별도 공통 평가 185장은 최종 평가용으로 남겨 두었다.

## 실행 방법

프로젝트 최상위 폴더에서 Python 3.12 환경을 사용한다. GPU 환경에 맞는 PyTorch와 torchvision을 먼저 준비한 뒤 나머지 패키지를 설치한다.

```powershell
python -m pip install -r requirements.txt
```

### 사진 한 장에서 장비 찾기

`sample.jpg`를 확인할 사진의 경로로 바꾼다. [2차 선정 모델](weights/exp2_best.pt)은 가중치를 유지하고 학습 PC의 개인 경로를 정리한 사본이다.

```powershell
yolo predict model=weights/exp2_best.pt source=sample.jpg imgsz=640 conf=0.25
```

<details>
<summary>원본 데이터를 보유한 경우 · 검증과 재학습</summary>

원본 사진과 라벨은 저장소에 포함하지 않았다. 같은 이름의 JPG와 X-AnyLabeling JSON이 들어 있는 폴더를 지정한다.

```powershell
python prepare_dataset.py "D:/data/images"
python evaluate.py weights/exp2_best.pt
```

전처리 코드는 분할 목록에 따라 `dataset/images/`와 `dataset/labels/`를 구성한다. 기존 대상 파일이 있으면 중단한다. 2차 비교표와 같은 조건으로 평가하려면 검증 세트에 수정된 라벨 326개를 적용해야 한다. 원본 JSON만 사용하면 수정 전 정답 316개로 평가한다.

아래 명령은 1차 기준 모델을 학습한다. 공식 `yolo11n.pt`를 프로젝트 최상위에 준비한다. 학습에는 CUDA GPU 0번을 사용한다. 실행 결과는 `runs/`에 저장하며, 마지막 명령에는 실제로 생성된 가중치 경로를 지정한다.

```powershell
python train.py
python evaluate.py runs/baseline/weights/best.pt
```

2차 모델을 다시 학습하려면 수정된 검증 라벨과 공식 `yolo26s.pt`를 준비한다. 기존 실행 기록이 있으면 새로 생성된 폴더 이름에 맞춰 평가 경로를 바꾼다.

```powershell
python train.py --experiment exp2
python evaluate.py runs/exp2/weights/best.pt
```

</details>

## 파일 구성

| 위치 | 내용 |
|---|---|
| [weights/exp2_best.pt](weights/exp2_best.pt) | 2차 선정 모델 YOLO26s · 95회차 |
| [results/exp2/](results/exp2/) | 전체 성능 비교표, 선정 근거, YOLO26s 학습 및 검증 기록 |
| [weights/exp1_best.pt](weights/exp1_best.pt) | 1차 학습 90회차 가중치 |
| [dataset/](dataset/) | 클래스 설정, 사진별 분할 목록, 분할 기준 |
| [results/exp1/](results/exp1/) | [학습 설정](results/exp1/args.yaml), 회차별 기록, 그래프 3종, 오답 분석, 재평가 보고서 |
| [prepare_dataset.py](prepare_dataset.py) | 분할 목록 적용과 YOLO 라벨 변환 |
| [train.py](train.py) · [evaluate.py](evaluate.py) | 1차·2차 모델 학습과 입력 640 검증 |
| [requirements.txt](requirements.txt) · [.gitignore](.gitignore) | 실행 환경과 Git 추적 제외 규칙 |
