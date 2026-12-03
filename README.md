# F.A.G — Face · Age · Gender

2025-03 성별, 나이 검출 프로젝트

이미지에서 **얼굴을 찾고 성별과 연령대를 함께 분류**하는 YOLO11m 객체 검출 모델입니다.

- 클래스 24개 = 성별 2 (`female`, `male`) × 연령대 12 (0~59세, 5세 단위)
- 웹캠 영상에서 실시간으로 검출하고, 라벨별 누적 검출 시간을 화면에 보여주는 프로그램 포함

| 모델 파일 | 설명 |
|---|---|
| [`weights/best.pt`](weights/best.pt) | 검증 성능이 가장 좋았던 259 epoch (약 40MB) |
| [`weights/last.pt`](weights/last.pt) | 마지막 359 epoch, 실시간 프로그램이 사용 (약 40MB) |

## 실시간 검출 프로그램

| 파일 | 설명 |
|---|---|
| [`camera.py`](camera.py) | 기본 버전. 누적 시간을 초 단위로 표시 |
| [`camera2.py`](camera2.py) | 개선 버전. 시:분:초 표시, 그래프를 10프레임마다 갱신, half precision, 최대 검출 50개 |

- 웹캠 입력을 1920×1080으로 설정하고 `imgsz=1920`으로 추론합니다.
- 신뢰도 0.70 이상만 표시합니다. 남성은 파란색, 여성은 빨간색 박스입니다.
- 화면 왼쪽에 누적 검출 시간 상위 4개 라벨의 막대 그래프와 나머지 목록, 오른쪽 위에 FPS를 표시합니다.
- 누적 시간은 사람이 아니라 **라벨(성별-연령대)** 기준입니다.
- `q`를 누르면 종료하며, 터미널에 라벨별 누적 시간 요약을 출력합니다.

### 실행

NVIDIA GPU(CUDA)와 웹캠이 필요합니다. 사용하는 CUDA 버전에 맞는 PyTorch를 먼저 설치한 뒤, 저장소 폴더에서 실행합니다.

```bash
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
python camera2.py
```

`matplotlib` 3.10부터는 그래프 변환에 쓰는 `tostring_rgb()`가 없어 3.10 미만을 사용해야 합니다.

## 성능

검증(validation) 데이터 6,136장 기준입니다.

| 모델 | Precision | Recall | mAP50 | mAP50-95 |
|---|:---:|:---:|:---:|:---:|
| `best.pt` (259 epoch) | 0.905 | 0.880 | 0.939 | 0.832 |
| `last.pt` (359 epoch) | 0.902 | 0.886 | 0.931 | 0.825 |

### 클래스별 정답률

`best.pt`의 정규화 혼동 행렬 대각선 값(실제 클래스를 맞게 예측한 비율)입니다.

| 연령대 | female | male |
|:---:|:---:|:---:|
| 0~4 | 0.91 | 0.90 |
| 5~9 | 0.87 | 0.91 |
| 10~14 | 0.82 | 0.87 |
| 15~19 | 0.74 | 0.83 |
| 20~24 | 0.79 | 0.95 |
| 25~29 | 0.94 | 0.97 |
| 30~34 | 0.95 | 0.90 |
| 35~39 | 0.90 | 0.92 |
| 40~44 | 0.90 | 0.87 |
| 45~49 | 0.93 | 0.95 |
| 50~54 | 0.89 | 0.83 |
| 55~59 | 0.98 | 0.93 |

오분류는 주로 인접한 연령대 사이에서 발생하며, 특히 여성 15~19세와 20~24세가 서로 자주 헷갈립니다. 0~4세는 성별 간 혼동(약 6%)이 있습니다.

## 이미지 추론

```bash
pip install ultralytics
```

```python
from ultralytics import YOLO

model = YOLO("weights/best.pt")
results = model.predict("image.jpg", imgsz=640, conf=0.25)

for box in results[0].boxes:
    gender, age = model.names[int(box.cls)].split("-")
    print(gender, age, f"{float(box.conf):.2f}", box.xyxy[0].tolist())

results[0].save("result.jpg")
```

## 학습 설정

```python
from ultralytics import YOLO

model = YOLO("yolo11m.pt")
model.train(data="data.yaml", epochs=400, imgsz=640, batch=24, lr0=0.0001)
model.export(format="openvino")
```

| 항목 | 값 |
|---|---|
| 베이스 모델 | `yolo11m.pt` (사전학습 가중치) |
| 입력 크기 | 640 |
| Batch | 24 |
| Epochs | 최대 400, patience 100 → 359에서 조기 종료 |
| Optimizer | `auto` |
| lr0 / lrf | 0.0001 / 0.01 |
| momentum / weight_decay | 0.937 / 0.0005 |
| warmup_epochs | 3 |
| Loss gain (box / cls / dfl) | 7.5 / 0.5 / 1.5 |
| 증강 | mosaic 1.0, fliplr 0.5, scale 0.5, translate 0.1, hsv (0.015, 0.7, 0.4), randaugment, erasing 0.4, close_mosaic 10 |
| AMP / seed | True / 0 |
| Ultralytics | 8.3.128 |
| 학습 환경 | RTX 3060 12GB, Python 3.8.20, PyTorch 2.4.1 (CUDA 11.8) |

전체 설정은 [`args.yaml`](args.yaml), epoch별 기록은 [`results.csv`](results.csv)에 있습니다.
`args.yaml`의 `data` 경로는 학습 당시의 로컬 경로이며, 학습 데이터셋은 이 저장소에 포함되어 있지 않습니다.

> `optimizer: auto`로 학습해 `lr0`, `momentum`은 설정 파일에 적힌 값이 그대로 적용되지 않았습니다. 학습 로그(`results.csv`)상 학습률은 최대 약 0.01입니다.

## 학습 결과

![학습 곡선](assets/results.png)

![정규화 혼동 행렬](assets/confusion_matrix_normalized.png)

| PR curve | F1 curve |
|:---:|:---:|
| ![PR curve](assets/PR_curve.png) | ![F1 curve](assets/F1_curve.png) |

### 데이터 분포

클래스당 약 1,500~2,300개의 얼굴 박스로 구성되어 있습니다.

![라벨 분포](assets/labels.jpg)

## 파일 구성

```
├── camera.py         # 실시간 검출 프로그램
├── camera2.py        # 실시간 검출 프로그램 (개선 버전)
├── requirements.txt
├── weights/          # best.pt, last.pt
├── assets/           # 학습 결과 그래프
├── args.yaml         # 학습 설정
└── results.csv       # epoch별 지표
```

## 라이선스 참고

이 모델은 [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics)(AGPL-3.0)로 학습했습니다. 사용 시 해당 라이선스 조건을 확인하세요.
