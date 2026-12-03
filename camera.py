"""웹캠 실시간 얼굴 성별·연령대 검출 + 라벨별 누적 검출 시간 표시 (종료: q)"""
import time
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from ultralytics import YOLO

MODEL_PATH = Path(__file__).resolve().parent / "weights" / "last.pt"
IMG_SIZE = 1920              # 추론 입력 크기
CONF_THRESHOLD = 0.70        # 이 신뢰도 이상만 표시
GRAPH_UPDATE_INTERVAL = 10   # 그래프는 10프레임마다 갱신 (속도 향상)
WINDOW_NAME = "YOLO Detection with Cumulative Time Tracking"


def format_time(seconds):
    """초를 분:초 또는 시:분:초 형식으로 변환"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def create_bar_graph(labels_data, graph_width=350, graph_height=220):
    """(라벨, 누적 시간) 목록으로 막대 그래프를 그려 OpenCV 이미지로 변환"""
    # 'female-20~24' -> 'female' / '20~24' 두 줄로 표시해 라벨 전체가 보이게 함
    labels = [label.replace("-", "\n", 1) for label, _ in labels_data]
    values = [seconds for _, seconds in labels_data]
    colors = ["#00FF00", "#FF6B6B", "#4ECDC4", "#45B7D1"]

    fig, ax = plt.subplots(figsize=(3.5, 2.2), dpi=100)
    fig.patch.set_facecolor("black")
    ax.set_facecolor("black")

    bars = ax.bar(range(len(labels)), values, color=colors[:len(labels)])
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(values) * 0.01,
                format_time(value), ha="center", va="bottom", color="white", fontsize=7)

    ax.set_ylim(0, max(values) * 1.15 or 1)  # 막대 위 시간 글자가 들어갈 여백
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, color="white", fontsize=8)
    ax.set_ylabel("Time (seconds)", color="white", fontsize=8)
    ax.tick_params(colors="white", labelsize=7)
    ax.grid(True, alpha=0.3, color="white")
    for spine in ax.spines.values():
        spine.set_color("white")
    plt.tight_layout()

    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    buf = np.frombuffer(canvas.tostring_rgb(), dtype=np.uint8)
    buf = buf.reshape(canvas.get_width_height()[::-1] + (3,))
    plt.close(fig)

    graph_img = cv2.cvtColor(buf, cv2.COLOR_RGB2BGR)
    return cv2.resize(graph_img, (graph_width, graph_height))


def draw_detections(frame, result):
    """검출 박스를 그리고, 이번 프레임에서 검출된 라벨 집합을 반환"""
    detected = set()
    for box, confidence, class_id in zip(result.boxes.xyxy, result.boxes.conf, result.boxes.cls):
        if confidence < CONF_THRESHOLD:
            continue
        x1, y1, x2, y2 = map(int, box)
        label = result.names[int(class_id)]
        detected.add(label)

        color = (0, 0, 255) if label.startswith("female") else (255, 0, 0)  # BGR: 여성 빨강, 남성 파랑
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
        cv2.putText(frame, f"{label} {confidence:.2f}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
    return detected


def draw_panel(frame, ranking, elapsed, graph_img):
    """화면 왼쪽에 총 시간, 상위 4개 그래프, 나머지 라벨 목록을 표시"""
    height, width = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX

    y = 30
    cv2.putText(frame, "Cumulative Detection Time", (10, y), font, 0.8, (255, 255, 255), 2)
    y += 40
    cv2.putText(frame, f"Total Time: {format_time(elapsed)}", (10, y), font, 0.6, (200, 200, 200), 2)
    y += 35

    graph_h, graph_w = graph_img.shape[:2]
    if y + graph_h < height and 10 + graph_w < width:
        overlay = frame.copy()  # 반투명 배경
        cv2.rectangle(overlay, (5, y - 5), (15 + graph_w, y + graph_h + 5), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        frame[y:y + graph_h, 10:10 + graph_w] = graph_img
    y += graph_h + 30

    others = ranking[4:]
    if not others:
        return
    cv2.putText(frame, "Other Labels:", (10, y), font, 0.5, (200, 200, 200), 1)
    y += 25
    for i, (label, seconds) in enumerate(others):
        cv2.putText(frame, f"{label}: {format_time(seconds)}", (10, y), font, 0.4, (150, 150, 150), 1)
        y += 18
        if y > height - 50:  # 화면 하단에 도달하면 남은 개수만 표시
            remaining = len(others) - i - 1
            if remaining > 0:
                cv2.putText(frame, f"... and {remaining} more", (10, y), font, 0.4, (100, 100, 100), 1)
            break


def main():
    model = YOLO(str(MODEL_PATH))
    model.to("cuda")

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    cap.set(cv2.CAP_PROP_FPS, 60)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # 버퍼를 최소화해 지연 감소
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Camera resolution: {width} x {height}")

    # 첫 추론 지연을 막기 위한 CUDA 워밍업
    dummy_frame = np.zeros((height, width, 3), dtype=np.uint8)
    for _ in range(3):
        model(dummy_frame, imgsz=IMG_SIZE, half=True, verbose=False)

    detection_times = defaultdict(float)  # 라벨별 누적 검출 시간(초)
    current_detections = set()
    graph_img = None
    frame_count = 0
    start_time = last_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Unable to read from camera.")
            break

        now = time.time()
        frame_duration = now - last_time
        last_time = now
        frame_count += 1

        # 직전 프레임에서 검출된 라벨에 경과 시간을 누적
        for label in current_detections:
            detection_times[label] += frame_duration

        result = model(frame, imgsz=IMG_SIZE, half=True, max_det=50, verbose=False)[0]
        current_detections = draw_detections(frame, result)

        if detection_times:
            ranking = sorted(detection_times.items(), key=lambda x: x[1], reverse=True)
            if graph_img is None or frame_count % GRAPH_UPDATE_INTERVAL == 0:
                graph_img = create_bar_graph(ranking[:4])
            draw_panel(frame, ranking, now - start_time, graph_img)

        fps_text = f"FPS: {1.0 / frame_duration:.1f}" if frame_duration > 0 else "FPS: --"
        cv2.putText(frame, fps_text, (width - 150, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        cv2.imshow(WINDOW_NAME, frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

    # 최종 요약
    print("\n=== Final Cumulative Detection Time Summary ===")
    if detection_times:
        total = time.time() - start_time
        print(f"Total Session Time: {format_time(total)}")
        print("-" * 50)
        ranking = sorted(detection_times.items(), key=lambda x: x[1], reverse=True)
        for i, (label, seconds) in enumerate(ranking, 1):
            print(f"{i}. {label}: {format_time(seconds)} ({seconds / total * 100:.1f}%)")
    else:
        print("No objects detected during the session.")
    print(f"\nUsed Device: {model.device}")


if __name__ == "__main__":
    main()
