import cv2
from ultralytics import YOLO
import numpy as np
import time
from collections import defaultdict
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg

# YOLO 모델 로드 (GPU 사용)
model = YOLO('weights/last.pt')
model.to('cuda')

# 카메라 열기
cap = cv2.VideoCapture(0)

# ✅ 해상도 Full HD(1920x1080)로 설정
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

# ✅ 프레임 속도 향상을 위한 설정
cap.set(cv2.CAP_PROP_FPS, 60)  # 높은 FPS 설정
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # 버퍼 크기 최소화로 지연 감소

# 확인용: 실제 설정된 해상도 출력
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"Camera resolution: {width} x {height}")

# ✅ Warm-up: 더미 프레임으로 CUDA 초기화 (GPU 첫 실행 지연 방지)
dummy_frame = np.zeros((height, width, 3), dtype=np.uint8)
for _ in range(3):
    _ = model(dummy_frame, imgsz=1920, verbose=False, device='cuda' if model.device.type == 'cuda' else 'cpu')

# 검출 시간 추적을 위한 변수들
detection_times = defaultdict(float)  # 각 라벨의 누적 검출 시간
current_detections = set()  # 현재 프레임에서 검출된 라벨들
last_time = time.time()
start_time = time.time()

# ✅ 성능 향상을 위한 변수들
frame_count = 0
graph_update_interval = 10  # 10프레임마다 그래프 업데이트
last_graph = None  # 마지막 그래프 캐시

def format_time(seconds):
    """초를 시:분:초 형식으로 변환"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    else:
        return f"{minutes:02d}:{secs:02d}"

def create_bar_graph(labels_data, graph_width=300, graph_height=200):
    """막대 그래프를 생성하여 OpenCV 이미지로 변환"""
    if not labels_data:
        return np.zeros((graph_height, graph_width, 3), dtype=np.uint8)
    
    # matplotlib 막대 그래프 생성
    fig, ax = plt.subplots(figsize=(3, 2))
    fig.patch.set_facecolor('black')
    ax.set_facecolor('black')
    
    # 데이터 준비
    labels = [label[:8] + '...' if len(label) > 8 else label for label, _ in labels_data]
    values = [time_val for _, time_val in labels_data]
    colors = ['#00FF00', '#FF6B6B', '#4ECDC4', '#45B7D1']
    
    # 막대 그래프 생성
    bars = ax.bar(range(len(labels)), values, 
                  color=[colors[i % len(colors)] for i in range(len(labels))])
    
    # 막대 위에 시간 값 표시 (시:분:초 형식)
    for bar, value in zip(bars, values):
        height = bar.get_height()
        time_text = format_time(value)
        ax.text(bar.get_x() + bar.get_width()/2., height + max(values) * 0.01,
                time_text, ha='center', va='bottom', color='white', fontsize=7)
    
    # 축 설정
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha='right', color='white', fontsize=8)
    ax.set_ylabel('Time (seconds)', color='white', fontsize=8)
    ax.tick_params(colors='white', labelsize=7)
    
    # Y축은 초 단위로 유지 (더 정확한 표시를 위해)
    
    # 격자 및 테두리
    ax.grid(True, alpha=0.3, color='white')
    for spine in ax.spines.values():
        spine.set_color('white')
    
    plt.tight_layout()
    
    # 그래프를 이미지로 변환
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    buf = np.frombuffer(canvas.tostring_rgb(), dtype=np.uint8)
    buf = buf.reshape(canvas.get_width_height()[::-1] + (3,))
    
    plt.close(fig)
    
    # BGR로 변환 및 크기 조정
    graph_img = cv2.cvtColor(buf, cv2.COLOR_RGB2BGR)
    graph_img = cv2.resize(graph_img, (graph_width, graph_height))
    
    return graph_img

# 실시간 감지 루프
while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Unable to read from camera.")
        break

    current_time = time.time()
    frame_duration = current_time - last_time
    last_time = current_time
    frame_count += 1
    
    # 이전 프레임에서 검출된 객체들의 시간 누적
    for label in current_detections:
        detection_times[label] += frame_duration
    
    # 현재 프레임의 검출 결과 처리
    current_detections.clear()
    
    # ✅ YOLO 모델로 감지 (성능 최적화 설정)
    results = model(frame, imgsz=1920, verbose=False, half=True, max_det=50)  # half precision, 최대 검출 수 제한

    boxes = results[0].boxes
    labels = results[0].names

    # 박스가 없어도 루프를 일정하게 유지
    if boxes is not None and len(boxes) > 0:
        for box, confidence, class_id in zip(boxes.xyxy, boxes.conf, boxes.cls):
            if confidence >= 0.70:
                x1, y1, x2, y2 = map(int, box)
                label_name = labels[int(class_id)]
                current_detections.add(label_name)

                # 라벨 텍스트
                label_text = f"{label_name} {confidence:.2f}"

                # 색상 설정
                if "male" in label_name[:4].lower():
                    color = (255, 0, 0)  # 파란색 (BGR)
                elif "female" in label_name[:6].lower():
                    color = (0, 0, 255)  # 빨간색 (BGR)
                else:
                    color = (0, 255, 0)  # 기본 초록색

                # 바운딩 박스 (테두리 두껍게 3)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)

                # 라벨 (폰트 크기 키움: 1.2, 두께 3)
                cv2.putText(frame, label_text, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)

    # 검출 시간 정보 표시
    if detection_times:
        # 누적 시간으로 정렬 (상위 4개)
        sorted_labels = sorted(detection_times.items(), key=lambda x: x[1], reverse=True)
        top_4 = sorted_labels[:4]
        others = sorted_labels[4:]
        
        y_offset = 30
        
        # 제목
        cv2.putText(frame, "Cumulative Detection Time", (10, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        y_offset += 40
        
        # 총 경과 시간 표시 (시:분:초 형식)
        total_elapsed = current_time - start_time
        total_time_text = f"Total Time: {format_time(total_elapsed)}"
        cv2.putText(frame, total_time_text, (10, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)
        y_offset += 35
        
        # ✅ 상위 4개 - 막대 그래프 표시 (성능 최적화: 10프레임마다 업데이트)
        if top_4:
            if frame_count % graph_update_interval == 0 or last_graph is None:
                last_graph = create_bar_graph(top_4, graph_width=350, graph_height=220)
            
            graph_img = last_graph
            
            # 그래프를 프레임에 삽입
            graph_x, graph_y = 10, y_offset
            graph_h, graph_w = graph_img.shape[:2]
            
            if graph_y + graph_h < height and graph_x + graph_w < width:
                # 반투명 배경 추가
                overlay = frame.copy()
                cv2.rectangle(overlay, (graph_x-5, graph_y-5), 
                             (graph_x + graph_w + 5, graph_y + graph_h + 5), 
                             (0, 0, 0), -1)
                cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
                
                # 그래프 삽입
                frame[graph_y:graph_y + graph_h, graph_x:graph_x + graph_w] = graph_img
            
            y_offset += graph_h + 30
        
        # 나머지 라벨들 - 텍스트로 표시 (시:분:초 형식)
        if others:
            cv2.putText(frame, "Other Labels:", (10, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            y_offset += 25
            
            for label, total_time in others:
                time_text = f"{label}: {format_time(total_time)}"
                cv2.putText(frame, time_text, (10, y_offset), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
                y_offset += 18
                
                # 화면 하단에 도달하면 중단
                if y_offset > height - 50:
                    remaining_count = len(others) - others.index((label, total_time)) - 1
                    if remaining_count > 0:
                        cv2.putText(frame, f"... and {remaining_count} more", (10, y_offset), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 100, 100), 1)
                    break

    # FPS 표시 (우상단)
    fps_text = f"FPS: {1.0/frame_duration:.1f}" if frame_duration > 0 else "FPS: --"
    cv2.putText(frame, fps_text, (width-150, 30), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

    # 프레임 표시
    cv2.imshow('YOLO Detection with Cumulative Time Tracking', frame)

    # ✅ 키 입력 확인 최적화 (지연 최소화)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break

# 정리
cap.release()
cv2.destroyAllWindows()

# 최종 결과 출력 (시:분:초 형식)
print("\n=== Final Cumulative Detection Time Summary ===")
if detection_times:
    sorted_final = sorted(detection_times.items(), key=lambda x: x[1], reverse=True)
    total_session_time = time.time() - start_time
    print(f"Total Session Time: {format_time(total_session_time)}")
    print("-" * 50)
    
    for i, (label, total_time) in enumerate(sorted_final, 1):
        percentage = (total_time / total_session_time) * 100
        print(f"{i}. {label}: {format_time(total_time)} ({percentage:.1f}%)")
else:
    print("No objects detected during the session.")
    
print(f"\nUsed Device: {model.device}")