import cv2
from ultralytics import YOLO
import numpy as np

# ==============================
# 設定
# ==============================
print("YOLOモデルを読み込んでいます...")
model = YOLO('yolov8n.pt')  # 🔹 軽量モデル（高速）
print("モデル読み込み完了！\n")

video_path = "sample.mp4"
cap = cv2.VideoCapture(video_path)

fps = cap.get(cv2.CAP_PROP_FPS)
print(f"FPS: {fps:.2f}")

frame_count = 0
ball_positions = []
speeds = []
last_center = None

# ピクセル→メートル換算（後で実測に合わせて調整）
pixel_to_meter = 0.01

print("=" * 40)
print("ボール速度計算を開始します")
print("（qキーで終了）")
print("=" * 40)

# ==============================
# メインループ
# ==============================
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # 🔹 フレームを間引いて高速化（3フレームに1回だけ解析）
    if frame_count % 3 != 0:
        frame_count += 1
        continue

    frame_count += 1
    current_ball = None
    max_area = 0

    # ==============================
    # ① YOLOによる検出
    # ==============================
    results = model(frame, conf=0.15, imgsz=1280, verbose=False)

    for result in results:
        for box in result.boxes:
            cls = int(box.cls[0])
            class_name = model.names[cls]

            if class_name == "sports ball":
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                w, h = x2 - x1, y2 - y1
                area = w * h

                # 🔹 小さすぎる・大きすぎる検出は除外
                if area < 50 or area > 3000:
                    continue

                cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)

                # 最も大きいボールを選択（信頼度が高い）
                if area > max_area:
                    max_area = area
                    current_ball = {'center': (cx, cy), 'box': (int(x1), int(y1), int(x2), int(y2))}

    # ==============================
    # ② YOLOで見つからない場合は前回位置を維持
    # ==============================
    if current_ball:
        last_center = current_ball['center']
        ball_positions.append({'pos': current_ball['center'], 'frame': frame_count})
    elif last_center:
        current_ball = {'center': last_center, 'box': (last_center[0]-5, last_center[1]-5, last_center[0]+5, last_center[1]+5)}

    # ==============================
    # ③ 速度計算
    # ==============================
    if len(ball_positions) >= 2:
        prev = ball_positions[-2]
        curr = ball_positions[-1]

        dx = curr['pos'][0] - prev['pos'][0]
        dy = curr['pos'][1] - prev['pos'][1]
        distance_px = np.sqrt(dx**2 + dy**2)

        frame_diff = curr['frame'] - prev['frame']
        time_s = frame_diff / fps

        if time_s > 0:
            distance_m = distance_px * pixel_to_meter
            speed_ms = distance_m / time_s
            speed_kmh = speed_ms * 3.6

            # 異常値（300km/h以上）は除外
            if speed_kmh < 300:
                speeds.append(speed_kmh)
                cv2.putText(frame, f"Speed: {speed_kmh:.1f} km/h", (10, 120),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 3)

    # ==============================
    # ④ 描画
    # ==============================
    if current_ball:
        cx, cy = current_ball['center']
        x1, y1, x2, y2 = current_ball['box']
        cv2.circle(frame, (cx, cy), 10, (0, 255, 255), 3)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # 情報表示
    cv2.putText(frame, f"Frame: {frame_count}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    if speeds:
        avg_speed = np.mean(speeds)
        max_speed = np.max(speeds)
        cv2.putText(frame, f"Avg: {avg_speed:.1f} km/h", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"Max: {max_speed:.1f} km/h", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # 表示
    cv2.imshow("Fast Tennis Ball Tracker", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# ==============================
# 結果まとめ
# ==============================
print("\n=== 分析結果 ===")
print(f"総フレーム数: {frame_count}")
print(f"ボール検出回数: {len(ball_positions)}")
if speeds:
    print(f"平均速度: {np.mean(speeds):.1f} km/h")
    print(f"最高速度: {np.max(speeds):.1f} km/h")
    print(f"最低速度: {np.min(speeds):.1f} km/h")
else:
    print("速度データが取得できませんでした。")
