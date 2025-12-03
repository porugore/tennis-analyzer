import cv2
import mediapipe as mp

# MediaPipe初期化
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
pose = mp_pose.Pose(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# 動画を読み込む
cap = cv2.VideoCapture("sample.mp4")

print("=" * 50)
print("姿勢推定を開始します...")
print("'q'キーで終了")
print("=" * 50)

frame_count = 0
detected_count = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    # BGR → RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # 姿勢推定
    results = pose.process(rgb_frame)
    
    # 骨格を描画
    if results.pose_landmarks:
        detected_count += 1
        mp_drawing.draw_landmarks(
            frame,
            results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS,
            # 緑色で太く描画
            landmark_drawing_spec=mp_drawing.DrawingSpec(
                color=(0, 255, 0), thickness=3, circle_radius=3
            ),
            connection_drawing_spec=mp_drawing.DrawingSpec(
                color=(0, 255, 0), thickness=2
            )
        )
        # 検出成功メッセージ
        cv2.putText(frame, "POSE DETECTED!", 
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                    1, (0, 255, 0), 3)
    else:
        # 検出失敗メッセージ
        cv2.putText(frame, "No pose detected", 
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                    1, (0, 0, 255), 2)
    
    # フレーム番号
    cv2.putText(frame, f"Frame: {frame_count}", 
                (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 
                0.7, (255, 255, 255), 2)
    
    # 表示
    cv2.imshow('Pose Estimation', frame)
    
    frame_count += 1
    
    # 遅くして見やすく
    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

print("\n" + "=" * 50)
print(f"総フレーム数: {frame_count}")
print(f"姿勢検出成功: {detected_count}フレーム")
print(f"検出率: {detected_count/frame_count*100:.1f}%")
print("=" * 50)