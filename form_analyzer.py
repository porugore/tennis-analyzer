import cv2
import mediapipe as mp
import numpy as np
import matplotlib.pyplot as plt

# 日本語フォント設定（グラフ用）
import matplotlib
matplotlib.rcParams['font.family'] = 'MS Gothic'

# MediaPipe初期化
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
pose = mp_pose.Pose(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# 動画を読み込む
cap = cv2.VideoCapture("sample.mp4")

if not cap.isOpened():
    print("エラー: 動画が開けません")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)
print("=" * 50)
print("テニスフォーム分析アプリ")
print(f"動画のFPS: {fps:.2f}")
print("'q'キーで終了")
print("=" * 50)

frame_count = 0
detected_count = 0

# 統計データ
shoulder_angles = []
hip_angles = []
swing_frames = []
right_hand_heights = []

def calculate_angle(point1, point2, point3):
    """3点から角度を計算"""
    a = np.array([point1.x, point1.y])
    b = np.array([point2.x, point2.y])
    c = np.array([point3.x, point3.y])
    
    ba = a - b
    bc = c - b
    
    cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    angle = np.arccos(np.clip(cosine_angle, -1.0, 1.0))
    
    return np.degrees(angle)

def detect_swing(landmarks, frame_height):
    """スイング動作を検出"""
    right_wrist = landmarks[mp_pose.PoseLandmark.RIGHT_WRIST]
    right_shoulder = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER]
    
    if right_wrist.y < right_shoulder.y:
        return True, right_wrist.y * frame_height
    
    return False, right_wrist.y * frame_height

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    # ★★★ ここで動画を90度回転（縦向きに） ★★★
    frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    
    frame_height, frame_width = frame.shape[:2]
    
    # 画面サイズに合わせてリサイズ
    max_height = 1080  # 表示する最大の高さ
    if frame_height > max_height:
        scale = max_height / frame_height
        new_width = int(frame_width * scale)
        new_height = int(frame_height * scale)
        frame = cv2.resize(frame, (new_width, new_height))
        frame_height, frame_width = frame.shape[:2]
    
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb_frame)
    
    if results.pose_landmarks:
        detected_count += 1
        landmarks = results.pose_landmarks.landmark
        
        # 骨格を描画
        mp_drawing.draw_landmarks(
            frame,
            results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS,
            landmark_drawing_spec=mp_drawing.DrawingSpec(
                color=(0, 255, 0), thickness=2, circle_radius=3
            ),
            connection_drawing_spec=mp_drawing.DrawingSpec(
                color=(0, 255, 0), thickness=2
            )
        )
        
        # 肩の角度
        left_shoulder = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER]
        right_shoulder = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER]
        
        shoulder_angle = np.degrees(np.arctan2(
            right_shoulder.y - left_shoulder.y,
            right_shoulder.x - left_shoulder.x
        ))
        shoulder_angles.append(abs(shoulder_angle))
        
        # 腰の角度
        left_hip = landmarks[mp_pose.PoseLandmark.LEFT_HIP]
        right_hip = landmarks[mp_pose.PoseLandmark.RIGHT_HIP]
        
        hip_angle = np.degrees(np.arctan2(
            right_hip.y - left_hip.y,
            right_hip.x - left_hip.x
        ))
        hip_angles.append(abs(hip_angle))
        
        # 肘の角度
        right_shoulder_lm = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER]
        right_elbow = landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW]
        right_wrist = landmarks[mp_pose.PoseLandmark.RIGHT_WRIST]
        
        elbow_angle = calculate_angle(right_shoulder_lm, right_elbow, right_wrist)
        
        # スイング検出
        is_swinging, hand_height = detect_swing(landmarks, frame_height)
        right_hand_heights.append(hand_height)
        
        if is_swinging:
            swing_frames.append(frame_count)
            cv2.putText(frame, "SWING!", 
                      (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 
                      1, (0, 0, 255), 3)
        
        # データを画面に表示（英語）
        cv2.putText(frame, f"Shoulder: {abs(shoulder_angle):.1f}deg", 
                  (10, frame_height - 120), cv2.FONT_HERSHEY_SIMPLEX, 
                  0.6, (255, 255, 255), 2)
        
        cv2.putText(frame, f"Hip: {abs(hip_angle):.1f}deg", 
                  (10, frame_height - 90), cv2.FONT_HERSHEY_SIMPLEX, 
                  0.6, (255, 255, 255), 2)
        
        cv2.putText(frame, f"Elbow: {elbow_angle:.1f}deg", 
                  (10, frame_height - 60), cv2.FONT_HERSHEY_SIMPLEX, 
                  0.6, (255, 255, 255), 2)
        
        cv2.putText(frame, "POSE DETECTED", 
                  (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                  0.8, (0, 255, 0), 2)
    else:
        cv2.putText(frame, "No pose", 
                  (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                  0.8, (0, 0, 255), 2)
    
    cv2.putText(frame, f"Frame: {frame_count}", 
                (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 
                0.7, (255, 255, 255), 2)
    
    cv2.imshow('Tennis Form Analysis', frame)
    
    frame_count += 1
    
    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

print("\n" + "=" * 50)
print("分析結果")
print("=" * 50)
print(f"総フレーム数: {frame_count}")
print(f"姿勢検出成功: {detected_count}フレーム")
print(f"検出率: {detected_count/frame_count*100:.1f}%")

if shoulder_angles and hip_angles:
    print("\nグラフを生成中...")
    
    fig = plt.figure(figsize=(14, 10))
    
    # 1. 右手の動き
    ax1 = plt.subplot(3, 2, 1)
    hand_y = [frame_height - h for h in right_hand_heights]
    ax1.plot(hand_y, color='#FF6B6B', linewidth=2)
    ax1.set_title('右手の動き（スイング検出）', fontsize=12, fontweight='bold')
    ax1.set_xlabel('フレーム番号')
    ax1.set_ylabel('高さ')
    ax1.grid(True, alpha=0.3)
    
    if swing_frames:
        swing_count = 1
        prev_frame = swing_frames[0]
        for sf in swing_frames[1:]:
            if sf - prev_frame > 10:
                swing_count += 1
            prev_frame = sf
        
        for sf in swing_frames:
            if sf < len(hand_y):
                ax1.axvline(x=sf, color='orange', alpha=0.5, linewidth=1)
        
        ax1.plot([], [], color='orange', linewidth=2, label=f'スイング: {swing_count}回')
        ax1.legend()
    
    # 2. 肩の回転
    ax2 = plt.subplot(3, 2, 2)
    window = 5
    shoulder_smooth = np.convolve(shoulder_angles, np.ones(window)/window, mode='valid')
    ax2.plot(shoulder_smooth, color='#4ECDC4', linewidth=2)
    ax2.axhline(y=np.mean(shoulder_angles), color='red', linestyle='--', 
                label=f'平均: {np.mean(shoulder_angles):.1f}度')
    ax2.set_title('肩の回転角度', fontsize=12, fontweight='bold')
    ax2.set_xlabel('フレーム番号')
    ax2.set_ylabel('角度（度）')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. 腰の回転
    ax3 = plt.subplot(3, 2, 3)
    hip_smooth = np.convolve(hip_angles, np.ones(window)/window, mode='valid')
    ax3.plot(hip_smooth, color='#95E1D3', linewidth=2)
    ax3.axhline(y=np.mean(hip_angles), color='red', linestyle='--', 
                label=f'平均: {np.mean(hip_angles):.1f}度')
    ax3.set_title('腰の回転角度', fontsize=12, fontweight='bold')
    ax3.set_xlabel('フレーム番号')
    ax3.set_ylabel('角度（度）')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. フォームの安定性
    ax4 = plt.subplot(3, 2, 4)
    shoulder_changes = [abs(shoulder_angles[i] - shoulder_angles[i-1]) 
                       for i in range(1, len(shoulder_angles))]
    ax4.plot(shoulder_changes, color='#F38181', linewidth=1, alpha=0.7)
    ax4.axhline(y=np.mean(shoulder_changes), color='blue', linestyle='--', 
                label=f'平均: {np.mean(shoulder_changes):.1f}度')
    ax4.set_title('フォームの安定性（低いほど良い）', fontsize=12, fontweight='bold')
    ax4.set_xlabel('フレーム番号')
    ax4.set_ylabel('変化量（度）')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    stability_score = max(0, 100 - np.mean(shoulder_changes) * 5)
    ax4.text(0.02, 0.95, f'スコア: {stability_score:.0f}/100', 
            transform=ax4.transAxes, fontsize=10, 
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
            verticalalignment='top')
    
    # 5. サマリー
    ax5 = plt.subplot(3, 2, 5)
    ax5.axis('off')
    
    swing_count = 0
    if swing_frames:
        swing_count = 1
        for i in range(1, len(swing_frames)):
            if swing_frames[i] - swing_frames[i-1] > 10:
                swing_count += 1
    
    summary_text = f"""
    ANALYSIS SUMMARY
    
    Total Frames:     {frame_count}
    Pose Detected:    {detected_count} ({detected_count/frame_count*100:.1f}%)
    Swing Count:      {swing_count}
    
    Shoulder Rotation:
      Avg: {np.mean(shoulder_angles):.1f} deg
      Max: {np.max(shoulder_angles):.1f} deg
       
    Hip Rotation:
      Avg: {np.mean(hip_angles):.1f} deg
      Max: {np.max(hip_angles):.1f} deg
       
    Stability Score:  {stability_score:.0f}/100
    """
    
    ax5.text(0.1, 1.5, summary_text, transform=ax5.transAxes, 
            fontsize=11, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))
    
    # 6. レーダーチャート
    ax6 = plt.subplot(3, 2, 6, projection='polar')
    categories = ['安定性', '肩の回転', '腰の回転', 'スイング']
    scores = [
        stability_score,
        min(100, np.mean(shoulder_angles) * 2),
        min(100, np.mean(hip_angles) * 2),
        min(100, swing_count * 20)
    ]
    
    angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
    scores += scores[:1]
    angles += angles[:1]
    
    ax6.plot(angles, scores, 'o-', linewidth=2, color='#FF6B6B')
    ax6.fill(angles, scores, alpha=0.25, color='#FF6B6B')
    ax6.set_xticks(angles[:-1])
    ax6.set_xticklabels(categories, size=9)
    ax6.set_ylim(0, 100)
    ax6.set_title('総合評価', fontsize=12, fontweight='bold', pad=20)
    ax6.grid(True)
    
    overall_score = np.mean(scores[:-1])
    
    if overall_score >= 80:
        comment = "素晴らしい"
    elif overall_score >= 60:
        comment = "良好"
    elif overall_score >= 40:
        comment = "標準的"
    else:
        comment = "要改善"
    
    ax6.text(0, -0.50, f'総合: {overall_score:.0f}/100\n{comment}', 
            ha='center', transform=ax6.transAxes, fontsize=11,
            bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.5))
    
    plt.subplots_adjust(hspace=0.9, wspace=0.3, bottom=0.1, top=0.95)
    plt.savefig('form_analysis.png', dpi=150, bbox_inches='tight')
    print("✅ グラフ保存: form_analysis.png")
    plt.show()

# ターミナル表示
print("\n" + "=" * 50)
print("📊 詳細結果")
print("=" * 50)

if swing_frames:
    swing_count = 1
    for i in range(1, len(swing_frames)):
        if swing_frames[i] - swing_frames[i-1] > 10:
            swing_count += 1
    print(f"🎾 スイング回数: {swing_count}回")

if shoulder_angles:
    print(f"\n💪 肩の回転:")
    print(f"   平均: {np.mean(shoulder_angles):.1f}度")
    print(f"   最大: {np.max(shoulder_angles):.1f}度")

if hip_angles:
    print(f"\n🦴 腰の回転:")
    print(f"   平均: {np.mean(hip_angles):.1f}度")
    print(f"   最大: {np.max(hip_angles):.1f}度")

if shoulder_angles:
    shoulder_changes = [abs(shoulder_angles[i] - shoulder_angles[i-1]) 
                       for i in range(1, len(shoulder_angles))]
    stability_score = max(0, 100 - np.mean(shoulder_changes) * 5)
    print(f"\n📊 安定性: {stability_score:.0f}/100点")

print("=" * 50)
print("\n🎉 分析完了！")