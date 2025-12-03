import cv2
import numpy as np

# 動画を読み込む
cap = cv2.VideoCapture("sample.mp4")

if not cap.isOpened():
    print("エラー: 動画が開けません")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)
print("=" * 50)
print("改良版ボール検出を開始します...")
print(f"動画のFPS: {fps:.2f}")
print("'q'キーで終了")
print("=" * 50)

frame_count = 0
ball_positions = []
speeds = []
pixel_to_meter = 0.01

# 背景差分器
back_sub = cv2.createBackgroundSubtractorMOG2(
    history=500,
    varThreshold=25,  # 感度を下げる（誤検出を減らす）
    detectShadows=False
)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    # 動画を回転（必要に応じて）
    # frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    
    # グレースケール
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # ぼかし（ノイズ除去）
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # 背景差分
    fg_mask = back_sub.apply(frame)
    
    # ノイズ除去（強化）
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel, iterations=2)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)
    
    # 輪郭検出
    contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # ボール候補（厳しい条件）
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        
        # サイズフィルター（より厳しく）
        if area < 10 or area > 1000:  # ボールのサイズ範囲
            continue
        
        # バウンディングボックス
        x, y, w, h = cv2.boundingRect(contour)
        aspect_ratio = float(w) / h if h > 0 else 0
        
        # より正方形に近いもののみ
        if 0.7 < aspect_ratio < 1.3:
            
            # 円形度を計算
            perimeter = cv2.arcLength(contour, True)
            if perimeter == 0:
                continue
            
            circularity = 4 * np.pi * area / (perimeter * perimeter)
            
            # 円形に近いもののみ（0.6以上）
            if circularity > 0.6:
                M = cv2.moments(contour)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    
                    candidates.append({
                        'center': (cx, cy),
                        'area': area,
                        'circularity': circularity,
                        'bbox': (x, y, w, h)
                    })
    
    # ボールを選択（追跡ロジック）
    current_ball = None
    if candidates:
        if len(ball_positions) >= 3:  # 3フレーム以上追跡している場合
            # 前回の位置と速度から予測
            prev_pos = ball_positions[-1]['pos']
            prev_prev_pos = ball_positions[-2]['pos']
            
            # 前回の移動ベクトル
            vx = prev_pos[0] - prev_prev_pos[0]
            vy = prev_pos[1] - prev_prev_pos[1]
            
            # 予測位置
            predicted_x = prev_pos[0] + vx
            predicted_y = prev_pos[1] + vy
            
            # 予測位置に最も近いものを選択
            min_dist = float('inf')
            for ball in candidates:
                dist = np.sqrt((ball['center'][0] - predicted_x)**2 + 
                             (ball['center'][1] - predicted_y)**2)
                
                # 予測位置から近く、かつ急激に離れていない
                if dist < 100 and dist < min_dist:
                    min_dist = dist
                    current_ball = ball
        
        elif ball_positions:  # 1-2フレーム目
            # 前回の位置に最も近いもの
            prev_pos = ball_positions[-1]['pos']
            min_dist = float('inf')
            
            for ball in candidates:
                dist = np.sqrt((ball['center'][0] - prev_pos[0])**2 + 
                             (ball['center'][1] - prev_pos[1])**2)
                
                if dist < 150 and dist < min_dist:
                    min_dist = dist
                    current_ball = ball
        
        else:  # 初回
            # 最も円形度が高いもの
            current_ball = max(candidates, key=lambda x: x['circularity'])
    
    # 描画
    if current_ball:
        ball_positions.append({
            'pos': current_ball['center'],
            'frame': frame_count
        })
        
        # 速度計算
        if len(ball_positions) >= 2:
            prev = ball_positions[-2]
            curr = ball_positions[-1]
            
            dx = curr['pos'][0] - prev['pos'][0]
            dy = curr['pos'][1] - prev['pos'][1]
            distance_px = np.sqrt(dx**2 + dy**2)
            
            frame_diff = curr['frame'] - prev['frame']
            time_s = frame_diff / fps
            
            if time_s > 0 and distance_px > 0:
                distance_m = distance_px * pixel_to_meter
                speed_kmh = (distance_m / time_s) * 3.6
                
                if 5 < speed_kmh < 300:  # 異常値除外
                    speeds.append(speed_kmh)
                    cv2.putText(frame, f"Speed: {speed_kmh:.1f} km/h", 
                              (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 
                              1, (0, 255, 255), 2)
        
        # ボール描画（目立つように）
        center = current_ball['center']
        cv2.circle(frame, center, 20, (0, 255, 255), 3)
        cv2.circle(frame, center, 5, (0, 0, 255), -1)  # 中心点
        
        x, y, w, h = current_ball['bbox']
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
        cv2.putText(frame, "TRACKING", 
                  (center[0]-40, center[1]-25), 
                  cv2.FONT_HERSHEY_SIMPLEX, 
                  0.7, (0, 255, 255), 2)
        
        # 円形度を表示
        cv2.putText(frame, f"C:{current_ball['circularity']:.2f}", 
                  (center[0]-30, center[1]+30), 
                  cv2.FONT_HERSHEY_SIMPLEX, 
                  0.5, (255, 255, 255), 1)
        
        # 軌跡
        if len(ball_positions) > 1:
            for i in range(max(0, len(ball_positions)-20), len(ball_positions)-1):
                thickness = max(1, int((i - (len(ball_positions)-20)) / 5))
                cv2.line(frame, ball_positions[i]['pos'], 
                        ball_positions[i+1]['pos'], 
                        (255, 0, 0), thickness)
    
    # 候補を表示（デバッグ用）
    for cand in candidates:
        if cand != current_ball:
            cv2.circle(frame, cand['center'], 5, (150, 150, 150), 1)
            cv2.putText(frame, f"{cand['circularity']:.1f}", 
                      cand['center'], 
                      cv2.FONT_HERSHEY_SIMPLEX, 
                      0.3, (150, 150, 150), 1)
    
    # 情報表示
    cv2.putText(frame, f"Frame: {frame_count}", 
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                0.8, (255, 255, 255), 2)
    
    cv2.putText(frame, f"Candidates: {len(candidates)}", 
                (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 
                0.8, (255, 255, 255), 2)
    
    if ball_positions:
        cv2.putText(frame, f"Tracked frames: {len(ball_positions)}", 
                    (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 
                    0.8, (0, 255, 0), 2)
    
    if speeds:
        recent_speeds = speeds[-10:]
        avg = np.mean(recent_speeds)
        cv2.putText(frame, f"Avg: {avg:.1f} km/h", 
                    (10, 185), cv2.FONT_HERSHEY_SIMPLEX, 
                    0.8, (255, 255, 255), 2)
    
    # 表示
    cv2.imshow('Improved Ball Detection', frame)
    
    frame_count += 1
    
    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# 結果
print("\n" + "=" * 50)
print("分析結果")
print("=" * 50)
print(f"総フレーム数: {frame_count}")
print(f"ボール検出回数: {len(ball_positions)}")
print(f"追跡成功率: {len(ball_positions)/frame_count*100:.1f}%")

if speeds:
    print(f"\n速度統計:")
    print(f"  平均速度: {np.mean(speeds):.1f} km/h")
    print(f"  最高速度: {np.max(speeds):.1f} km/h")
    print(f"  最低速度: {np.min(speeds):.1f} km/h")
    print(f"  データ数: {len(speeds)}")
else:
    print("\n速度データが取得できませんでした")

print("=" * 50)