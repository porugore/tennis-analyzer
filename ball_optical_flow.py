import cv2
import numpy as np

cap = cv2.VideoCapture("sample.mp4")

if not cap.isOpened():
    print("エラー: 動画が開けません")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)
print("=" * 50)
print("オプティカルフローによるボール検出")
print("カメラが動く動画でも対応")
print(f"動画のFPS: {fps:.2f}")
print("'q'キーで終了")
print("=" * 50)

frame_count = 0
ball_positions = []
speeds = []
pixel_to_meter = 0.01

# 前フレームの保存用
prev_gray = None

# Lucas-Kanade法のパラメータ
lk_params = dict(
    winSize=(15, 15),
    maxLevel=2,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
)

# 追跡する特徴点
tracked_points = None

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    # グレースケール
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # ぼかし
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    
    if prev_gray is None:
        # 初フレーム：特徴点を検出
        # Shi-Tomasiコーナー検出
        feature_params = dict(
            maxCorners=100,
            qualityLevel=0.3,
            minDistance=7,
            blockSize=7
        )
        
        tracked_points = cv2.goodFeaturesToTrack(gray, mask=None, **feature_params)
        
    else:
        # 前フレームの特徴点を追跡
        if tracked_points is not None and len(tracked_points) > 0:
            # オプティカルフローで追跡
            new_points, status, error = cv2.calcOpticalFlowPyrLK(
                prev_gray, gray, tracked_points, None, **lk_params
            )
            
            if new_points is not None:
                # 追跡成功した点のみ
                good_new = new_points[status == 1]
                good_old = tracked_points[status == 1]
                
                # 移動量を計算
                movements = []
                for new, old in zip(good_new, good_old):
                    new_x, new_y = new.ravel()
                    old_x, old_y = old.ravel()
                    
                    # 移動距離
                    dist = np.sqrt((new_x - old_x)**2 + (new_y - old_y)**2)
                    
                    # 速く動いているものをボール候補とする
                    # カメラの動きは全体が同じ方向に動くが、
                    # ボールは独立して動く
                    if 5 < dist < 100:  # 適度な移動量
                        movements.append({
                            'old': (int(old_x), int(old_y)),
                            'new': (int(new_x), int(new_y)),
                            'dist': dist
                        })
                
                # ボール候補を選択
                # 最も速く動いているもの、または前回のボール位置に近いもの
                current_ball = None
                
                if movements:
                    if ball_positions:
                        # 前回のボール位置に近いもの
                        prev_ball_pos = ball_positions[-1]['pos']
                        min_dist_to_prev = float('inf')
                        
                        for mv in movements:
                            dist_to_prev = np.sqrt(
                                (mv['new'][0] - prev_ball_pos[0])**2 + 
                                (mv['new'][1] - prev_ball_pos[1])**2
                            )
                            
                            if dist_to_prev < 100 and dist_to_prev < min_dist_to_prev:
                                min_dist_to_prev = dist_to_prev
                                current_ball = mv
                    else:
                        # 最も速く動いているもの
                        current_ball = max(movements, key=lambda x: x['dist'])
                
                # ボール描画
                if current_ball:
                    ball_positions.append({
                        'pos': current_ball['new'],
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
                        
                        if time_s > 0:
                            distance_m = distance_px * pixel_to_meter
                            speed_kmh = (distance_m / time_s) * 3.6
                            
                            if 5 < speed_kmh < 300:
                                speeds.append(speed_kmh)
                                cv2.putText(frame, f"Speed: {speed_kmh:.1f} km/h", 
                                          (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 
                                          1, (0, 255, 255), 2)
                    
                    # ボール描画
                    center = current_ball['new']
                    cv2.circle(frame, center, 20, (0, 255, 255), 3)
                    cv2.circle(frame, center, 5, (0, 0, 255), -1)
                    cv2.putText(frame, "BALL", 
                              (center[0]-20, center[1]-30), 
                              cv2.FONT_HERSHEY_SIMPLEX, 
                              0.7, (0, 255, 255), 2)
                    
                    # 軌跡
                    if len(ball_positions) > 1:
                        for i in range(max(0, len(ball_positions)-30), len(ball_positions)-1):
                            cv2.line(frame, ball_positions[i]['pos'], 
                                    ball_positions[i+1]['pos'], 
                                    (255, 0, 0), 3)
                
                # 全ての動きを表示（デバッグ用）
                for mv in movements:
                    if mv != current_ball:
                        # 小さいグレーの矢印
                        cv2.arrowedLine(frame, mv['old'], mv['new'], 
                                      (100, 100, 100), 1, tipLength=0.3)
                
                # 特徴点を更新（次フレーム用）
                tracked_points = good_new.reshape(-1, 1, 2)
        
        # 特徴点が少なくなったら再検出
        if tracked_points is None or len(tracked_points) < 10:
            feature_params = dict(
                maxCorners=100,
                qualityLevel=0.3,
                minDistance=7,
                blockSize=7
            )
            tracked_points = cv2.goodFeaturesToTrack(gray, mask=None, **feature_params)
    
    # 情報表示
    cv2.putText(frame, f"Frame: {frame_count}", 
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                0.8, (255, 255, 255), 2)
    
    if tracked_points is not None:
        cv2.putText(frame, f"Tracking {len(tracked_points)} points", 
                    (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 
                    0.8, (255, 255, 255), 2)
    
    if ball_positions:
        cv2.putText(frame, f"Ball tracked: {len(ball_positions)} frames", 
                    (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 
                    0.8, (0, 255, 0), 2)
    
    if speeds:
        avg = np.mean(speeds[-10:]) if len(speeds) >= 10 else np.mean(speeds)
        cv2.putText(frame, f"Avg: {avg:.1f} km/h", 
                    (10, 185), cv2.FONT_HERSHEY_SIMPLEX, 
                    0.8, (255, 255, 255), 2)
    
    # 表示
    cv2.imshow('Optical Flow Ball Detection', frame)
    
    prev_gray = gray.copy()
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

if ball_positions:
    print(f"追跡成功率: {len(ball_positions)/frame_count*100:.1f}%")

if speeds:
    print(f"\n速度統計:")
    print(f"  平均速度: {np.mean(speeds):.1f} km/h")
    print(f"  最高速度: {np.max(speeds):.1f} km/h")
    print(f"  最低速度: {np.min(speeds):.1f} km/h")
else:
    print("\n速度データが取得できませんでした")

print("=" * 50)