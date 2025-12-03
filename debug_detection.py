import cv2
import numpy as np

cap = cv2.VideoCapture("sample.mp4")

if not cap.isOpened():
    print("エラー: 動画が開けません")
    exit()

print("=" * 50)
print("デバッグモード: 動いている物体を全て表示")
print("'q'キーで終了")
print("=" * 50)

frame_count = 0

# 背景差分器
back_sub = cv2.createBackgroundSubtractorMOG2(
    history=300,
    varThreshold=16,
    detectShadows=False
)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    # 背景差分
    fg_mask = back_sub.apply(frame)
    
    # ノイズ除去
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
    
    # 輪郭検出
    contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # 全ての輪郭を描画
    detected_count = 0
    for i, contour in enumerate(contours):
        area = cv2.contourArea(contour)
        
        # 小さすぎるものは除外
        if area < 5:
            continue
        
        detected_count += 1
        
        # バウンディングボックス
        x, y, w, h = cv2.boundingRect(contour)
        
        # サイズで色分け
        if 10 < area < 1000:
            color = (0, 255, 0)  # 緑：ボールサイズ
            label = f"BALL SIZE"
        else:
            color = (100, 100, 100)  # グレー：それ以外
            label = ""
        
        # 描画
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, f"Area:{int(area)}", 
                  (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 
                  0.4, color, 1)
        
        if label:
            cv2.putText(frame, label, 
                      (x, y+h+15), cv2.FONT_HERSHEY_SIMPLEX, 
                      0.5, color, 2)
    
    # 情報表示
    cv2.putText(frame, f"Frame: {frame_count}", 
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                0.8, (255, 255, 255), 2)
    
    cv2.putText(frame, f"Moving objects: {detected_count}", 
                (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 
                0.8, (255, 255, 255), 2)
    
    cv2.putText(frame, "GREEN = Ball size (10-1000px)", 
                (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 
                0.6, (0, 255, 0), 2)
    
    # マスク画像も表示
    mask_rgb = cv2.cvtColor(fg_mask, cv2.COLOR_GRAY2BGR)
    combined = np.hstack([frame, mask_rgb])
    
    cv2.imshow('Debug: Left=Result, Right=Motion Mask', combined)
    
    frame_count += 1
    
    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

print(f"\n処理完了: {frame_count}フレーム")