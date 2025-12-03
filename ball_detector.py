import cv2
from ultralytics import YOLO

# YOLOモデルを読み込む
print("YOLOモデルを読み込んでいます...")
model = YOLO('yolov8n.pt')
print("モデル読み込み完了！\n")

# 動画を読み込む
cap = cv2.VideoCapture("sample.mp4")

print("=" * 50)
print("物体検出を開始します（全ての物体を表示）")
print("'q'キーで終了")
print("=" * 50)

frame_count = 0
detected_objects = set()  # 検出された物体の種類

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    # YOLOで物体検出（信頼度を下げる）
    results = model(frame, conf=0.2, verbose=False)
    
    # 全ての検出結果を表示
    for result in results:
        boxes = result.boxes
        for box in boxes:
            # クラス名を取得
            cls = int(box.cls[0])
            class_name = model.names[cls]
            confidence = float(box.conf[0])
            
            # 検出された物体を記録
            detected_objects.add(class_name)
            
            # バウンディングボックス
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            
            # 色分け：sports ball なら黄色、それ以外は青
            if class_name == "sports ball":
                color = (0, 255, 255)  # 黄色
                thickness = 3
            else:
                color = (255, 0, 0)  # 青
                thickness = 1
            
            # 描画
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
            
            # ラベル表示
            label = f"{class_name} {confidence:.2f}"
            cv2.putText(frame, label, 
                      (x1, y1-10), 
                      cv2.FONT_HERSHEY_SIMPLEX, 
                      0.5, color, 2)
    
    # 情報表示
    cv2.putText(frame, f"Frame: {frame_count}", 
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                0.7, (255, 255, 255), 2)
    
    # 表示
    cv2.imshow('All Objects Detection', frame)
    
    frame_count += 1
    
    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

print("\n" + "=" * 50)
print(f"総フレーム数: {frame_count}")
print("\n検出された物体の種類:")
for obj in sorted(detected_objects):
    print(f"  - {obj}")
print("=" * 50)