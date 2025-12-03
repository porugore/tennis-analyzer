import cv2

# 動画を読み込む
video_path = "sample.mp4"
cap = cv2.VideoCapture(video_path)

# 動画情報を表示
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print("=" * 50)
print("動画情報")
print("=" * 50)
print(f"FPS: {fps:.2f}")
print(f"解像度: {width}x{height}")
print(f"総フレーム数: {total_frames}")
print(f"動画の長さ: {total_frames/fps:.2f}秒")
print("=" * 50)
print("\n動画を再生します...")
print("'q'キーを押すと終了します\n")

# フレームを1枚ずつ読み込んで表示
frame_count = 0
while cap.isOpened():
    ret, frame = cap.read()
    
    if not ret:
        break
    
    # フレーム番号を表示
    cv2.putText(frame, f"Frame: {frame_count}/{total_frames}", 
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                1, (0, 255, 0), 2)
    
    # 時間を表示
    current_time = frame_count / fps
    cv2.putText(frame, f"Time: {current_time:.2f}s", 
                (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 
                1, (0, 255, 0), 2)
    
    # ウィンドウに表示
    cv2.imshow('Tennis Video', frame)
    
    frame_count += 1
    
    # 'q'キーで終了
    if cv2.waitKey(25) & 0xFF == ord('q'):
        print("\n中断されました")
        break

cap.release()
cv2.destroyAllWindows()

print(f"\n処理完了: {frame_count}フレーム処理しました")
print("=" * 50)