import cv2
import mediapipe as mp
from mediapipe import solutions
import numpy as np
import pandas as pd
import os
from datetime import datetime

# Khởi tạo MediaPipe Holistic
mp_holistic = solutions.holistic
mp_drawing = solutions.drawing_utils

def draw_landmarks(image, results):
    """Vẽ các landmarks trên hình ảnh"""
    if results.left_hand_landmarks:
        mp_drawing.draw_landmarks(
            image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS, 
            mp_drawing.DrawingSpec(color=(121,22,76), thickness=2, circle_radius=4),
            mp_drawing.DrawingSpec(color=(121,44,250), thickness=2, circle_radius=2)
        )
    
    if results.right_hand_landmarks:
        mp_drawing.draw_landmarks(
            image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS, 
            mp_drawing.DrawingSpec(color=(245,117,66), thickness=2, circle_radius=4),
            mp_drawing.DrawingSpec(color=(245,66,230), thickness=2, circle_radius=2)
        )

def extract_landmarks_as_flat_array(results):
    """
    Trích xuất tất cả landmarks thành mảng phẳng (flattened)
    Format: [left_x1, left_y1, left_z1, left_conf1, left_x2, ..., right_x1, right_y1, ...]
    """
    data = []
    
    # Left hand (21 points × 4 values = 84 values)
    if results.left_hand_landmarks:
        for lm in results.left_hand_landmarks.landmark:
            data.extend([lm.x, lm.y, lm.z, lm.visibility])
    else:
        data.extend([0] * 84)  # Giá trị mặc định nếu không phát hiện được
    
    # Right hand (21 points × 4 values = 84 values)
    if results.right_hand_landmarks:
        for lm in results.right_hand_landmarks.landmark:
            data.extend([lm.x, lm.y, lm.z, lm.visibility])
    else:
        data.extend([0] * 84)
    
    return data

def save_landmarks_to_csv(gesture_name, num_frames=30):
    """
    Thu thập dữ liệu landmarks và lưu vào CSV
    
    Args:
        gesture_name: Tên cử chỉ (VD: "hello", "thank_you", "sorry")
        num_frames: Số frame cần thu thập
    """
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ Lỗi: Không thể mở camera!")
        return
    
    # Tạo thư mục data nếu chưa tồn tại
    if not os.path.exists("data"):
        os.makedirs("data")
    
    # Tạo tên file theo timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"data/{gesture_name}_{timestamp}.csv"
    
    # Tạo danh sách tên cột
    columns = []
    for hand in ["left_hand", "right_hand"]:
        for point in range(21):
            columns.extend([f"{hand}_point{point}_x", f"{hand}_point{point}_y", 
                          f"{hand}_point{point}_z", f"{hand}_point{point}_conf"])
    
    data_list = []
    frame_count = 0
    
    print(f"\n📍 Thu thập dữ liệu cho cử chỉ: {gesture_name.upper()}")
    print(f"📊 Cần thu thập: {num_frames} frames")
    print(f"💾 Lưu vào: {filename}")
    print("⏱️  Nhấn 'SPACE' để bắt đầu thu thập")
    print("❌ Nhấn 'q' để thoát\n")
    
    recording = False
    
    with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # Xử lý hình ảnh
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False
            results = holistic.process(image)
            image.flags.writeable = True
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            
            # Vẽ landmarks
            draw_landmarks(image, results)
            image = cv2.flip(image, 1)
            
            # Hiển thị trạng thái
            status = "🔴 Chờ..." if not recording else f"🟢 Thu thập... {frame_count}/{num_frames}"
            cv2.putText(image, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255 if recording else 0, 255), 2)
            cv2.putText(image, "SPACE=Start/Stop, q=Quit", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Hiển thị số frame nếu đang thu thập
            if recording:
                cv2.putText(image, f"Frame: {frame_count}/{num_frames}", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            cv2.imshow(f"Collecting: {gesture_name}", image)
            
            key = cv2.waitKey(10) & 0xFF
            
            if key == ord(' '):  # SPACE - bắt đầu/dừng thu thập
                recording = not recording
                if recording:
                    frame_count = 0
                    data_list = []
                    print(f"🟢 Bắt đầu thu thập...")
                else:
                    print(f"🛑 Dừng thu thập. Đã thu thập {frame_count} frames")
            
            elif key == ord('q'):  # q - thoát
                break
            
            # Thu thập dữ liệu nếu đang ghi
            if recording and frame_count < num_frames:
                landmarks_data = extract_landmarks_as_flat_array(results)
                data_list.append(landmarks_data)
                frame_count += 1
                
                if frame_count == num_frames:
                    recording = False
                    print(f"✅ Đã thu thập đủ {num_frames} frames")
                    break
    
    cap.release()
    cv2.destroyAllWindows()
    
    # Lưu vào CSV
    if data_list:
        df = pd.DataFrame(data_list, columns=columns)
        df.to_csv(filename, index=False)
        print(f"\n✅ Lưu thành công: {filename}")
        print(f"📊 Shape: {df.shape} (frames x features)")
        return filename
    else:
        print("\n❌ Không có dữ liệu để lưu!")
        return None

def main():
    print("\n" + "="*60)
    print("📊 HAND LANDMARKS DATA COLLECTION")
    print("="*60)
    print("\nHướng dẫn:")
    print("1. Chương trình sẽ yêu cầu tên cử chỉ (VD: hello, sorry, thank_you)")
    print("2. Nhấn SPACE để bắt đầu và dừng thu thập")
    print("3. Thu thập mỗi cử chỉ 30 frames (khoảng 1 giây)")
    print("4. Dữ liệu sẽ lưu vào thư mục 'data/'")
    print("\nGợi ý cử chỉ:")
    print("  - hello, goodbye, thank_you, sorry, yes, no")
    print("  - love, ok, peace, stop, help, please")
    print("="*60)
    
    while True:
        gesture = input("\n🤟 Nhập tên cử chỉ (hoặc 'q' để thoát): ").strip().lower()
        
        if gesture == 'q':
            print("\n👋 Tạm biệt!")
            break
        
        if not gesture:
            print("❌ Vui lòng nhập tên cử chỉ!")
            continue
        
        # Hỏi số lượng frames
        try:
            num_frames = int(input("📊 Số frames cần thu thập (mặc định 30): ") or "30")
            if num_frames <= 0:
                print("❌ Số frames phải > 0!")
                continue
        except ValueError:
            print("❌ Vui lòng nhập số hợp lệ!")
            continue
        
        # Thu thập dữ liệu
        save_landmarks_to_csv(gesture, num_frames)
        
        repeat = input("\n🔄 Tiếp tục? (y/n): ").strip().lower()
        if repeat != 'y':
            print("\n👋 Cảm ơn bạn đã sử dụng!")
            break

if __name__ == "__main__":
    main()
