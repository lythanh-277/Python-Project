"""
📊 VIETNAMESE SIGN LANGUAGE DATA COLLECTION
Thu thập dữ liệu cho 10 từ vựng tiếng Việt cơ bản
Sử dụng cùng cách làm như hand_landmarks.py để đảm bảo hoạt động
"""

import cv2
import mediapipe as mp
from mediapipe import solutions
from mediapipe.framework.formats import landmark_pb2
import numpy as np
import pandas as pd
import os
from datetime import datetime
from pathlib import Path

# ============================================================================
# CẤU HÌNH
# ============================================================================

# 10 từ vựng tiếng Việt cơ bản cho giao tiếp
VIETNAMESE_WORDS = [
    "xin_chào",
    "cảm_ơn", 
    "giúp_đỡ",
    "bác_sĩ",
    "cấp_cứu",
    "đau",
    "nước",
    "có",
    "không",
    "tôi"
]

FRAMES_PER_SEQUENCE = 30  # Số frame trong 1 chuỗi
FPS = 30  # Frame rate target

# ============================================================================
# HÀM HỖ TRỢ
# ============================================================================

def create_data_directories():
    """Tạo các folder cần thiết nếu chưa tồn tại"""
    directories = [
        "data/landmarks",
        "data/labels", 
        "data/raw"
    ]
    for dir_path in directories:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
        print(f"✅ Directory ready: {dir_path}")

def extract_holistic_landmarks(results):
    """
    Trích xuất landmarks từ MediaPipe Holistic
    Output Shape: [166,] = 84 (left) + 84 (right) + 16 (face key points)
    """
    landmarks_array = []
    
    # Left Hand: 21 points × 4 (x, y, z, visibility)
    if results.left_hand_landmarks:
        for landmark in results.left_hand_landmarks.landmark:
            landmarks_array.extend([landmark.x, landmark.y, landmark.z, landmark.visibility])
    else:
        landmarks_array.extend([0.0] * 84)  # 21 × 4
    
    # Right Hand: 21 points × 4
    if results.right_hand_landmarks:
        for landmark in results.right_hand_landmarks.landmark:
            landmarks_array.extend([landmark.x, landmark.y, landmark.z, landmark.visibility])
    else:
        landmarks_array.extend([0.0] * 84)
    
    # Face: 4 key points (nose, left_eye, right_eye, mouth) × 4
    face_indices = [1, 33, 263, 61]  # nose, left_eye, right_eye, mouth_center
    if results.face_landmarks and len(results.face_landmarks.landmark) >= 468:
        for idx in face_indices:
            lm = results.face_landmarks.landmark[idx]
            landmarks_array.extend([lm.x, lm.y, lm.z, lm.visibility])
    else:
        landmarks_array.extend([0.0] * 16)  # 4 × 4
    
    return np.array(landmarks_array, dtype=np.float32)

def draw_landmarks_on_frame(frame, results):
    """Vẽ landmarks lên frame để hiển thị realtime"""
    mp_drawing = solutions.drawing_utils
    mp_holistic = solutions.holistic
    
    if results.left_hand_landmarks:
        mp_drawing.draw_landmarks(
            frame, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(121, 22, 76), thickness=2),
            mp_drawing.DrawingSpec(color=(121, 44, 250), thickness=2)
        )
    
    if results.right_hand_landmarks:
        mp_drawing.draw_landmarks(
            frame, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(245, 117, 66), thickness=2),
            mp_drawing.DrawingSpec(color=(245, 66, 230), thickness=2)
        )
    
    if results.face_landmarks:
        mp_drawing.draw_landmarks(
            frame, results.face_landmarks, mp_holistic.FACEMESH_TESSELATION,
            mp_drawing.DrawingSpec(color=(80, 110, 10), thickness=1),
            mp_drawing.DrawingSpec(color=(80, 256, 121), thickness=1)
        )

def collect_vietnamese_gesture(gesture_name, sentiment_label="neutral"):
    """
    Thu thập một chuỗi gesture tiếng Việt và lưu vào disk
    
    Args:
        gesture_name: Tên cử chỉ tiếng Việt (VD: "xin_chào", "cảm_ơn")
        sentiment_label: Feeling (VD: "neutral", "affirmative", "negative")
    
    Returns:
        tuple: (landmarks_array [30, 166], success: bool)
    """
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ Lỗi: Không thể mở camera!")
        return None, False
    
    # Cấu hình camera
    cap.set(cv2.CAP_PROP_FPS, FPS)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    print(f"\n{'='*70}")
    print(f"🇻🇳 Thu thập: {gesture_name.upper()} ({sentiment_label})")
    print(f"{'='*70}")
    print(f"📌 Nhấn SPACE để bắt đầu/dừng ghi")
    print(f"📌 Nhấn Q để thoát")
    print(f"{'='*70}\n")
    
    recording = False
    frame_count = 0
    all_landmarks = []
    
    with solutions.holistic.Holistic(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as holistic:
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # Xử lý landmarks
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False
            results = holistic.process(image)
            image.flags.writeable = True
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            
            # Vẽ landmarks
            draw_landmarks_on_frame(image, results)
            
            # Flip để selfie mode
            image = cv2.flip(image, 1)
            
            # Hiển thị status
            status_text = "🔴 CHỜ BẮT ĐẦU..." if not recording else f"🟢 ĐANG GHI: {frame_count}/{FRAMES_PER_SEQUENCE}"
            status_color = (0, 0, 255) if not recording else (0, 255, 0)
            
            cv2.putText(image, status_text, (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 
                       1.0, status_color, 2)
            cv2.putText(image, f"Gesture: {gesture_name} | Sentiment: {sentiment_label}", 
                       (15, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
            cv2.putText(image, "[SPACE]=Start/Stop | [Q]=Quit", 
                       (15, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            
            cv2.imshow(f"Vietnamese Data Collection - {gesture_name}", image)
            
            # Keyboard input
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord(' '):  # SPACE
                recording = not recording
                if recording:
                    print(f"🟢 Bắt đầu ghi...")
                    frame_count = 0
                    all_landmarks = []
                else:
                    if frame_count > 0:
                        print(f"⏹️  Dừng ghi. Đã thu thập {frame_count} frames")
            
            elif key == ord('q') or key == ord('Q'):  # Q/q
                print(f"❌ Đã hủy thu thập")
                break
            
            # Ghi frames nếu đang thu thập
            if recording and frame_count < FRAMES_PER_SEQUENCE:
                landmarks = extract_holistic_landmarks(results)
                all_landmarks.append(landmarks)
                frame_count += 1
                
                if frame_count == FRAMES_PER_SEQUENCE:
                    recording = False
                    print(f"\n✅ Đã thu thập đủ {FRAMES_PER_SEQUENCE} frames!")
                    break
    
    cap.release()
    cv2.destroyAllWindows()
    
    # Kiểm tra dữ liệu
    success = len(all_landmarks) == FRAMES_PER_SEQUENCE
    
    if success:
        landmarks_array = np.array(all_landmarks, dtype=np.float32)  # Shape: [30, 166]
        print(f"💾 Data shape: {landmarks_array.shape}")
        return landmarks_array, True
    else:
        print(f"⚠️  Thu thập không đủ frames ({len(all_landmarks)}/{FRAMES_PER_SEQUENCE})")
        return None, False

def save_vietnamese_data(gesture_name, sentiment_label, landmarks_array):
    """
    Lưu landmarks vào .npy file và metadata vào .csv
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename_prefix = f"{gesture_name}_{sentiment_label}_{timestamp}"
    
    # 1. Lưu .npy file
    npy_filename = f"data/landmarks/{filename_prefix}.npy"
    np.save(npy_filename, landmarks_array)
    print(f"✅ Lưu landmarks: {npy_filename}")
    
    # 2. Lưu metadata vào CSV
    csv_path = "data/labels/vietnamese_metadata.csv"
    
    metadata = {
        "gesture": gesture_name,
        "sentiment": sentiment_label,
        "timestamp": timestamp,
        "npy_file": npy_filename,
        "shape": str(landmarks_array.shape),
        "num_frames": landmarks_array.shape[0]
    }
    
    # Thêm vào CSV (tạo mới nếu chưa tồn tại)
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        df = pd.concat([df, pd.DataFrame([metadata])], ignore_index=True)
    else:
        df = pd.DataFrame([metadata])
    
    df.to_csv(csv_path, index=False)
    print(f"✅ Lưu metadata: {csv_path}")
    
    return npy_filename

def show_collection_stats():
    """Hiển thị thống kê thu thập"""
    print("\n" + "="*70)
    print("📊 THỐNG KÊ THU THẬP TIẾNG VIỆT")
    print("="*70)
    
    csv_path = "data/labels/vietnamese_metadata.csv"
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        print(f"\n📈 Tổng mẫu: {len(df)}")
        print(f"📊 Gesture: {df['gesture'].nunique()} loại")
        print(f"😊 Sentiment:\n{df['sentiment'].value_counts()}")
        print(f"\n💾 Các file .npy được lưu tại: data/landmarks/")
        print(f"📝 Metadata tại: data/labels/vietnamese_metadata.csv")
    else:
        print("\n📊 Chưa có dữ liệu nào được thu thập")

def main():
    """Main collection loop cho tiếng Việt"""
    print("\n" + "="*70)
    print("🇻🇳 VIETNAMESE SIGN LANGUAGE DATA COLLECTION")
    print("="*70)
    print("\n🎯 Mục đích: Thu thập dữ liệu cho 10 từ vựng tiếng Việt cơ bản")
    print(f"📐 Format: [30 frames, 166 features] (.npy files)")
    print(f"📝 Danh sách từ vựng:")
    for i, word in enumerate(VIETNAMESE_WORDS, 1):
        print(f"  {i:2d}. {word}")
    print("\n💡 Mỗi từ sẽ được thu thập với 3 cảm xúc: neutral, affirmative, negative")
    
    create_data_directories()
    
    total_collected = 0
    
    for gesture in VIETNAMESE_WORDS:
        print(f"\n{'='*70}")
        print(f"🇻🇳 BẮT ĐẦU THU THẬP: {gesture.upper()}")
        print(f"{'='*70}")
        
        # Thu thập với 3 cảm xúc khác nhau
        for sentiment in ["neutral", "affirmative", "negative"]:
            print(f"\n📌 Cảm xúc: {sentiment.upper()}")
            
            landmarks_array, success = collect_vietnamese_gesture(gesture, sentiment)
            
            if success:
                # Lưu dữ liệu
                save_vietnamese_data(gesture, sentiment, landmarks_array)
                total_collected += 1
                
                # Hỏi có muốn tiếp tục với cảm xúc khác không
                if sentiment != "negative":  # Không hỏi sau cảm xúc cuối
                    cont = input(f"\n🔄 Tiếp tục thu thập {gesture} với cảm xúc khác? (y/n): ").strip().lower()
                    if cont != 'y':
                        break
            else:
                print("⚠️  Thu thập thất bại, vui lòng thử lại")
                retry = input("🔁 Thử lại cùng gesture và sentiment? (y/n): ").strip().lower()
                if retry == 'y':
                    # Thử lại cùng gesture và sentiment
                    continue
                else:
                    break
        
        # Hỏi có muốn chuyển sang gesture khác không
        if gesture != VIETNAMESE_WORDS[-1]:  # Không hỏi sau gesture cuối
            cont = input(f"\n🔄 Chuyển sang gesture khác? (y/n): ").strip().lower()
            if cont != 'y':
                break
    
    # Hiển thị thống kê cuối cùng
    show_collection_stats()
    print(f"\n✅ HOÀN THÀNH! Đã thu thập tổng cộng {total_collected} mẫu.")

if __name__ == "__main__":
    main()