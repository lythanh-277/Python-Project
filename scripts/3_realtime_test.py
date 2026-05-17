"""
════════════════════════════════════════════════════════════════════════════════
🎯 REAL-TIME SIGN LANGUAGE RECOGNITION - Live Webcam Inference
════════════════════════════════════════════════════════════════════════════════

Mục đích:
  - Bật webcam, trích xuất landmark realtime từ MediaPipe Holistic
  - Đưa vào mô hình LSTM đã train (lstm_extended.h5)
  - Dự đoán từ vựng ký hiệu và hiển thị trực tiếp trên màn hình
  
Cấu hình:
  - 15 từ vựng (đã sắp xếp alphabet để khớp LabelEncoder)
  - Sliding window 30 frames
  - Confidence threshold: 0.85
  - Real-time skeleton visualization
  
Yêu cầu:
  - TensorFlow/Keras, OpenCV, MediaPipe, NumPy
  - Model file: models/lstm_extended.h5
  - Webcam có sẵn

Cách sử dụng:
  $ python 3_realtime_test.py
  - Thực hiện cử chỉ ký hiệu
  - Bấm 'q' để thoát
  
Author: AI Engineer
Date: 2026-05-14
════════════════════════════════════════════════════════════════════════════════
"""

import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
from collections import deque
import warnings

# Suppress warnings
warnings.filterwarnings('ignore')

# ═════════════════════════════════════════════════════════════════════════════
# 🎯 CONFIGURATION
# ═════════════════════════════════════════════════════════════════════════════

# 15 từ vựng ký hiệu - SẮP XẾP THEO ALPHABET
# QUAN TRỌNG: Thứ tự này PHẢI khớp với LabelEncoder lúc train!
TARGET_WORDS = sorted([
    'hello', 'thank you', 'please', 'yes', 'no', 'help',
    'doctor', 'hospital', 'water', 'food', 'coffee',
    'school', 'student', 'work', 'time'
])

print(f"✅ Target vocabulary ({len(TARGET_WORDS)} words):")
for idx, word in enumerate(TARGET_WORDS):
    print(f"   {idx:2d}: {word}")
print()

# Đường dẫn model
MODEL_PATH = 'models/lstm_extended.h5'

# Cấu hình đầu vào
SEQUENCE_LENGTH = 30       # Số frame trong mỗi chuỗi
FEATURE_DIMENSION = 156    # Số features (landmarks)
CONFIDENCE_THRESHOLD = 0.65  # Ngưỡng tin cậy để hiển thị

# ═════════════════════════════════════════════════════════════════════════════
# 🔧 LOAD MODEL
# ═════════════════════════════════════════════════════════════════════════════

print(f"📦 Loading model from: {MODEL_PATH}")

try:
    model = tf.keras.models.load_model(MODEL_PATH)
    print(f"✅ Model loaded successfully!")
    print(f"   Input shape: {model.input_shape}")
    print(f"   Output shape: {model.output_shape}\n")
except FileNotFoundError:
    print(f"❌ ERROR: Model file not found at {MODEL_PATH}")
    print(f"   Please ensure the model file exists in the models/ directory")
    exit(1)
except Exception as e:
    print(f"❌ ERROR loading model: {str(e)}")
    exit(1)

# ═════════════════════════════════════════════════════════════════════════════
# 🎬 MEDIAPIPE SETUP
# ═════════════════════════════════════════════════════════════════════════════

print("🎬 Initializing MediaPipe Holistic...")

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

holistic = mp_holistic.Holistic(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
    static_image_mode=False
)

print("✅ MediaPipe Holistic initialized!\n")

# ═════════════════════════════════════════════════════════════════════════════
# 🧬 EXTRACT KEYPOINTS FUNCTION
# ═════════════════════════════════════════════════════════════════════════════

def extract_keypoints(results):
    """
    Trích xuất 156 landmarks từ kết quả MediaPipe Holistic.
    
    Thứ tự trích xuất (PHẢI CHÍNH XÁC):
    1. Left Hand (21 điểm × 3 tọa độ = 63 phần tử)
    2. Right Hand (21 điểm × 3 tọa độ = 63 phần tử)
    3. Pose (10 điểm từ landmark 11-20 × 3 tọa độ = 30 phần tử)
    
    Args:
        results: Kết quả từ holistic.process(image)
    
    Returns:
        np.array: Shape (156,) hoặc (156,) full zeros nếu không phát hiện
    """
    
    # ──────────────────────────────────────────────────────────────────────────
    # 1. TRỊ XẤT LEFT HAND (21 điểm, mỗi điểm có x, y, z)
    # ──────────────────────────────────────────────────────────────────────────
    if results.left_hand_landmarks:
        left_hand = np.array([
            [lm.x, lm.y, lm.z]
            for lm in results.left_hand_landmarks.landmark
        ]).flatten()  # Làm phẳng: 21 × 3 = 63 phần tử
    else:
        left_hand = np.zeros(63)  # 21 điểm × 3 tọa độ
    
    # ──────────────────────────────────────────────────────────────────────────
    # 2. TRÍCH XUẤT RIGHT HAND (21 điểm, mỗi điểm có x, y, z)
    # ──────────────────────────────────────────────────────────────────────────
    if results.right_hand_landmarks:
        right_hand = np.array([
            [lm.x, lm.y, lm.z]
            for lm in results.right_hand_landmarks.landmark
        ]).flatten()  # Làm phẳng: 21 × 3 = 63 phần tử
    else:
        right_hand = np.zeros(63)  # 21 điểm × 3 tọa độ
    
    # ──────────────────────────────────────────────────────────────────────────
    # 3. TRÍCH XUẤT POSE (10 điểm từ landmark 11-20, mỗi điểm có x, y, z)
    # ──────────────────────────────────────────────────────────────────────────
    # MediaPipe Pose có 33 landmarks, nhưng ta chỉ lấy 10 điểm quan trọng (11-20):
    # 11: Left Shoulder, 12: Right Shoulder
    # 13: Left Elbow, 14: Right Elbow
    # 15: Left Wrist, 16: Right Wrist
    # 17: Left Pinky, 18: Right Pinky
    # 19: Left Index, 20: Right Index
    if results.pose_landmarks:
        pose_selected = np.array([
            [results.pose_landmarks.landmark[i].x,
             results.pose_landmarks.landmark[i].y,
             results.pose_landmarks.landmark[i].z]
            for i in range(11, 21)  # Landmarks 11-20
        ]).flatten()  # Làm phẳng: 10 × 3 = 30 phần tử
    else:
        pose_selected = np.zeros(30)  # 10 điểm × 3 tọa độ
    
    # ──────────────────────────────────────────────────────────────────────────
    # KẾT HỢP: Left (63) + Right (63) + Pose (30) = 156
    # ──────────────────────────────────────────────────────────────────────────
    keypoints = np.concatenate([left_hand, right_hand, pose_selected])
    
    return keypoints.astype(np.float32)


# ═════════════════════════════════════════════════════════════════════════════
# 📷 MAIN REALTIME INFERENCE LOOP
# ═════════════════════════════════════════════════════════════════════════════

print("=" * 80)
print("🎥 STARTING REAL-TIME INFERENCE")
print("=" * 80)
print("✅ Camera is ON")
print("📍 Perform sign language gesture in front of camera")
print("⌨️  Press 'q' to quit\n")

# Khởi tạo camera
cap = cv2.VideoCapture(0)

# Kiểm tra camera
if not cap.isOpened():
    print("❌ ERROR: Cannot open camera!")
    exit(1)

# Cấu hình camera
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FPS, 30)

# Sliding window - lưu 30 frames gần nhất
sequence = deque(maxlen=SEQUENCE_LENGTH)

# Biến lưu dự đoán hiện tại
current_word = ""
current_confidence = 0.0
frame_count = 0

try:
    while cap.isOpened():
        ret, frame = cap.read()
        
        if not ret:
            print("❌ Failed to read frame from camera")
            break
        
        frame_count += 1
        
        # ─────────────────────────────────────────────────────────────────────
        # 1. XỬ LÝ ẢNH: Convert BGR → RGB
        # ─────────────────────────────────────────────────────────────────────
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        
        # ─────────────────────────────────────────────────────────────────────
        # 2. TRÍCH XUẤT LANDMARKS VỚI MEDIAPIPE
        # ─────────────────────────────────────────────────────────────────────
        results = holistic.process(image)
        
        # ─────────────────────────────────────────────────────────────────────
        # 3. VẼ SKELETON LÊN FRAME
        # ─────────────────────────────────────────────────────────────────────
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        
        # Vẽ pose skeleton
        if results.pose_landmarks:
            mp_drawing.draw_landmarks(
                image,
                results.pose_landmarks,
                mp_holistic.POSE_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                mp_drawing.DrawingSpec(color=(0, 200, 0), thickness=2)
            )
        
        # Vẽ left hand skeleton (xanh dương)
        if results.left_hand_landmarks:
            mp_drawing.draw_landmarks(
                image,
                results.left_hand_landmarks,
                mp_holistic.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(255, 100, 0), thickness=2, circle_radius=2),
                mp_drawing.DrawingSpec(color=(255, 150, 0), thickness=2)
            )
        
        # Vẽ right hand skeleton (đỏ)
        if results.right_hand_landmarks:
            mp_drawing.draw_landmarks(
                image,
                results.right_hand_landmarks,
                mp_holistic.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(0, 100, 255), thickness=2, circle_radius=2),
                mp_drawing.DrawingSpec(color=(0, 150, 255), thickness=2)
            )
        
        # ─────────────────────────────────────────────────────────────────────
        # 4. TRÍCH XUẤT 156 LANDMARKS
        # ─────────────────────────────────────────────────────────────────────
        keypoints = extract_keypoints(results)
        
        # ─────────────────────────────────────────────────────────────────────
        # 5. THÊM VÀO SLIDING WINDOW
        # ─────────────────────────────────────────────────────────────────────
        sequence.append(keypoints)
        
        # ─────────────────────────────────────────────────────────────────────
        # 6. DỰ ĐOÁN KHI CÓ ĐỦ 30 FRAMES
        # ─────────────────────────────────────────────────────────────────────
        if len(sequence) == SEQUENCE_LENGTH:
            # Chuyển deque thành numpy array
            input_data = np.array(list(sequence))  # Shape: (30, 156)
            
            # Thêm chiều batch (batch_size=1)
            input_data = np.expand_dims(input_data, axis=0)  # Shape: (1, 30, 156)
            
            # Dự đoán
            prediction = model.predict(input_data, verbose=0)  # Shape: (1, 15)
            
            # Lấy class có xác suất cao nhất
            pred_class = np.argmax(prediction[0])
            confidence = float(prediction[0][pred_class])
            
            # Chỉ hiển thị nếu confidence > threshold
            if confidence > CONFIDENCE_THRESHOLD:
                current_word = TARGET_WORDS[pred_class]
                current_confidence = confidence
            else:
                current_word = "?"
                current_confidence = confidence
        
        # ─────────────────────────────────────────────────────────────────────
        # 7. HIỂN THỊ KẾT QUẢ TRÊN MÀNHÌNH
        # ─────────────────────────────────────────────────────────────────────
        
        # Flip frame để hiển thị chế độ selfie (tương tự camera)
        image = cv2.flip(image, 1)
        
        # Vẽ hộp thông tin ở đầu màn hình
        box_height = 80
        cv2.rectangle(image, (0, 0), (1280, box_height), (0, 0, 0), -1)  # Hộp đen
        
        # Text: Predicted word
        if current_word != "":
            # Chọn màu dựa trên confidence
            if current_confidence > CONFIDENCE_THRESHOLD:
                color = (0, 255, 0)  # Xanh lá cây - tin cậy cao
                word_display = f"{current_word} ({current_confidence:.2%})"
            else:
                color = (0, 165, 255)  # Cam - chưa rõ ràng
                word_display = "Detecting..."
        else:
            color = (100, 100, 100)  # Xám - chưa có
            word_display = "Waiting for gesture..."
        
        cv2.putText(
            image,
            word_display,
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            color,
            2
        )
        
        # Text: Status bar
        status_text = f"Frame: {frame_count} | Sequence: {len(sequence)}/{SEQUENCE_LENGTH}"
        cv2.putText(
            image,
            status_text,
            (20, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (200, 200, 200),
            1
        )
        
        # ─────────────────────────────────────────────────────────────────────
        # 8. HIỂN THỊ FRAME
        # ─────────────────────────────────────────────────────────────────────
        cv2.imshow('🎯 Real-time Sign Language Recognition', image)
        
        # ─────────────────────────────────────────────────────────────────────
        # 9. EXIT KEY
        # ─────────────────────────────────────────────────────────────────────
        key = cv2.waitKey(10) & 0xFF
        if key == ord('q'):
            print("\n⌨️  'q' pressed - Exiting...")
            break

except KeyboardInterrupt:
    print("\n⌨️  Interrupted by user")

except Exception as e:
    print(f"\n❌ ERROR during inference: {str(e)}")
    import traceback
    traceback.print_exc()

finally:
    # ─────────────────────────────────────────────────────────────────────────
    # 10. CLEANUP
    # ─────────────────────────────────────────────────────────────────────────
    print("🔌 Cleaning up resources...")
    cap.release()
    cv2.destroyAllWindows()
    holistic.close()
    print("✅ Program terminated successfully!")
    print(f"📊 Total frames processed: {frame_count}")
