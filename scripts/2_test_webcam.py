"""
════════════════════════════════════════════════════════════════════════════════
🎥 REAL-TIME WEBCAM TEST - SENTENCE BUILDER (ONNX VERSION)
════════════════════════════════════════════════════════════════════════════════
"""
import sys
import warnings
warnings.filterwarnings('ignore')

# ═════════════════════════════════════════════════════════════════════════════
# 🪄 BÙA TÀNG HÌNH & VÁ LỖI PROTOBUF (TRÁNH XUNG ĐỘT TENSORFLOW)
# ═════════════════════════════════════════════════════════════════════════════
sys.modules['tensorflow'] = None 
from google.protobuf import symbol_database as _symbol_database
if not hasattr(_symbol_database.SymbolDatabase, 'GetPrototype'):
    def _GetPrototype(self, descriptor):
        from google.protobuf import message_factory
        return message_factory.GetMessageClass(descriptor)
    _symbol_database.SymbolDatabase.GetPrototype = _GetPrototype

import cv2
import numpy as np
import onnxruntime as ort
import mediapipe as mp
from collections import deque

# ═════════════════════════════════════════════════════════════════════════════
# 🎯 CẤU HÌNH TỪ VỰNG & GIAO DIỆN
# ═════════════════════════════════════════════════════════════════════════════
# Danh sách 41 từ vựng giao tiếp cốt lõi (Tự động sắp xếp Alphabet để khớp với nhãn Model)
RAW_WORDS = [
    'i', 'you', 'we', 'they', 'he', 'she',
    'want', 'need', 'like', 'eat', 'drink', 'go', 'stop', 'sleep', 'work', 'learn', 'call', 'help',
    'water', 'food', 'home', 'school', 'time', 'day', 'night', 'today', 'tomorrow',
    'good', 'bad', 'happy', 'sad', 'tired', 'hot', 'cold',
    'hello', 'goodbye', 'yes', 'no', 'please', 'thank you', 'sorry'
]
TARGET_WORDS = sorted(RAW_WORDS)

print("="*80)
print(f"✅ ĐÃ NẠP {len(TARGET_WORDS)} TỪ VỰNG CHUẨN (SENTENCE BUILDER MODE)")
print("="*80)

MODEL_PATH = 'models/lstm_extended.onnx'
SEQUENCE_LENGTH = 30
CONFIDENCE_THRESHOLD = 0.65  # Để 65% cho dễ nhảy chữ khi test nghiệm thu

# ═════════════════════════════════════════════════════════════════════════════
# 🔧 KHỞI TẠO ONNX RUNTIME & MEDIAPIPE
# ═════════════════════════════════════════════════════════════════════════════
try:
    ort_session = ort.InferenceSession(MODEL_PATH)
    input_name = ort_session.get_inputs()[0].name
    print("✅ Load mô hình ONNX thành công!")
except Exception as e:
    print(f"❌ Lỗi load mô hình: {str(e)}")
    exit(1)

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils
holistic = mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5, static_image_mode=False)

# ═════════════════════════════════════════════════════════════════════════════
# 🧬 HÀM TRÍCH XUẤT 156 TỌA ĐỘ
# ═════════════════════════════════════════════════════════════════════════════
def extract_keypoints(results):
    left_hand = np.array([[lm.x, lm.y, lm.z] for lm in results.left_hand_landmarks.landmark]).flatten() if results.left_hand_landmarks else np.zeros(63)
    right_hand = np.array([[lm.x, lm.y, lm.z] for lm in results.right_hand_landmarks.landmark]).flatten() if results.right_hand_landmarks else np.zeros(63)
    pose_selected = np.array([[results.pose_landmarks.landmark[i].x, results.pose_landmarks.landmark[i].y, results.pose_landmarks.landmark[i].z] for i in range(11, 21)]).flatten() if results.pose_landmarks else np.zeros(30)
    return np.concatenate([left_hand, right_hand, pose_selected]).astype(np.float32)

# ═════════════════════════════════════════════════════════════════════════════
# 📷 VÒNG LẶP CHẠY CAMERA THEO THỜI GIAN THỰC
# ═════════════════════════════════════════════════════════════════════════════
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

sequence = deque(maxlen=SEQUENCE_LENGTH)
current_word = ""
current_confidence = 0.0
sentence = [] # Bộ nhớ đệm lưu câu
frame_count = 0

try:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        frame_count += 1
        
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        results = holistic.process(image)
        
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        
        # Vẽ Khung Xương
        if results.pose_landmarks: mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS, mp_drawing.DrawingSpec(color=(0,255,0), thickness=2, circle_radius=2))
        if results.left_hand_landmarks: mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS, mp_drawing.DrawingSpec(color=(255,100,0), thickness=2, circle_radius=2))
        if results.right_hand_landmarks: mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS, mp_drawing.DrawingSpec(color=(0,100,255), thickness=2, circle_radius=2))
        
        # Dự đoán
        keypoints = extract_keypoints(results)
        sequence.append(keypoints)
        
        if len(sequence) == SEQUENCE_LENGTH:
            input_data = np.expand_dims(np.array(list(sequence), dtype=np.float32), axis=0)
            prediction = ort_session.run(None, {input_name: input_data})[0]
            pred_class = np.argmax(prediction[0])
            confidence = float(prediction[0][pred_class])
            
            if confidence > CONFIDENCE_THRESHOLD:
                detected_word = TARGET_WORDS[pred_class]
                current_word = detected_word
                current_confidence = confidence
                
                # Logic ghép câu: Tránh nối 2 từ giống nhau liên tiếp
                if len(sentence) > 0:
                    if detected_word != sentence[-1]:
                        sentence.append(detected_word)
                else:
                    sentence.append(detected_word)
                
                # Giữ tối đa 5 từ gần nhất để tránh tràn viền màn hình
                if len(sentence) > 5:
                    sentence = sentence[-5:]
            else:
                current_word = "?"
                current_confidence = confidence

        # ─────────────────────────────────────────────────────────────────────
        # 🎨 GIAO DIỆN HIỂN THỊ CHUYÊN NGHIỆP
        # ─────────────────────────────────────────────────────────────────────
        image = cv2.flip(image, 1) # Chế độ gương
        
        # Hộp nền đen tàng hình 50%
        overlay = image.copy()
        cv2.rectangle(overlay, (0, 0), (1280, 140), (0, 0, 0), -1)
        image = cv2.addWeighted(overlay, 0.7, image, 0.3, 0)
        
        # 1. Hiển thị Trạng thái quét từ hiện tại
        if current_word != "" and current_word != "?":
            cv2.putText(image, f"Current Sign: {current_word.upper()} ({current_confidence:.0%})", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        else:
            cv2.putText(image, f"Scanning... ({current_confidence:.0%})", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
            
        # 2. Hiển thị CÂU GHÉP HOÀN CHỈNH
        sentence_display = " ".join(sentence).upper()
        cv2.putText(image, f"Sentence: {sentence_display}", (20, 100), cv2.FONT_HERSHEY_DUPLEX, 1.3, (255, 255, 0), 3)
        
        # 3. Status Bar nhỏ xíu dưới cùng
        cv2.putText(image, f"Frame: {frame_count} | Windows: {len(sequence)}/{SEQUENCE_LENGTH} | Press 'C' to clear sentence | 'Q' to quit", (20, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        cv2.imshow('Sign Language Sentence Builder', image)
        
        # Bắt sự kiện bàn phím
        key = cv2.waitKey(10) & 0xFF
        if key == ord('q'): 
            break
        elif key == ord('c'): # Bấm nút C để xóa trắng câu, múa lại từ đầu
            sentence = []

except Exception as e:
    print(f"\n❌ Lỗi Runtime: {str(e)}")
finally:
    cap.release()
    cv2.destroyAllWindows()
    holistic.close()
    print("🔌 Tắt camera và dọn dẹp hệ thống thành công!")