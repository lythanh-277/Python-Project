import cv2
import mediapipe as mp
from mediapipe import solutions
from mediapipe.framework.formats import landmark_pb2
import numpy as np

# Khởi tạo MediaPipe Holistic
mp_holistic = solutions.holistic
mp_drawing = solutions.drawing_utils
mp_drawing_styles = solutions.drawing_styles

# Tên các điểm landmarks trên khung tay (21 điểm)
HAND_LANDMARK_NAMES = [
    "Wrist",                    # 0
    "Thumb_CMC",                # 1
    "Thumb_MCP",                # 2
    "Thumb_IP",                 # 3
    "Thumb_Tip",                # 4
    "Index_MCPFD",              # 5
    "Index_PIP",                # 6
    "Index_DIP",                # 7
    "Index_Tip",                # 8
    "Middle_MCPFD",             # 9
    "Middle_PIP",               # 10
    "Middle_DIP",               # 11
    "Middle_Tip",               # 12
    "Ring_MCPFD",               # 13
    "Ring_PIP",                 # 14
    "Ring_DIP",                 # 15
    "Ring_Tip",                 # 16
    "Pinky_MCPFD",              # 17
    "Pinky_PIP",                # 18
    "Pinky_DIP",                # 19
    "Pinky_Tip",                # 20
]

def draw_landmarks(image, results):
    """
    Vẽ các landmarks trên hình ảnh
    """
    if results.face_landmarks:
        mp_drawing.draw_landmarks(
            image, results.face_landmarks, mp_holistic.FACEMESH_TESSELATION, 
            mp_drawing.DrawingSpec(color=(80,110,10), thickness=1, circle_radius=1),
            mp_drawing.DrawingSpec(color=(80,256,121), thickness=1, circle_radius=1)
        )
    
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
def print_hand_landmarks(results, frame_num):
    """
    In ra các tọa độ 21 điểm landmarks trên khung tay
    """
    has_left = results.left_hand_landmarks is not None
    has_right = results.right_hand_landmarks is not None
    
    if not (has_left or has_right):
        return
    
    print(f"\n{'='*80}")
    print(f"Frame: {frame_num} | Left Hand: {'✓' if has_left else '✗'} | Right Hand: {'✓' if has_right else '✗'}")
    print(f"{'='*80}")
    
    # In LEFT HAND
    if has_left:
        print("\n📍 LEFT HAND LANDMARKS (Tay trái):")
        print(f"{'Point':<6} {'Name':<18} {'X':<8} {'Y':<8} {'Z':<8} {'Conf':<6}")
        print("-" * 70)
        
        for idx, landmark in enumerate(results.left_hand_landmarks.landmark):
            name = HAND_LANDMARK_NAMES[idx]
            print(f"{idx:<6} {name:<18} {landmark.x:.4f}  {landmark.y:.4f}  {landmark.z:.4f}  {landmark.visibility:.3f}")
    
    # In RIGHT HAND
    if has_right:
        print("\n📍 RIGHT HAND LANDMARKS (Tay phải):")
        print(f"{'Point':<6} {'Name':<18} {'X':<8} {'Y':<8} {'Z':<8} {'Conf':<6}")
        print("-" * 70)
        
        for idx, landmark in enumerate(results.right_hand_landmarks.landmark):
            name = HAND_LANDMARK_NAMES[idx]
            print(f"{idx:<6} {name:<18} {landmark.x:.4f}  {landmark.y:.4f}  {landmark.z:.4f}  {landmark.visibility:.3f}")

def extract_hand_data(results):
    """
    Trích xuất dữ liệu khung tay thành mảng numpy
    Returns: left_hand_data (21x4), right_hand_data (21x4) hoặc None
    """
    left_hand_data = None
    right_hand_data = None
    
    if results.left_hand_landmarks:
        left_hand_data = np.array([
            [lm.x, lm.y, lm.z, lm.visibility]
            for lm in results.left_hand_landmarks.landmark
        ])
    
    if results.right_hand_landmarks:
        right_hand_data = np.array([
            [lm.x, lm.y, lm.z, lm.visibility]
            for lm in results.right_hand_landmarks.landmark
        ])
    
    return left_hand_data, right_hand_data

def main():
    cap = cv2.VideoCapture(0)
    
    # Kiểm tra camera có mở được không
    if not cap.isOpened():
        print("❌ Lỗi: Không thể mở camera. Kiểm tra quyền truy cập camera!")
        return
    
    frame_num = 0
    
    with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print("❌ Không thể đọc frame từ camera")
                break
            
            frame_num += 1
            
            # Xử lý hình ảnh
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False
            
            results = holistic.process(image)
            
            image.flags.writeable = True
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            
            # Vẽ landmarks
            draw_landmarks(image, results)
            
            # In ra dữ liệu landmarks (mỗi 30 frames để tránh spam)
            if frame_num % 30 == 0:
                print_hand_landmarks(results, frame_num)
                left_data, right_data = extract_hand_data(results)
                
                if left_data is not None:
                    print(f"\n💾 Left hand data shape: {left_data.shape}")
                if right_data is not None:
                    print(f"💾 Right hand data shape: {right_data.shape}")
            
            # Flip để hiển thị selfie-mode
            image = cv2.flip(image, 1)
            
            # Hiển thị FPS
            font = cv2.FONT_HERSHEY_SIMPLEX
            cv2.putText(image, f"Frame: {frame_num}", (10, 30), font, 0.7, (0, 255, 0), 2)
            cv2.putText(image, "Press 'q' to quit", (10, 70), font, 0.5, (255, 255, 255), 1)
            
            # Hiển thị video
            cv2.imshow('Hand Landmarks Detection - 21 Points', image)
            
            # Thoát khi nhấn 'q'
            if cv2.waitKey(10) & 0xFF == ord('q'):
                print("\n✅ Chương trình kết thúc. Cảm ơn bạn đã sử dụng!")
                break
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    print("🚀 Khởi động hệ thống nhận diện landmark khung tay...")
    print("📍 21 điểm landmarks sẽ được phát hiện và hiển thị")
    print("⌨️  Nhấn 'q' để thoát\n")
    main()
