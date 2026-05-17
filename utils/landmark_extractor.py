"""
🔧 UTILITY: Landmark Extractor Module
───────────────────────────────────────────────────────────────────

Chức năng chung cho trích xuất và xử lý landmarks
"""

import numpy as np
import cv2
import mediapipe as mp
from mediapipe import solutions

mp_holistic = solutions.holistic
mp_drawing = solutions.drawing_utils


class LandmarkExtractor:
    """Class để trích xuất landmarks từ MediaPipe"""
    
    LANDMARKS_SIZE = 184  # 84 (left) + 84 (right) + 16 (face)
    
    @staticmethod
    def extract_from_results(results):
        """
        Trích xuất landmarks từ MediaPipe results
        
        Returns: np.array shape [184,]
        """
        landmarks = []
        
        # Left Hand: 21 points × 4 = 84
        if results.left_hand_landmarks:
            for lm in results.left_hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y, lm.z, lm.visibility])
        else:
            landmarks.extend([0.0] * 84)
        
        # Right Hand: 21 points × 4 = 84
        if results.right_hand_landmarks:
            for lm in results.right_hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y, lm.z, lm.visibility])
        else:
            landmarks.extend([0.0] * 84)
        
        # Face: 4 key landmarks × 4 = 16
        if results.face_landmarks and len(results.face_landmarks.landmark) >= 468:
            face_indices = [0, 33, 263, 17]  # nose, left_eye, right_eye, mouth
            for idx in face_indices:
                lm = results.face_landmarks.landmark[idx]
                landmarks.extend([lm.x, lm.y, lm.z, lm.visibility])
        else:
            landmarks.extend([0.0] * 16)
        
        return np.array(landmarks, dtype=np.float32)
    
    @staticmethod
    def normalize_landmarks(landmarks_array):
        """
        Chuẩn hóa landmarks theo các trục
        
        Args:
            landmarks_array: [N, 184] hoặc [184,]
        
        Returns: Normalized array cùng shape
        """
        # Landmarks đã ở khoảng [0, 1], nên có thể scale thêm
        # VD: Trừ đi wrist position để làm relative
        return landmarks_array


class FaceFeatureExtractor:
    """Trích xuất 4 chỉ số cảm xúc từ khuôn mặt"""
    
    SENTIMENT_NEUTRAL = 0
    SENTIMENT_AFFIRMATIVE = 1  # Positive/Confident
    SENTIMENT_NEGATIVE = 2      # Negative/Sad
    
    @staticmethod
    def extract_sentiment_features(results):
        """
        Trích xuất 4 chỉ số từ khuôn mặt để phân loại cảm xúc
        
        Features:
        1. Eyebrow Height - độ cao của lông mày (emotion indicator)
        2. Mouth Width - độ rộng của miệng (smile indicator)
        3. Head Tilt - độ nghiêng đầu (confirmation/negation)
        4. Eye Distance - khoảng cách giữa 2 mắt (intensity)
        
        Returns: [eyebrow_h, mouth_w, head_tilt, eye_distance]
        """
        features = [0.0, 0.0, 0.0, 0.0]
        
        if not (results.face_landmarks and len(results.face_landmarks.landmark) >= 468):
            return np.array(features)
        
        landmarks = results.face_landmarks.landmark
        
        try:
            # 1. Eyebrow Height: Khoảng cách giữa eyebrow và eye
            # landmarks[70] = eyebrow center, landmarks[27] = eye
            eyebrow_y = landmarks[70].y
            eye_y = landmarks[27].y
            features[0] = max(0, eye_y - eyebrow_y)  # Dương = lông mày cao
            
            # 2. Mouth Width: Độ rộng miệng
            # landmarks[61] = left mouth, landmarks[291] = right mouth
            mouth_left_x = landmarks[61].x
            mouth_right_x = landmarks[291].x
            features[1] = abs(mouth_right_x - mouth_left_x)
            
            # 3. Head Tilt: Độ nghiêng đầu
            # Dùng 2 bên tai để tính độ nghiêng
            # landmarks[234] = left ear, landmarks[454] = right ear
            left_ear_y = landmarks[234].y
            right_ear_y = landmarks[454].y
            features[2] = left_ear_y - right_ear_y  # âm = ngoài trái, dương = ngoài phải
            
            # 4. Eye Distance: Khoảng cách giữa 2 mắt
            # landmarks[33] = left eye center, landmarks[263] = right eye center
            left_eye_x = landmarks[33].x
            right_eye_x = landmarks[263].x
            features[3] = abs(right_eye_x - left_eye_x)
            
        except (IndexError, AttributeError):
            pass
        
        return np.array(features, dtype=np.float32)
    
    @staticmethod
    def predict_sentiment(features):
        """
        Dự đoán sentiment từ 4 chỉ số (heuristic đơn giản)
        
        Quy tắc:
        - Eyebrow cao + Mouth rộng → Affirmative (1)
        - Head tilt lớn + Eyebrow thấp → Negative (2)
        - Khác → Neutral (0)
        
        Args:
            features: [eyebrow_h, mouth_w, head_tilt, eye_distance]
        
        Returns: sentiment_id (0, 1, hoặc 2)
        """
        eyebrow_h, mouth_w, head_tilt, eye_dist = features
        
        # Affirmative: Lông mày cao + miệng rộng (mặt vui)
        if eyebrow_h > 0.03 and mouth_w > 0.08:
            return FaceFeatureExtractor.SENTIMENT_AFFIRMATIVE
        
        # Negative: Lông mày thấp + head tilt lớn (mặt buồn/từ chối)
        elif eyebrow_h < 0.01 or abs(head_tilt) > 0.02:
            return FaceFeatureExtractor.SENTIMENT_NEGATIVE
        
        # Neutral: Các trường hợp khác
        else:
            return FaceFeatureExtractor.SENTIMENT_NEUTRAL


def draw_landmarks_on_frame(frame, results):
    """Vẽ landmarks lên frame"""
    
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


def add_text_to_frame(frame, text, position=(15, 40), font_scale=1.0, color=(255, 255, 255), thickness=2):
    """Thêm text vào frame"""
    cv2.putText(frame, text, position, cv2.FONT_HERSHEY_SIMPLEX, 
                font_scale, color, thickness)
    return frame
