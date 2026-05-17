# 🧠 DUAL-STREAM ARCHITECTURE - Chi Tiết Kiến Trúc

## 📐 OVERVIEW

```
                    ┌──────────────────────────────┐
                    │   INPUT: Video Stream        │
                    │   (30 FPS Camera)            │
                    └────────────────┬─────────────┘
                                     │
                    ┌────────────────▼─────────────┐
                    │  MediaPipe Holistic          │
                    │  (Extract 184 Landmarks)     │
                    └────────────────┬─────────────┘
                                     │
        ┌────────────────────────────┼────────────────────────────┐
        │                            │                            │
        ▼                            ▼                            ▼
┌───────────────────┐      ┌─────────────────┐      ┌─────────────────┐
│   NHÁNH A         │      │   NHÁNH B       │      │ Temporal Buffer │
│  (Vocabulary)     │      │  (Sentiment)    │      │ (30 frames)     │
│  LSTM/Transformer │      │   SVM           │      │                 │
│                   │      │                 │      │ Frames 1-30:    │
│ Input: [30,168]   │      │ Input: [4]      │      │ All Landmarks   │
│ Landmarks (Hand)  │      │ Face Features   │      │                 │
│                   │      │                 │      └─────────────────┘
│ Process:          │      │ Process:        │
│ - LSTM Encoder    │      │ - StandardScale │
│ - Attention       │      │ - SVM Classify  │
│ - Dense Layers    │      │                 │
│                   │      │ Output: [0,1,2]│
│ Output: [num_cls] │      │ 0=Neutral      │
│ Class ID: 0-99    │      │ 1=Affirmative  │
└────────┬──────────┘      │ 2=Negative     │
         │                 └────────┬───────┘
         │                          │
         └──────────────┬───────────┘
                        │
                  ┌─────▼──────────┐
                  │ LATE FUSION    │
                  │ (Rule-Based)   │
                  └────────┬───────┘
                           │
            ┌──────────────▼──────────────┐
            │   OUTPUT: Final Prediction  │
            │   Text + Confidence Score   │
            └─────────────────────────────┘
```

---

## 🔵 NHÁNH A: Ký Hiệu Tay (Hand Gesture - LSTM)

### Input Data
```
Shape: [30, 168]
├─ 30: Chuỗi 30 frames liên tiếp (1 giây ở 30 FPS)
└─ 168: Landmarks đầu vào
   ├─ [0:84]: Left Hand
   │  ├─ 21 điểm
   │  └─ Mỗi điểm: [x, y, z, confidence]
   ├─ [84:168]: Right Hand
   │  ├─ 21 điểm
   │  └─ Mỗi điểm: [x, y, z, confidence]
```

### Model Architecture

```
┌─────────────────────────────────────┐
│ Input: [30, 168]                    │
│ (Sequence of hand landmarks)        │
└──────────────┬──────────────────────┘
               │
┌──────────────▼──────────────────────┐
│ LSTM Layer 1: 128 units             │ ← Process temporal sequence
│ Return Sequences: True              │
│ Dropout: 0.3                        │
└──────────────┬──────────────────────┘
               │
┌──────────────▼──────────────────────┐
│ LSTM Layer 2: 64 units              │ ← Aggregate features
│ Return Sequences: False             │
│ Dropout: 0.3                        │
└──────────────┬──────────────────────┘
               │
┌──────────────▼──────────────────────┐
│ Dense: 32 units                     │
│ Activation: ReLU                    │
│ Dropout: 0.4                        │
└──────────────┬──────────────────────┘
               │
┌──────────────▼──────────────────────┐
│ Dense: num_vocabulary_classes       │
│ Activation: Softmax                 │ ← Classification
│ Output: Probability for each class  │
└──────────────┬──────────────────────┘
               │
               ▼
        Predicted Class ID
        (0, 1, 2, ..., 99)
```

### Hyperparameters

| Tham số | Giá trị | Lý do |
|---------|--------|------|
| LSTM Units Layer 1 | 128 | Đủ để encode temporal patterns |
| LSTM Units Layer 2 | 64 | Giảm chiều + tránh overfitting |
| Dropout | 0.3-0.4 | Regularization, tránh overfitting |
| Activation | ReLU | Standard choice cho hidden layers |
| Learning Rate | 0.001 | Adam default, phù hợp cho LSTM |
| Batch Size | 32 | Balance giữa speed & memory |
| Epochs | 50-100 | Tùy theo dataset size |

### Input/Output Example

```python
# Input
landmarks_sequence = np.random.rand(30, 168)  # 30 frames, 168 features

# Output (sau softmax)
predictions = [0.92, 0.04, 0.02, 0.01, ...]  # Probability distribution
predicted_class = np.argmax(predictions)       # = 0 (Class ID "hello")
```

### Metric: F1-Score

```
F1 = 2 × (Precision × Recall) / (Precision + Recall)

Ví dụ: Phân loại 100 mẫu
├─ TP (True Positive): 85 mẫu dự đoán đúng
├─ FP (False Positive): 5 mẫu dự đoán sai (sai class)
├─ FN (False Negative): 10 mẫu dự đoán sai (miss)
│
├─ Precision = 85 / (85+5) = 0.944
├─ Recall = 85 / (85+10) = 0.894
└─ F1 = 2 × (0.944 × 0.894) / (0.944 + 0.894) = 0.918

🎯 Target F1: > 0.85
```

---

## 🟡 NHÁNH B: Biểu Cảm Mặt (Facial Expression - SVM)

### Input Data
```
4 Static Features (không phụ thuộc vào thời gian)

Feature 1: Eyebrow Height (lông mày cao)
├─ Lấy từ: landmark[70] (eyebrow center) vs landmark[27] (eye)
├─ Range: [0, 0.1]
└─ Ý nghĩa: Cao = vui, Thấp = buồn

Feature 2: Mouth Width (miệng rộng)
├─ Lấy từ: landmark[61] (left mouth) vs landmark[291] (right mouth)
├─ Range: [0, 0.15]
└─ Ý nghĩa: Rộng = mỉm cười (affirmative), Hẹp = bất mãn (negative)

Feature 3: Head Tilt (độ nghiêng đầu)
├─ Lấy từ: landmark[234] (left ear) vs landmark[454] (right ear)
├─ Range: [-0.05, 0.05]
└─ Ý nghĩa: Dương = lệch trái (gật), Âm = lệch phải (lắc)

Feature 4: Eye Distance (khoảng cách mắt)
├─ Lấy từ: landmark[33] (left eye) vs landmark[263] (right eye)
├─ Range: [0.05, 0.15]
└─ Ý nghĩa: Lớn = bình thường, Nhỏ = nhắm mắt/tập trung
```

### Model Architecture

```
┌──────────────────────────────────┐
│ Input: [4,]                      │
│ 4 Face Features                  │
└──────────┬───────────────────────┘
           │
┌──────────▼───────────────────────┐
│ StandardScaler                   │ ← Chuẩn hóa scale
│ (Normalize to mean=0, std=1)     │
└──────────┬───────────────────────┘
           │
┌──────────▼───────────────────────┐
│ SVM Classifier                   │
│ Kernel: RBF (Radial Basis Fn)   │
│ C: 1.0 (Regularization)          │
│                                  │
│ Decision Function:               │
│ f(x) = Σ α_i × K(x, x_i) + b    │
│                                  │
│ Classes: 0, 1, 2                 │
│ (Neutral, Affirmative, Negative) │
└──────────┬───────────────────────┘
           │
           ▼
Predicted Sentiment
(0, 1, or 2)
```

### Hyperparameters

| Tham số | Giá trị | Lý do |
|---------|--------|------|
| Kernel | RBF | Non-linear, phù hợp cho bài toán này |
| C | 1.0 | Balance giữa margin & misclassification |
| Gamma | auto | σ của RBF kernel |
| Class Weight | balanced | Xử lý imbalanced data |

### Training Data Example

```python
# Training data
X_train = [
    [0.05, 0.10, 0.02, 0.10],   # Neutral face
    [0.08, 0.14, 0.00, 0.12],   # Affirmative face
    [0.01, 0.04, -0.04, 0.09],  # Negative face
    ...
]

y_train = [0, 1, 2, ...]  # Labels

# Model
from sklearn.svm import SVC
model = SVC(kernel='rbf', C=1.0, class_weight='balanced')
model.fit(X_train, y_train)

# Prediction
face_features = np.array([0.06, 0.12, 0.01, 0.11])
sentiment = model.predict([face_features])  # Output: [1] (Affirmative)
```

### Metric: Accuracy

```
Accuracy = (TP + TN) / Total

Ví dụ: Phân loại 300 mẫu (3 classes)
├─ Neutral (Class 0): 100 mẫu, 95 đúng → 95%
├─ Affirmative (Class 1): 100 mẫu, 90 đúng → 90%
├─ Negative (Class 2): 100 mẫu, 88 đúng → 88%
│
└─ Accuracy = (95+90+88) / 300 = 91%

🎯 Target Accuracy: > 0.90
```

---

## 🔗 LATE FUSION: Kết Hợp 2 Nhánh

### Fusion Strategy

```
INPUT (từ 2 nhánh):
├─ Nhánh A Output: vocab_id (0-99)
│  ├─ VD: vocab_id = 15 → "thank_you"
│  └─ Confidence: 0.92
│
└─ Nhánh B Output: sentiment (0, 1, 2)
   ├─ VD: sentiment = 1 → "Affirmative"
   └─ Accuracy: 0.95

FUSION RULE:

sentiment == 0 (NEUTRAL):
  OUTPUT = vocab_text
  ├─ Input: vocab_id=15, sentiment=0
  └─ Output: "Thank you"

sentiment == 1 (AFFIRMATIVE):
  OUTPUT = vocab_text + " (with confidence)"
  ├─ Input: vocab_id=15, sentiment=1
  └─ Output: "Thank you (with confidence)"

sentiment == 2 (NEGATIVE):
  OUTPUT = "NOT " + vocab_text
  ├─ Input: vocab_id=15, sentiment=2
  └─ Output: "NOT thank you"
```

### Fusion Matrix

```
┌─────────────────────────────────────────────────────────────┐
│ Sentiment × Vocabulary → Final Output                       │
├────────────────┬──────────────┬──────────────┬──────────────┤
│ Sentiment      │ hello        │ sorry        │ thank_you    │
├────────────────┼──────────────┼──────────────┼──────────────┤
│ 0 (Neutral)    │ "hello"      │ "sorry"      │ "thank you"  │
├────────────────┼──────────────┼──────────────┼──────────────┤
│ 1 (Affirm.)    │ "hello!!!"   │ "I'm truly   │ "thank you   │
│                │              │  sorry"      │  very much!" │
├────────────────┼──────────────┼──────────────┼──────────────┤
│ 2 (Negative)   │ "NOT hello"  │ "NOT sorry"  │ "NOT thanks" │
└────────────────┴──────────────┴──────────────┴──────────────┘
```

### Example Fusion Code

```python
def fuse_predictions(vocab_id, sentiment_id, vocab_dict):
    """
    vocab_id: 0-99 (integer class ID)
    sentiment_id: 0-2 (0=Neutral, 1=Affirmative, 2=Negative)
    vocab_dict: {0: "hello", 1: "goodbye", ..., 15: "thank_you", ...}
    """
    base_text = vocab_dict[vocab_id]
    
    if sentiment_id == 0:  # Neutral
        return base_text
    
    elif sentiment_id == 1:  # Affirmative
        emphasize = {
            "hello": "Hello!!!",
            "thank_you": "Thank you SO much!",
            "yes": "YES!!",
            "love": "I LOVE it!",
        }
        return emphasize.get(base_text, base_text + " (affirmative)")
    
    elif sentiment_id == 2:  # Negative
        negate = {
            "yes": "NO!",
            "thank_you": "I DO NOT thank you",
            "love": "I HATE it",
        }
        return negate.get(base_text, "NOT " + base_text)
    
    return base_text

# Usage
vocab_dict = {0: "hello", 15: "thank_you", ...}
output = fuse_predictions(vocab_id=15, sentiment_id=1, vocab_dict=vocab_dict)
# Output: "Thank you SO much!"
```

---

## 📊 DATA FLOW DIAGRAM

```
┌─────────────────────────────────────────────────────────────┐
│ REALTIME PROCESSING LOOP (30 FPS)                           │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  Frame 1  →  [Extract Landmarks]  →  Buffer [1/30]        │
│  Frame 2  →  [Extract Landmarks]  →  Buffer [2/30]        │
│  ...                                                         │
│  Frame 30 →  [Extract Landmarks]  →  Buffer [30/30] ✅    │
│                                           │                 │
│                                    ┌──────▼────────┐        │
│                                    │  NOW PREDICT  │        │
│                                    └──────┬────────┘        │
│                                           │                 │
│                ┌──────────────────────────┼────────────┐   │
│                │                          │            │   │
│         ┌──────▼───────┐          ┌──────▼──────┐    │    │
│         │ NHÁNH A      │          │  NHÁNH B    │    │    │
│         │ LSTM Input   │          │  SVM Input  │    │    │
│         │ [30, 168]    │          │  [4]        │    │    │
│         └──────┬───────┘          └──────┬──────┘    │    │
│         Process: 50ms             Process: 5ms      │    │
│         Output: vocab_id          Output: sentiment │    │
│         (0-99)                    (0-2)             │    │
│                │                          │         │    │
│                └──────────────┬───────────┘         │    │
│                               │                     │    │
│                        ┌──────▼──────┐              │    │
│                        │ LATE FUSION │              │    │
│                        │ (1ms)       │              │    │
│                        │ Rules Apply │              │    │
│                        └──────┬──────┘              │    │
│                               │                     │    │
│                        ┌──────▼──────────┐          │    │
│                        │ FINAL OUTPUT    │          │    │
│                        │ Text + Conf     │          │    │
│                        └─────────────────┘          │    │
│                               │                     │    │
│                        ┌──────▼────────────┐        │    │
│                        │ DISPLAY ON SCREEN│        │    │
│                        │ + Play Audio (?)  │        │    │
│                        └───────────────────┘        │    │
│                               │                     │    │
│                        ┌──────▼────────────┐        │    │
│                        │ CLEAR BUFFER      │        │    │
│                        │ Ready for Frame 1 │        │    │
│                        └───────────────────┘        │    │
│                                                      │    │
└──────────────────────────────────────────────────────────┘
                        ↑ (Repeat)
```

### Latency Budget

```
Total Latency: ~70ms (phù hợp realtime)

Breakdown:
├─ Video Capture: ~15ms (camera latency)
├─ Landmark Extraction: ~20ms (MediaPipe)
├─ LSTM Inference: ~50ms (model size)
├─ SVM Inference: ~5ms (fast)
├─ Fusion: ~1ms (simple rules)
├─ UI Rendering: ~10ms (OpenCV/TKinter)
└─ TOTAL: ~101ms ≈ 10 FPS buffer

🎯 Target Latency: < 100ms for interactive experience
```

---

## 🎯 TRAINING STRATEGY

### Phase 1: Collect Data
- Collect 100+ samples per gesture
- Mix sentiment variations
- Save as [30, 184] numpy arrays

### Phase 2: Train Nhánh A (LSTM)
```python
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

model = Sequential([
    LSTM(128, return_sequences=True, input_shape=(30, 168)),
    Dropout(0.3),
    LSTM(64, return_sequences=False),
    Dropout(0.3),
    Dense(32, activation='relu'),
    Dropout(0.4),
    Dense(num_gestures, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['f1'])
model.fit(X_train, y_train, epochs=50, batch_size=32, validation_split=0.2)
```

### Phase 3: Train Nhánh B (SVM)
```python
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

svm = SVC(kernel='rbf', C=1.0, class_weight='balanced')
svm.fit(X_train_scaled, y_train)
```

### Phase 4: Late Fusion Integration
- Load both models
- Combine predictions using rules
- Test on real video

---

## ✅ CHECKLIST

- [ ] Data collection complete (100+ samples)
- [ ] Nhánh A LSTM trained (F1 > 0.85)
- [ ] Nhánh B SVM trained (Accuracy > 0.90)
- [ ] Late fusion rules defined & tested
- [ ] UI integrated with both branches
- [ ] Real-time latency < 100ms
- [ ] Confusion matrix analyzed

---

**📚 See PROJECT_TRACKER.md for progress updates**
