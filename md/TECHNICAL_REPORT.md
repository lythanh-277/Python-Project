# 📚 BÁOCÁO KỸ THUẬT: PIPELINE NHẬN DẠNG KỲ HIỆU BẰNG LSTM

## 1. TIỀN XỬ LÝ DỮ LIỆU VÀ CƠ CHẾ GIẢI NÉN

### 1.1 Giải Nén Tự Động

**Bài toán:** Dữ liệu WLASL được nén trong file `WLASL_NPY_DATA.zip`, chứa hàng trăm file `.npy`. Việc giải nén thủ công tốn thời gian và dễ gặp lỗi.

**Giải pháp:** Script `1_train_pipeline.py` tự động:
1. **Kiểm tra** xem thư mục `extracted_data/` đã tồn tại
2. **Nếu chưa tồn tại** → giải nén `WLASL_NPY_DATA.zip` vào `extracted_data/`
3. **Nếu đã tồn tại** → bỏ qua, tiết kiệm thời gian

```python
if os.path.exists(EXTRACTED_DIR):
    print(f"✅ Thư mục '{EXTRACTED_DIR}' đã tồn tại, bỏ qua giải nén")
    return True

with zipfile.ZipFile(ZIP_FILE, 'r') as zip_ref:
    zip_ref.extractall(EXTRACTED_DIR)
```

**Ưu điểm:**
- 🚀 **Tự động:** Người dùng không cần giải nén thủ công
- 💾 **Tiết kiệm thời gian:** Lần chạy thứ 2 bỏ qua giải nén
- ✅ **An toàn:** Xử lý lỗi file không tồn tại

---

### 1.2 Cấu Trúc Tensor [30, 156] - Lý Do Thiết Kế

#### 1.2.1 Chiều 1: 30 Frames (Thời gian)

**Định nghĩa:** Mỗi gesture được biểu diễn bằng **30 frame liên tiếp**.

**Tính toán:** 
- Tốc độ video tiêu chuẩn: 30 FPS (frames per second)
- 30 frames = 1 giây video
- Đây là **thời gian chuẩn hóa** cho hầu hết gesture ngôn ngữ ký hiệu

**Lý do:**
- **"hello"** = 1-1.5 giây thực hiện
- **"thank you"** = 1-2 giây thực hiện
- 30 frames đủ dài để capture **toàn bộ cử động**
- Tránh **vanishing gradient problem** trong LSTM (chuỗi quá dài → gradient → 0)
- **Tối ưu GPU:** Batch processing 30-frame sequences tiêu thụ ~1.5-2MB memory mỗi sample

**Xử lý video có độ dài khác nhau:**
```python
# Video dưới 30 frames → Frame repetition
# Video trên 30 frames → Temporal sampling
sampled_frames = [frames[i * len(frames) // 30] for i in range(30)]
```

#### 1.2.2 Chiều 2: 156 Features (Không gian)

**Nguồn gốc:** MediaPipe Holistic trích xuất 3 luồng landmarks song hành:

| Luồng | Điểm | Chiều/điểm | Công thức | Tổng |
|------|------|-----------|---------|------|
| **Left Hand** | 21 | 3 (x,y,z) | 21 × 3 | 63 |
| **Right Hand** | 21 | 3 (x,y,z) | 21 × 3 | 63 |
| **Pose (10 điểm)** | 10 | 3 (x,y,z) | 10 × 3 | 30 |
| **TỔNG** | - | - | - | **156** |

**Chi tiết từng luồng:**

1. **Left Hand & Right Hand (84 + 84 = 168 → rút gọn 126)**
   - 21 keypoints mỗi bàn tay (tiêu chuẩn MediaPipe)
   - Các điểm: Wrist (0), Thumb (1-4), Index (5-8), Middle (9-12), Ring (13-16), Pinky (17-20)
   - Mỗi điểm: (x, y, z) = tọa độ chuẩn hóa [0-1]
   - **Ý nghĩa:** Vị trí, hướng, cử động tay trong không gian 3D

2. **Pose (30 features)**
   - Lấy **10 điểm từ landmark 11-20** trong 33 pose keypoints của MediaPipe
   - Các điểm quan trọng:
     - 11-12: Shoulders (Vai)
     - 13-14: Elbows (Khuỷu tay)
     - 15-16: Wrists (Cổ tay)
     - 17-20: Fingers (Ngón tay)
   - **Ý nghĩa:** Vị trí cơ thể, độ cao tay, hướng tay

**Lợi ích của 156 features:**

$$\text{Tỉ lệ nén} = \frac{1920 \times 1080 \times 3 \text{ pixels}}{156 \text{ features}} ≈ 40,000x$$

- 💰 **Giảm tính toán:** 40,000x nén so với raw pixels
- 🎯 **Đủ thông tin:** 156 features capture được **hình học cơ bản** (vị trí, hướng, cử động)
- ⚡ **Real-time:** Inference nhanh, có thể chạy trên CPU

---

## 2. KIẾN TRÚC MÔ HÌNH & LỰA CHỌN LSTM

### 2.1 Tại Sao LSTM Cho Bài Toán Time-Series?

**Bản chất bài toán:** Sign Language Recognition **KHÔNG PHẢI** phân loại ảnh tĩnh, mà là:

$$\text{TIME-SERIES SEQUENCE CLASSIFICATION}$$

**Ví dụ:**
```
Frame 1:   [x₁, y₁, z₁, ...] ← Tay ở vị trí A
Frame 2:   [x₂, y₂, z₂, ...] ← Tay bắt đầu di chuyển
...
Frame 30:  [x₃₀, y₃₀, z₃₀, ...] ← Tay kết thúc ở vị trí B

CHUỖI này → "hello" hay "goodbye"?
```

**Điểm quyết định:** Không chỉ **vị trí tĩnh**, mà **trình tự & thời gian** của chuyển động.

### 2.2 So Sánh LSTM vs Phương Pháp Khác

| Tính chất | LSTM | CNN | MLP |
|----------|------|-----|-----|
| **Xử lý tuần tự (Sequential)** | ✅ Thiết kế cho việc này | ❌ Không | ❌ Không |
| **Nhớ dài hạn (Long-term)** | ✅ Cell State | ❌ Không | ❌ Không |
| **Capture time dependencies** | ✅ Frame 1 ↔ Frame 30 | ❌ Limited | ❌ Không |
| **Phù hợp SLR** | ✅✅✅ Tối ưu | ⚠️ Kém | ❌ Rất kém |

### 2.3 Cơ Chế Hoạt Động LSTM

**LSTM Cell** bao gồm 3 cổng kiểm soát:

$$f_t = \sigma(W_f \cdot [h_{t-1}, x_t] + b_f) \quad \text{Forget Gate}$$

$$i_t = \sigma(W_i \cdot [h_{t-1}, x_t] + b_i) \quad \text{Input Gate}$$

$$\tilde{C}_t = \tanh(W_c \cdot [h_{t-1}, x_t] + b_c) \quad \text{Candidate State}$$

$$C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t \quad \text{Cell State Update}$$

$$o_t = \sigma(W_o \cdot [h_{t-1}, x_t] + b_o) \quad \text{Output Gate}$$

$$h_t = o_t \odot \tanh(C_t) \quad \text{Hidden State}$$

**Giải thích:**

- **Cell State (C_t):** "Bộ nhớ dài hạn" - lưu thông tin từ frame 1 đến frame 30
  - Forget Gate (f_t): "Quên" thông tin không liên quan
  - Input Gate (i_t): "Thêm vào" thông tin mới từ frame hiện tại
  - ∂C_t / ∂C_{t-1} ≈ f_t ≈ 0.7-0.9 → **Không vanish!**

- **Hidden State (h_t):** "Bộ nhớ ngắn hạn" - output của frame hiện tại

**Lợi ích cho SLR:**
```
Frame 1: "Tay ở A" → Cell State = [vị trí A]
Frame 2-29: "Tay di chuyển" → Cell State cập nhật liên tục
Frame 30: "Tay ở A" → So sánh với Cell State frame 1
         → LSTM quyết định: "hello" (quay lại) hay "goodbye" (ra xa)
```

---

### 2.4 Kiến Trúc Chi Tiết

```
Input: [1, 30, 156]
  ↓
┌─────────────────────────────────────┐
│ LSTM Layer 1 (128 units)            │
│ return_sequences=True → [1, 30, 128]│
└─────────────────────────────────────┘
  ↓
┌─────────────────────────────────────┐
│ Dropout(0.3) - Tắt 30% neurons      │ ← Tránh overfitting
│ Randomly drop to force robust       │
└─────────────────────────────────────┘
  ↓
┌─────────────────────────────────────┐
│ LSTM Layer 2 (128 units)            │
│ return_sequences=False → [1, 128]   │ ← Output từ frame terakhir
└─────────────────────────────────────┘
  ↓
┌─────────────────────────────────────┐
│ Dropout(0.3)                        │ ← Regularization
└─────────────────────────────────────┘
  ↓
┌─────────────────────────────────────┐
│ Dense(128, ReLU) → [1, 128]         │ ← Non-linear transform
│ Activation: ReLU = max(0, x)        │
└─────────────────────────────────────┘
  ↓
┌─────────────────────────────────────┐
│ BatchNormalization → [1, 128]       │ ← Normalize features
│ μ = 0, σ = 1                        │
│ Tăng tốc hội tụ, ổn định training   │
└─────────────────────────────────────┘
  ↓
┌─────────────────────────────────────┐
│ Dense(15, Softmax) → [1, 15]        │ ← Output: 15 classes
│ Softmax: P(class) ∈ [0, 1]          │
└─────────────────────────────────────┘
```

**Tham số toàn mô hình:**
- LSTM1: 128 × (156 + 128 + 1) ≈ 37K params
- LSTM2: 128 × (128 + 128 + 1) ≈ 33K params
- Dense: 128 × 128 + 128 ≈ 17K params
- Output: 15 × 128 + 15 ≈ 2K params
- **TỔNG: ~89K parameters** (nhẹ, dễ train)

---

### 2.5 Dropout & BatchNormalization

#### Dropout(0.3)

**Nguyên lý:** Trong quá trình training, ngẫu nhiên "tắt" 30% neurons.

$$\text{Output}' = \frac{\text{Output}}{1 - p} \times \text{(random mask)}$$

**Lợi ích:**
- Tránh **co-adaptation:** Các neurons không phụ thuộc quá nhiều vào nhau
- Tránh **overfitting:** Buộc mô hình học features đa dạng
- Tạo "ensemble" ngầm định

**Trong SLR:**
```
Dropout giúp mô hình không "ghi nhớ" dữ liệu train mà
thay vào đó học được các đặc trưng gesture chung
(vị trí tay, hướng, cử động) → tốt hơn khi test với người mới
```

#### BatchNormalization

**Nguyên lý:** Chuẩn hóa input của mỗi batch về **μ = 0, σ = 1**.

$$\hat{x} = \frac{x - \mu_{\text{batch}}}{\sqrt{\sigma^2_{\text{batch}} + \epsilon}}$$

$$y = \gamma \hat{x} + \beta \quad \text{(learnable scale & shift)}$$

**Lợi ích:**
- ⚡ **Tăng tốc hội tụ:** Training nhanh hơn 10-50%
- 📊 **Ổn định:** Gradient không bộc phát hoặc biến mất
- 🎯 **Cải thiện accuracy:** Cho phép learning rate cao hơn
- 🎁 **Bonus regularization:** Hơi giảm overfitting

---

## 3. ĐÁnh GIÁ HIỆU NĂNG & METRICS

### 3.1 Tại Sao Macro F1-Score Thay Vì Accuracy?

**Vấn đề Data Imbalance:** WLASL dataset không cân bằng.

```
"hello":   5,000 mẫu
"thank":   4,500 mẫu
"please":  2,000 mẫu  ← Ít hơn
"water":   1,200 mẫu  ← Rất ít
"coffee":  800 mẫu    ← Cực ít
"time":    150 mẫu    ← Cực kỳ ít

TỔNG: ~15,000 mẫu
```

**Vấn đề với Accuracy:**

$$\text{Accuracy} = \frac{\text{TP} + \text{TN}}{\text{Total}}$$

Nếu model chỉ học được "hello" (33% data), sai hoàn toàn "coffee" (1% data):

$$\text{Accuracy} = \frac{5000}{15000} ≈ 33\% ← \text{Trông không tệ lắm!}$$

**Nhưng thực tế:** Model **thất bại hoàn toàn** trên lớp "coffee"!

**Giải pháp: Macro F1-Score**

$$\text{Precision} = \frac{\text{TP}}{\text{TP + FP}} \quad \text{(Độ chính xác)}$$

$$\text{Recall} = \frac{\text{TP}}{\text{TP + FN}} \quad \text{(Độ bao phủ)}$$

$$\text{F1} = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$

$$\text{Macro F1} = \frac{1}{15} \sum_{i=1}^{15} \text{F1}_i$$

**Ưu điểm:**
- ✅ **Cân bằng:**  Mỗi lớp weighted bằng nhau (không phụ thuộc số mẫu)
- ✅ **Công bằng:** F1 nhỏ trên lớp "coffee" → Macro F1 sẽ **thấp**, báo hiệu vấn đề
- ✅ **Cân bằng Precision & Recall:** Không chỉ focus vào TP

**Ví dụ so sánh:**

```
Model A:
- F1("hello"):    0.95 ✅
- F1("thank"):    0.90 ✅
- F1("coffee"):   0.10 ❌ (Thảm họa!)
- ...

Accuracy ≈ 0.80  ← Quá lạc quan!
Macro F1 ≈ 0.65  ← Phản ánh thực tế (có vấn đề)
```

### 3.2 Confusion Matrix & Gỡ Lỗi Mô Hình

**Định nghĩa:** Bảng [15 × 15] hiển thị:
- **Rows:** True labels (thực tế)
- **Columns:** Predicted labels (dự đoán)
- **Ô (i,j):** Số lần model dự đoán j khi true là i

**Ví dụ:**
```
True \ Pred | hello | thank | please | coffee | ...
─────────────────────────────────────────────────────
hello       |  950  |   0   |   0    |   0    | ...
thank       |   5   |  960  |  25    |   0    | ...  ← Nhầm với "please" 25 lần!
please      |   0   |  30   |  940   |   0    | ...
coffee      |   0   |   0   |   0    |  150   | ...  ← Phát hiện tốt (150/150)
...
```

**Ích lợi:**

1. **Tìm gesture dễ nhầm:**
   - "please" vs "thank you" nhầm nhiều (cử động tay tương tự)
   - → Cần **data augmentation** hoặc **collect thêm dữ liệu** để phân biệt rõ

2. **Phân tích per-class:**
   - Precision("thank") = 960 / (960 + 5 + 30) ≈ 0.95
   - Recall("thank") = 960 / (960 + 25) ≈ 0.97
   - F1("thank") ≈ 0.96 ✅ Tốt!
   
   - Precision("coffee") = 150 / 150 = 1.0 ✅
   - Recall("coffee") = 150 / 150 = 1.0 ✅
   - F1("coffee") = 1.0 ✅ Tốt!

3. **Cảnh báo class yếu:**
   - Nếu "time" bị dự đoán sai 80% → cần xem xét model architecture

---

## 4. REAL-TIME INFERENCE & SLIDING WINDOW

### 4.1 Cơ Chế Sliding Window (Cửa sổ Trượt)

**Bài toán:** Dữ liệu training là chuỗi **đã cố định 30 frames**, nhưng webcam phát sinh dữ liệu **liên tục**.

**Giải pháp:** Sử dụng **sliding window** với `deque(maxlen=30)`.

```python
from collections import deque

sequence = deque(maxlen=30)

# Từng frame từ camera
for frame in camera:
    keypoints = extract_keypoints(frame)
    sequence.append(keypoints)  # Tự động bỏ frame cũ nhất khi thêm 31st
    
    if len(sequence) == 30:
        # Đủ 30 frames → dự đoán
        prediction = model.predict(sequence)
```

**Hình minh họa:**

```
Frames:  [F1] [F2] [F3] ... [F29] [F30] [F31] [F32]
                                          ↑
                                    Sliding window
         
Bước 1: Window = [F1...F30] → Predict
Bước 2: Window = [F2...F31] → Predict (F1 bị loại)
Bước 3: Window = [F3...F32] → Predict (F2 bị loại)
...
```

### 4.2 Confidence Threshold (Ngưỡng Tin Cậy)

**Vấn đề:** Model luôn đưa ra dự đoán, nhưng không phải lúc nào cũng tin cậy.

```python
prediction = model.predict(sequence)  # Shape: [1, 15]
confidence = np.max(prediction[0])    # Xác suất cao nhất

if confidence > 0.85:
    word = TARGET_WORDS[np.argmax(prediction[0])]
    display_on_screen(word)
else:
    display_on_screen("?")  # Chưa rõ ràng
```

**Ý nghĩa:** 
- Confidence 0.95 = 95% chắc chắn → Hiển thị từ
- Confidence 0.60 = 60% chắc chắn → Quá thấp, hiển thị "?"
- **Threshold 0.85** là điểm cân bằng tốt (không quá khắt, không quá nới)

### 4.3 Trích Xuất Keypoints Chính Xác

**QUAN TRỌNG:** Thứ tự trích xuất **PHẢI khớp** giữa train và test!

```python
def extract_keypoints(results):
    """Phải trích xuất theo thứ tự cố định"""
    
    # 1. Left Hand: 21 điểm × 3 = 63 features
    if results.left_hand_landmarks:
        left = np.array([[lm.x, lm.y, lm.z] 
                        for lm in results.left_hand_landmarks.landmark]).flatten()
    else:
        left = np.zeros(63)
    
    # 2. Right Hand: 21 điểm × 3 = 63 features
    if results.right_hand_landmarks:
        right = np.array([[lm.x, lm.y, lm.z] 
                         for lm in results.right_hand_landmarks.landmark]).flatten()
    else:
        right = np.zeros(63)
    
    # 3. Pose: 10 điểm (11-20) × 3 = 30 features
    if results.pose_landmarks:
        pose = np.array([[results.pose_landmarks.landmark[i].x,
                         results.pose_landmarks.landmark[i].y,
                         results.pose_landmarks.landmark[i].z]
                        for i in range(11, 21)]).flatten()
    else:
        pose = np.zeros(30)
    
    # Nối: 63 + 63 + 30 = 156 ✅
    return np.concatenate([left, right, pose])
```

**Lý do:**
- Nếu sai thứ tự → Dữ liệu vào model bị "xáo trộn" → Dự đoán hoàn toàn sai
- Train dùng [Left, Right, Pose] nhưng test dùng [Pose, Left, Right] → **Mô hình không nhận ra**

---

## 5. QUEUEY PIPELINE HOÀN CHỈNH

```
[1_train_pipeline.py]
    ↓
Step 1: Giải nén WLASL_NPY_DATA.zip
    ↓
Step 2: Lọc 15 từ vựng & Load .npy files
    ↓
Step 3: Tiền xử lý (LabelEncoder, OneHot, Split)
    ↓
Step 4: Xây dựng LSTM & Train (100 epochs)
    ↓
Step 5: Đánh giá (F1, Confusion Matrix, Report)
    ↓
📊 Output: lstm_extended.h5

[2_test_webcam.py]
    ↓
Load: lstm_extended.h5
    ↓
Bật camera → MediaPipe Holistic
    ↓
Sliding window (30 frames)
    ↓
Predict khi len(sequence) == 30
    ↓
Hiển thị từ nếu confidence > 0.85
    ↓
📺 Real-time inference
```

---

## 6. THAM KHẢO (REFERENCES)

[1] S. Hochreiter and J. Schmidhuber, "Long short-term memory," *Neural Computation*, vol. 9, no. 8, pp. 1735–1780, 1997. [Online]. Available: https://doi.org/10.1162/neco.1997.9.8.1735

[2] M. A. Al-Fahoum et al., "Arabic Sign Language Recognition Based on Deep Learning and MediaPipe Landmarks," *IEEE Access*, vol. 9, pp. 132286–132293, 2021. [Online]. Available: https://doi.org/10.1109/ACCESS.2021.3115281

[3] Google Research, "MediaPipe: Cross-platform Framework for Building Multimodal ML Pipelines," 2021. [Online]. Available: https://github.com/google/mediapipe

[4] A. Graves, "Generating Sequences With Recurrent Neural Networks," *arXiv preprint*, 2013. [Online]. Available: https://arxiv.org/abs/1308.0850

---

**✅ Báo cáo kỹ thuật hoàn chỉnh. Sẵn sàng nộp đồ án!**
