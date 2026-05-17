# 🎯 PROJECT TRACKER: Hệ Thống Hỗ Trợ Giao Tiếp - Chuyển Đổi Ngôn Ngữ Ký Hiệu Sang Văn Bản

**Trạng thái cập nhật:** 7 tháng 5 năm 2026 | **Phiên bản:** 1.0.0

---

## 📋 I. THÔNG TIN DỰ ÁN & MÔ TẢ BÀI TOÁN

### Tên Đề Tài
**🤝 Hệ Thống Hỗ Trợ Giao Tiếp: Chuyển Đổi Ngôn Ngữ Ký Hiệu Sang Văn Bản**

### Lý Do & Mục Đích
- **Vấn đề:** Người khiếm thính gặp khó khăn tiếp cận các dịch vụ công và giao tiếp hàng ngày
- **Giải pháp:** Ứng dụng AI chuyển đổi ngôn ngữ ký hiệu thành văn bản/giọng nói real-time
- **Tác động:** Cầu nối giao tiếp, nâng cao chất lượng cuộc sống cho cộng đồng khiếm thính

### Quy Trình Input → Output
```
📹 VIDEO/CAMERA
      ↓
🎬 Trích xuất Landmark (21 điểm tay + Face landmarks)
      ↓
🧠 Xử lý qua Dual-Stream Network (Nhánh A + B)
      ↓
💬 Kết hợp ngữ nghĩa (Sentiment + Vocabulary)
      ↓
📝 TEXT / 🔊 SPEECH OUTPUT
```

---

## 📊 II. TÌM HIỂU BỘ DỮ LIỆU

### Nguồn Dữ Liệu
| Nguồn | Mô Tả | Kích Thước |
|------|-------|-----------|
| **WLASL** | World-level ASL Dataset (chuẩn quốc tế) | ~2,000 words |
| **Custom VSL** | Vietnamese Sign Language (tự thu) | 2,000+ mẫu |
| **Tổng** | Dataset kết hợp | ~4,000+ samples |

### Định Dạng Dữ Liệu

**Loại dữ liệu:** Chuỗi tọa độ Landmark đã chuẩn hóa

```
📁 data/
├── raw/
│   └── video files (MP4/AVI) - Raw video từ camera
├── landmarks/
│   └── *.npy files - Numpy arrays [30, 156]
│       ├─ 30: Số frame trong mỗi chuỗi
│       └─ 156: Features (21 điểm tay × 4 + Face features × 4)
└── labels/
    └── *.csv - Nhãn cho từng mẫu
```

### Cấu Trúc Tensor Dữ Liệu
```
Shape: [30, 156]
├─ Dimension 0 (30): Chuỗi thời gian - 30 frames liên tiếp
├─ Dimension 1 (156): Features
│  ├─ Left Hand: [x, y, z, conf] × 21 = 84 dimensions
│  ├─ Right Hand: [x, y, z, conf] × 21 = 84 dimensions
│  └─ Face Landmarks: [x, y, z, conf] × 4 = 16 dimensions
└─ Giá trị: Float32 trong khoảng [0, 1] (chuẩn hóa)
```

### Nhãn (Labels)

#### 🔵 Nhánh A: Từ Vựng Rời Rạc
- **Mục đích:** Nhận diện từ/cụm từ cụ thể trong ngôn ngữ ký hiệu
- **Ví dụ:** "hello", "thank_you", "help", "please", v.v.
- **Số lớp:** 100+ từ vựng
- **Format:** Integer class ID (0, 1, 2, ..., 99)

#### 🟡 Nhánh B: Biểu Cảm/Trạng Thái
- **Mục đích:** Nhận diện ngữ cảnh cảm xúc (Sentiment)
- **Phân loại:** 
  - `0`: Trung tính (Neutral) - Khuôn mặt bình thường
  - `1`: Khẳng định (Affirmative) - Mặt vui, gật đầu
  - `2`: Phủ định (Negative) - Mặt buồn, lắc đầu
- **Cách trích xuất:** 4 chỉ số hình học mặt (eyebrow height, mouth width, head tilt, eye contact)
- **Format:** Integer (0, 1, 2)

#### 📌 Late Fusion Rule
```
OUTPUT = Vocabulary(Nhánh A) + Sentiment(Nhánh B)

Ví dụ:
├─ "thank_you" + "Khẳng định" → "Cảm ơn rất nhiều"
├─ "thank_you" + "Trung tính" → "Cảm ơn"
└─ "thank_you" + "Phủ định" → "KHÔNG cảm ơn"
```

---

## 📈 III. THƯỚC ĐO ĐÁNH GIÁ (METRICS)

### Metrics Chính
| Metric | Công Thức | Tầm Quan Trọng | Lý Do |
|--------|-----------|----------------|------|
| **F1-Score** 🎯 | 2 × (P×R)/(P+R) | **CHÍNH** | Cân bằng Precision & Recall, phù hợp dữ liệu không cân bằng |
| **WER** | Edit Distance / Total | Cao | Word Error Rate - thước đo phổ biến trong Speech Recognition |
| **Confusion Matrix** | N×N matrix | Cao | Xác định lỗi giữa các lớp, phát hiện weak classes |

### Metrics Bổ Sung
| Metric | Mục Đích |
|--------|---------|
| **Accuracy** | Tham khảo (không phải metric chính) |
| **Precision & Recall** | Phân tích chi tiết từng lớp |
| **Top-5 Accuracy** | Đánh giá top-5 predictions gần đúng |

### Lý Do Không Dùng Accuracy
```
❌ Accuracy = (TP + TN) / Total
   → Không phù hợp khi:
   ├─ Dữ liệu mất cân bằng (VD: 80% lớp "hello", 5% lớp "sorry")
   ├─ Chi phí sai lầm không đều (sai "help" nguy hiểm hơn sai "ok")
   └─ Model có thể học vẹt lớp majority, F1-Score vẫn cao

✅ F1-Score tốt hơn vì:
   ├─ Cân bằng Precision & Recall
   ├─ Phạt nặng các false negatives
   └─ Phù hợp với đặc thù của bài toán
```

---

## 🧠 IV. KIẾN TRÚC SONG HÀNH (DUAL-STREAM)

### 📐 Sơ Đồ Kiến Trúc
```
                    ┌──────────────────────────┐
                    │   Input: [30, 156]       │
                    └────────────┬─────────────┘
                                 │
                 ┌───────────────┼───────────────┐
                 │               │               │
         ┌───────▼────────┐   ┌──▼──────────┐  └─▶ Face Landmarks
         │   Nhánh A      │   │  Nhánh B    │     (4 chỉ số)
         │  (Vocabulary)  │   │ (Sentiment) │
         └────────┬───────┘   └──┬──────────┘
                  │              │
         ┌────────▼───────┐   ┌──▼──────────┐
         │  LSTM/         │   │  SVM/       │
         │  Transformer   │   │  RandomFor. │
         │  (Dynamic)     │   │  (Static)   │
         └────────┬───────┘   └──┬──────────┘
                  │              │
                  └──────┬───────┘
                         │
                  ┌──────▼──────┐
                  │ Late Fusion │
                  │  (Merger)   │
                  └──────┬──────┘
                         │
            ┌────────────▼────────────┐
            │  Semantic Combination   │
            │  Output: Text + Meaning │
            └────────────────────────┘
```

### Nhánh A: Ký Hiệu Tay & Pose (Dynamic)

**Input:** 
- Left Hand Landmarks: 21 điểm × 4 = 84 features
- Right Hand Landmarks: 21 điểm × 4 = 84 features
- Total: 168 features/frame × 30 frames = [30, 168]

**Model:** LSTM hoặc Transformer
```python
# Ví dụ LSTM
Input [30, 168]
  ↓
LSTM Layer 1: 128 units
  ↓
LSTM Layer 2: 64 units
  ↓
Dropout + Dense(32)
  ↓
Output: [num_vocabulary_classes]
```

**Output:** Vocabulary ID (class label)

### Nhánh B: Biểu Cảm Mặt (Static)

**Input:** 4 chỉ số hình học khuôn mặt
```python
Face Features:
├─ Eyebrow Height: Cao/Thấp (signal of emotion)
├─ Mouth Width: Rộng/Hẹp (smile indicator)
├─ Head Tilt: Độ nghiêng (confirmation/negation)
└─ Eye Contact Duration: Thời gian nhìn (confidence)
```

**Model:** SVM / Random Forest
```python
# Input: [4] static features
Input [4,]
  ↓
Scaling (StandardScaler)
  ↓
SVM (RBF kernel) hoặc RandomForest
  ↓
Output: [0/1/2] (Neutral/Affirmative/Negative)
```

**Output:** Sentiment Label (0=Neutral, 1=Affirmative, 2=Negative)

### Late Fusion Strategy

**Cách kết hợp:**
```python
def fuse_predictions(vocab_id, sentiment_id, rules_dict):
    """
    vocab_id: 0-99 (ví dụ: 5 = "thank_you")
    sentiment_id: 0-2 (0=Neutral, 1=Affirmative, 2=Negative)
    
    Output: Final predicted text
    """
    base_text = rules_dict[vocab_id]  # "thank_you"
    
    if sentiment_id == 0:  # Neutral
        return base_text
    elif sentiment_id == 1:  # Affirmative
        return base_text + " (with confidence)"  # "thank_you (with confidence)"
    elif sentiment_id == 2:  # Negative
        return "NOT " + base_text  # "NOT thank_you"
```

---

## 🗺️ V. ROADMAP & NHẬT KÝ TIẾN ĐỘ

### Phase 1: Khởi Tạo & Thu Thập Dữ Liệu
- [x] **Khởi tạo Camera và trích xuất Landmark cơ bản**
  - ✅ Ngày hoàn thành: 6/5/2026
  - ✅ Files: `test.py`, `hand_landmarks.py`
  - ✅ Kết quả: Trích xuất 21 điểm tay + Face landmarks realtime

- [x] **Xây dựng cấu trúc thư mục Data (Folder Structure)**
  - ✅ Ngày hoàn thành: 7/5/2026
  - ✅ Folders: `data/landmarks/`, `data/labels/`, `models/`, `scripts/`, `utils/`
  - ✅ Chuẩn bị sẵn sàng cho Phase 1

- [x] **Viết script `data_collection.py` - Auto-save .npy files**
  - ✅ Ngày hoàn thành: 7/5/2026
  - ✅ Files: `scripts/data_collection.py`, `utils/landmark_extractor.py`
  - ✅ Tính năng: Thu thập [30, 184] tensor, lưu .npy + metadata .csv
  - ✅ UI: Interactive camera feed + status display

- [x] **Tạo file quản lý môi trường Conda (`environment.yml`)**
  - ✅ Ngày hoàn thành: 8/5/2026
  - ✅ File: `environment.yml` (Python 3.11 + 15 thư viện)
  - ✅ Tự động hóa: `conda env create -f environment.yml`
  - ✅ Thư viện: opencv, mediapipe, tensorflow, customtkinter, scikit-learn, pandas

- [ ] **Thu thập dữ liệu Custom WLASL (2,000+ mẫu)**
  - 📌 Tiến độ: 0%
  - 🎯 Deadline: 20/5/2026
  - 📝 Task: Chạy `data_collection.py` để tạo dataset

### Phase 2: Xây Dựng Nhánh A (Vocabulary - LSTM)
- [ ] **Xây dựng & Huấn luyện Nhánh A (LSTM)**
  - 📌 Tiến độ: 0%
  - 🎯 Deadline: 30/5/2026
  - 📝 Task: Tạo `train_lstm.py`, huấn luyện trên [30, 156] data
  - 🎯 Target F1-Score: > 0.85

### Phase 3: Xây Dựng Nhánh B (Sentiment - SVM)
- [ ] **Xây dựng & Huấn luyện Nhánh B (SVM)**
  - 📌 Tiến độ: 0%
  - 🎯 Deadline: 5/6/2026
  - 📝 Task: Trích 4 chỉ số mặt, huấn luyện SVM
  - 🎯 Target Accuracy: > 0.90

### Phase 4: Tích Hợp & UI
- [ ] **Tích hợp Dual-Stream & Late Fusion**
  - 📌 Tiến độ: 0%
  - 🎯 Deadline: 10/6/2026
  - 📝 Task: Tạo `inference.py` - kết hợp 2 nhánh

- [ ] **Xây dựng UI với CustomTkinter**
  - 📌 Tiến độ: 0%
  - 🎯 Deadline: 15/6/2026
  - 📝 Task: Tạo `app.py` - Camera + Text Output + Status Board

- [ ] **Testing & Optimization**
  - 📌 Tiến độ: 0%
  - 🎯 Deadline: 20/6/2026
  - 📝 Task: Test real-time, tối ưu speed, fix bugs

---

## 🚀 VI. HƯỚNG DẪN CHẠY & GIAO DIỆN (GUI)

### Yêu Cầu Hệ Thống
```
Python: 3.11+
RAM: 8GB (khuyến nghị 16GB)
GPU: CUDA 11.8+ (nếu có)
OS: Windows 10/11 / macOS / Linux
```

### Cài Đặt Môi Trường
```bash
# 1. Tạo virtual environment
python -m venv venv

# 2. Kích hoạt môi trường
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# 3. Cài đặt dependencies
pip install -r requirements.txt

# 4. Chạy ứng dụng chính
python app.py
```

### Cấu Trúc UI Dự Kiến

```
╔══════════════════════════════════════════════════════════════╗
║  🤝 SIGN LANGUAGE TO TEXT TRANSLATION SYSTEM                 ║
╠══════════════════════════════════════════════════════════════╣
║                                                               ║
║  ┌──────────────────────┐       ┌──────────────────────┐    ║
║  │                      │       │  📊 STATUS BOARD     │    ║
║  │                      │       ├──────────────────────┤    ║
║  │   📹 CAMERA FEED     │       │ Branch A: LSTM      │    ║
║  │   (21 Landmarks)     │       │ Confidence: 98.5%   │    ║
║  │                      │       │                     │    ║
║  │   [Real-time video   │       │ Branch B: SVM       │    ║
║  │    with landmarks]   │       │ Sentiment: Positive │    ║
║  │                      │       │                     │    ║
║  └──────────────────────┘       │ FPS: 28             │    ║
║                                 │ Latency: 45ms       │    ║
║  ┌──────────────────────────────└──────────────────────┘    ║
║  │  📝 TRANSLATED TEXT OUTPUT                               ║
║  ├──────────────────────────────────────────────────────────┤
║  │  "Thank you very much!"                                  │
║  │                                                          ║
║  │  [Confidence: 0.92] [Vocab ID: 15] [Sentiment: Positive]║
║  └──────────────────────────────────────────────────────────┘
║                                                               ║
║  [🎥 Start] [📹 Stop] [💾 Save] [⚙️ Settings] [❌ Exit]      ║
╚══════════════════════════════════════════════════════════════╝
```

### Các Thành Phần Chính
- **Camera Feed (Giữa):** Hiển thị video realtime với 21 landmark points
- **Status Board (Phải):** Confidence scores, FPS, latency, sentiment indicator
- **Text Output (Dưới):** Hiển thị text dịch + metadata
- **Controls (Dưới cùng):** Nút Start/Stop/Save/Settings/Exit

---

## 📁 VII. CẤU TRÚC THƯ MỤC DỰ ÁN

```
ProjectPython/
├── 📄 README.md                    # Tài liệu chính
├── 📄 PROJECT_TRACKER.md           # File này
├── 📄 requirements.txt             # Dependencies
│
├── 📁 scripts/                     # Các script chính
│   ├── data_collection.py          # Thu thập dữ liệu → .npy
│   ├── train_lstm.py               # Huấn luyện Nhánh A
│   ├── train_svm.py                # Huấn luyện Nhánh B
│   ├── inference.py                # Infer & fusion
│   └── app.py                      # GUI chính
│
├── 📁 data/                        # Dữ liệu
│   ├── raw/                        # Video files thô
│   ├── landmarks/                  # .npy files [30, 156]
│   ├── labels/                     # .csv nhãn
│   └── processed/                  # Dữ liệu đã xử lý
│
├── 📁 models/                      # Weights & Models
│   ├── lstm_branch_a.h5            # LSTM trained model
│   ├── svm_branch_b.pkl            # SVM model
│   └── fusion_rules.json            # Late fusion rules
│
├── 📁 utils/                       # Hàm tiện ích
│   ├── landmark_extractor.py       # Extract landmarks
│   ├── data_preprocessor.py        # Chuẩn hóa dữ liệu
│   ├── face_emotion.py             # Trích 4 chỉ số mặt
│   └── metrics.py                  # F1-Score, WER, confusion matrix
│
└── 📁 notebooks/                   # Jupyter notebooks (EDA, debugging)
    ├── 01_eda_landmarks.ipynb      # Phân tích exploratory
    └── 02_model_evaluation.ipynb   # Đánh giá model
```

---

## 💾 VIII. VERSIONS & CHANGELOG

| Phiên bản | Ngày | Thay Đổi |
|-----------|------|---------|
| v1.0.0 | 7/5/2026 | ✅ Tạo PROJECT_TRACKER.md, hoàn thành Phase 1 setup |
| v0.1.0 | 6/5/2026 | ✅ Camera + Landmark extraction ready |

---

## 📞 NOTES & CONTACT

- **Người phát triển:** AI Engineer Team
- **Ngôn ngữ:** Python 3.11+
- **Framework:** TensorFlow/Keras, Scikit-learn, MediaPipe
- **License:** Open Source
- **Cập nhật cuối cùng:** 7 tháng 5 năm 2026

---

**🎯 Tiếp theo: Xây dựng cấu trúc thư mục & `data_collection.py`**
