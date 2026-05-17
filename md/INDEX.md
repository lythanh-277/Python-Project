# 📚 DOCUMENTATION INDEX

## 🎯 BẮTĐẦU TỪ ĐÂY

### 1. **[QUICK_START.md](QUICK_START.md)** ⚡ **[ĐỌCTRƯỚC]**
   - Hướng dẫn chạy nhanh
   - Cách sử dụng `data_collection.py`
   - Tips thu thập dữ liệu
   - Troubleshooting

### 2. **[PROJECT_TRACKER.md](PROJECT_TRACKER.md)** 📊 **[THEO DÕI TIẾN ĐỘ]**
   - Mô tả bài toán & đề tài
   - Dataset information
   - Metrics & evaluation
   - Roadmap với checklist tiến độ
   - Cập nhật tự động

### 3. **[ARCHITECTURE.md](ARCHITECTURE.md)** 🧠 **[KIẾN TRÚC CHI TIẾT]**
   - Kiến trúc Dual-Stream
   - Nhánh A: LSTM (Vocabulary)
   - Nhánh B: SVM (Sentiment)
   - Late Fusion mechanism
   - Data flow diagram
   - Latency budget

---

## 📖 HƯỚNG DẪN CHI TIẾT

### 4. **[README.md](README.md)**
   - Tổng quan dự án
   - Yêu cầu hệ thống
   - Cài đặt môi trường
   - 21 điểm trên khung tay
   - Cấu trúc folder

### 5. **[USAGE.md](USAGE.md)**
   - Giải thích CHI TIẾT lỗi ban đầu
   - Setup môi trường từng bước
   - 3 chế độ chạy khác nhau
   - Thu thập & lưu dữ liệu
   - Huấn luyện mô hình

---

## 🐍 FILE CODE

### Main Scripts
```
scripts/
├── data_collection.py      ✅ Thu thập dữ liệu → .npy files
├── train_lstm.py           (sắp tới)
├── train_svm.py            (sắp tới)
└── inference.py            (sắp tới)
```

### Utilities
```
utils/
├── __init__.py             
└── landmark_extractor.py   ✅ Hàm tiện ích + LandmarkExtractor class
```

### Original Test Files
```
├── test.py                 ✅ Xem landmarks trực tiếp
├── hand_landmarks.py       ✅ Lấy 21 điểm + in ra console
└── collect_data.py         (dùng scripts/data_collection.py thay vào)
```

---

## 📁 CẤUTRÚC THƯ MỤC

```
ProjectPython/
│
├── 📋 DOCUMENTATION (Hướng dẫn)
│   ├── README.md                  ← Tổng quan
│   ├── QUICK_START.md             ← Chạy nhanh
│   ├── PROJECT_TRACKER.md         ← Theo dõi tiến độ
│   ├── ARCHITECTURE.md            ← Kiến trúc
│   ├── USAGE.md                   ← Hướng dẫn chi tiết
│   └── INDEX.md                   ← File này
│
├── 🐍 SCRIPTS (Code chính)
│   ├── data_collection.py         ✅ (Phase 1)
│   ├── train_lstm.py              (Phase 2)
│   ├── train_svm.py               (Phase 3)
│   └── inference.py               (Phase 4)
│
├── 📊 DATA (Dữ liệu)
│   ├── raw/                       (Video gốc)
│   ├── landmarks/                 ✅ (.npy files)
│   ├── labels/                    ✅ (metadata.csv)
│   └── processed/                 (Dữ liệu xử lý)
│
├── 🧠 MODELS (Weights)
│   ├── lstm_branch_a.h5           (sắp tới)
│   ├── svm_branch_b.pkl           (sắp tới)
│   └── fusion_rules.json          (sắp tới)
│
├── 🔧 UTILS (Tiện ích)
│   ├── __init__.py                ✅
│   ├── landmark_extractor.py      ✅
│   ├── data_preprocessor.py       (sắp tới)
│   ├── face_emotion.py            (sắp tới)
│   └── metrics.py                 (sắp tới)
│
├── 📓 NOTEBOOKS (Jupyter)
│   ├── 01_eda_landmarks.ipynb     (sắp tới)
│   └── 02_model_evaluation.ipynb  (sắp tới)
│
└── ⚙️ CONFIG
    ├── requirements.txt            ✅
    └── .gitignore                 (nếu cần)
```

---

## 🗺️ LEARNING PATH

### Bước 1: Hiểu Bài Toán (5 phút)
```
Đọc: PROJECT_TRACKER.md → Sections I & II
```

### Bước 2: Setup Môi Trường (10 phút)
```
Đọc: QUICK_START.md → Section 1
Chạy: pip install -r requirements.txt
```

### Bước 3: Hiểu Kiến Trúc (20 phút)
```
Đọc: ARCHITECTURE.md → Overview + 2 branches
```

### Bước 4: Chạy Demo (30 phút)
```
Đọc: QUICK_START.md → Section 2
Chạy: python scripts/data_collection.py
Thu thập 5-10 mẫu gesture
```

### Bước 5: Phân Tích Dữ Liệu (15 phút)
```
Đọc: QUICK_START.md → Section 5 "Kiểm tra dữ liệu"
Chạy: Python script để visualize .npy files
```

### Bước 6: Huấn Luyện Nhánh A (60 phút) [SẮP TỚI]
```
Đọc: ARCHITECTURE.md → Section "Training Strategy"
Chạy: python scripts/train_lstm.py
```

### Bước 7: Huấn Luyện Nhánh B (30 phút) [SẮP TỚI]
```
Chạy: python scripts/train_svm.py
```

### Bước 8: Tích Hợp & Test (45 phút) [SẮP TỚI]
```
Chạy: python scripts/inference.py
Test realtime inference
```

---

## 🎯 CURRENT STATUS

| Thành phần | Status | Link |
|-----------|--------|------|
| ✅ Camera Setup | Done | [test.py](test.py) |
| ✅ Landmark Extraction | Done | [hand_landmarks.py](hand_landmarks.py) |
| ✅ Data Collection Script | Done | [scripts/data_collection.py](scripts/data_collection.py) |
| ✅ Utils Library | Done | [utils/landmark_extractor.py](utils/landmark_extractor.py) |
| ✅ Documentation | Done | [INDEX.md](INDEX.md) |
| 🔄 Collect Real Data | In Progress | [QUICK_START.md#Thu-thập-dữ-liệu-gesture](QUICK_START.md) |
| ⏳ Train LSTM | TODO | [scripts/train_lstm.py] |
| ⏳ Train SVM | TODO | [scripts/train_svm.py] |
| ⏳ Integration & UI | TODO | [scripts/inference.py] |

---

## 📞 QUICK REFERENCE

### Commands
```bash
# Thu thập dữ liệu
python scripts/data_collection.py

# Xem landmarks realtime
python hand_landmarks.py

# Test demo (sắp tới)
python scripts/inference.py

# Xem metadata
cat data/labels/metadata.csv
```

### Python API
```python
# Import utilities
from utils import LandmarkExtractor, FaceFeatureExtractor

# Extract landmarks
landmarks = LandmarkExtractor.extract_from_results(mediapipe_results)

# Extract face sentiment
features = FaceFeatureExtractor.extract_sentiment_features(results)
sentiment = FaceFeatureExtractor.predict_sentiment(features)
```

### Data Format
```python
# Load .npy file
import numpy as np
landmarks = np.load('data/landmarks/hello_affirmative_20260507_123456.npy')
print(landmarks.shape)  # (30, 184)

# Load metadata
import pandas as pd
df = pd.read_csv('data/labels/metadata.csv')
print(df)
```

---

## 🆘 HELP & SUPPORT

| Câu hỏi | Hướng dẫn |
|--------|---------|
| **Bắt đầu từ đâu?** | → [QUICK_START.md](QUICK_START.md) |
| **Muốn hiểu kiến trúc?** | → [ARCHITECTURE.md](ARCHITECTURE.md) |
| **Gặp lỗi?** | → [USAGE.md](USAGE.md) Section Troubleshooting |
| **Xem tiến độ?** | → [PROJECT_TRACKER.md](PROJECT_TRACKER.md) Section V |
| **Cần code để dùng?** | → [scripts/](scripts/) folder |

---

## 🔄 VERSION HISTORY

| Version | Date | Changes |
|---------|------|---------|
| v1.0.0 | 7/5/2026 | ✅ Initial release - Full Phase 1 complete |
| v0.1.0 | 6/5/2026 | ✅ Camera + Landmark extraction |

---

**🎉 Happy Coding! Bắt đầu với [QUICK_START.md](QUICK_START.md)**
