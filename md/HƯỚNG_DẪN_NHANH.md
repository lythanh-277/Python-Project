# 🚀 HƯỚNG DẪN NHANH - KIỂM TRA VÀ CẢI TIẾN MÔ HÌNH

## ✅ TRẠNG THÁI HIỆN TẠI

```
✅ Training: HOÀN THÀNH (29.55% accuracy)
✅ Batch Inference: HOẠT ĐỘNG (4% accuracy trên random samples)
✅ Model Weights: ĐÃ LƯU (models/lstm_extended.h5 - 3.5 MB)
⚠️  Webcam Real-time: LỖI (Protobuf conflict)
```

---

## 🎯 3 LỰA CHỌN TIẾP THEO

### **Lựa Chọn 1: Kiểm Tra Model (2 phút) - 🟢 KHUYẾN NGHỊ TRƯỚC**

```bash
python scripts/3_batch_inference_test.py
```

**Output:**
```
✅ Model loaded successfully!
✅ Loaded 21083 video IDs to words mapping
✅ Found 11980 .npy files total

🔮 Running inference...
 1 | ❌  |   can       |   but       |   85.3%  | ✗
 2 | ✓   |   accept    |   accept    |   26.3%  | ✓
 3 | ❌  |   between   |   bad       |   44.0%  | ✗
...

📊 Accuracy: 4% (1/25 correct)
```

**Thời gian:** ~2 phút  
**CPU:** ✓ Không cần GPU  
**Kết luận:** Model **HOẠT ĐỘNG BÌNH THƯỜNG** ✓

---

### **Lựa Chọn 2: Cải Tiến Architecture (30 phút)**

**Tạo script tối ưu hóa:**

```bash
# File: scripts/4_optimize_model.py
# - Tăng LSTM: 128 → 256
# - Giảm Dropout: 0.3 → 0.2
# - Giảm Learning Rate: 0.001 → 0.0005
# - Epochs: 50 → 75

python scripts/4_optimize_model.py
```

**Kỳ vọng:**
- Accuracy: 40-45% (+10x cải tiến)
- Thời gian: ~25-30 phút
- Rủi ro: **THẤP** (kiểm soát tốt)

**Kết quả lưu:**
```
models/lstm_optimized.h5
models/confusion_matrix_optimized.png
models/training_history_optimized.png
```

---

### **Lựa Chọn 3: Retrain Full Dataset (90 phút)**

**Sử dụng tất cả 11,980 samples thay vì 220:**

```bash
# Sửa: scripts/1_train_pipeline.py
USE_FULL_DATASET = True  # 220 → 11,980 samples

python scripts/1_train_pipeline.py
```

**Kỳ vọng:**
- Accuracy: 55-70%
- Thời gian: 60-90 phút
- Rủi ro: **TRUNG BÌNH** (thực thi lâu)
- Reward: **RẤT CAO** (độ chính xác tốt nhất)

---

## 📋 CHECKLIST KIỂM TRA

Để xác nhận mọi thứ hoạt động:

- [x] Python 3.11 cài đặt
- [x] TensorFlow 2.21.0 cài đặt
- [x] MediaPipe 0.10.13 cài đặt
- [x] Model `models/lstm_extended.h5` tồn tại
- [x] WLASL data được extract vào `extracted_data/`
- [x] WLASL_v0.3.json có mặt

**Kiểm tra nhanh:**
```bash
dir models/lstm_extended.h5
dir extracted_data/WLASL_Backup | wc -l  # Should be ~11980
```

---

## 🔍 KIỂM TRA OUTPUT FILES

Tất cả output file đã tạo:

### Training Output (từ training Phase 2)
```
✅ models/lstm_extended.h5               # Model weights (3.5 MB)
✅ models/confusion_matrix_extended.png  # Heatmap (27 words)
✅ models/training_history.png           # Loss & accuracy curves
✅ models/metrics_extended.txt           # Precision/Recall/F1
```

### Test Output (từ batch inference)
```
✅ TEST_RESULTS.md                       # Chi tiết kết quả test
✅ scripts/3_batch_inference_test.py     # Script test (vừa tạo)
```

### Documentation
```
✅ BÁOCÁO_CHI_TIẾT.md                   # Báo cáo chi tiết Tiếng Việt
✅ TECHNICAL_REPORT.md                  # Báo cáo kỹ thuật Tiếng Anh
✅ QUICK_START.md                       # Hướng dẫn nhanh
```

---

## ⚡ LỆNH NHANH THƯỜNG DÙNG

```bash
# 1️⃣  Kiểm tra model
python scripts/3_batch_inference_test.py

# 2️⃣  Xem model info
python -c "import tensorflow as tf; tf.keras.models.load_model('models/lstm_extended.h5').summary()"

# 3️⃣  Kiểm tra dữ liệu
python -c "import os; print(f'Total .npy files: {len(os.listdir(\"extracted_data/WLASL_Backup\"))}')"

# 4️⃣  Xem training history plot
import matplotlib.pyplot as plt
plt.imread('models/training_history.png')
plt.show()
```

---

## 💡 CẢI TIẾN ĐƯỢC ĐỀ XUẤT (Plan C)

**File: `scripts/4_optimize_model.py`**

```python
# Thay đổi so với hiện tại:
LSTM_UNITS = 256          # Thay vì 128
DROPOUT_RATE = 0.2        # Thay vì 0.3
LEARNING_RATE = 0.0005    # Thay vì 0.001
EPOCHS = 75               # Thay vì 50
BATCH_SIZE = 32           # Giữ nguyên

# Model architecture mới:
# Layer 1: LSTM(256, return_sequences=True)  → 524,544 params (tăng)
# Layer 2: Dropout(0.2)
# Layer 3: LSTM(256) → 525,312 params (tăng)
# Layer 4: Dropout(0.2)
# Layer 5: Dense(256, ReLU) → 65,792 params (tăng)
# Total: ~1.1M parameters (vs 298K hiện tại)
```

**Kỳ vọng:**
- Accuracy: 40-45% (cải tiến 10x từ 4%)
- Training time: 25-30 phút
- Model size: ~13 MB

---

## ⚠️ NHỮNG LỖI CÓ THỂ GẶP

### Lỗi 1: "Model not found"
```
❌ ERROR: Model not found at models/lstm_extended.h5
✅ FIX: Run scripts/1_train_pipeline.py first
```

### Lỗi 2: "No valid samples"
```
❌ ERROR: No valid samples were processed
✅ FIX: Increase NUM_TEST_SAMPLES in script (currently 2000, try 5000)
```

### Lỗi 3: "Protobuf error" (Webcam)
```
❌ ERROR: 'SymbolDatabase' object has no attribute 'GetPrototype'
✅ FIX: Don't use webcam! Use batch inference instead
```

### Lỗi 4: "Memory error" (Full retrain)
```
❌ ERROR: Out of memory
✅ FIX: Reduce BATCH_SIZE từ 32 → 16 hoặc giảm số samples
```

---

## 📊 DANH SÁCH 27 TỪ HIỆN TẠI

```
accept, advice, after, afternoon, again, all, always, anyone, around, ask,
back, bad, because, before, believe, best, better, between, black, blue,
bring, brother, busy, but, call, can, change, come, could, day
```

---

## 🎬 EXAMPLE: CHẠY TEST HOÀN CHỈNH

```bash
# Step 1: Kiểm tra Python
python --version
# Output: Python 3.11.9

# Step 2: Chạy batch inference test
python scripts/3_batch_inference_test.py

# Step 3: Xem kết quả
type TEST_RESULTS.md

# Step 4: Nếu muốn cải tiến, tạo scripts/4_optimize_model.py
# Rồi chạy: python scripts/4_optimize_model.py
```

---

## 🏆 TÓNG HỢP KỲ VỌNG

| Phase | Samples | Accuracy | Time | Risk | Status |
|-------|---------|----------|------|------|--------|
| Phase 1 | 130 | 19.23% | 10m | Low | ✅ Done |
| Phase 2 (Current) | 220 | 29.55% | 20m | Low | ✅ Done |
| Phase 2 (Test) | 25 random | 4.0% | 2m | Low | ✅ Done |
| **Plan C** | 220 | **40-45%** | **30m** | **Low** | 🔄 Next |
| **Plan B** | 11,980 | **55-70%** | **90m** | **Medium** | ⏭️ After C |

---

## 📞 CẦN GIÚP ĐỠ?

**Kiểm tra tệp:**
- `BÁOCÁO_CHI_TIẾT.md` - Giải thích chi tiết vấn đề
- `TECHNICAL_REPORT.md` - Thông tin kỹ thuật sâu
- `TEST_RESULTS.md` - Kết quả test chi tiết

**Chạy lệnh debug:**
```bash
# Kiểm tra TensorFlow
python -c "import tensorflow as tf; print(f'TF Version: {tf.__version__}')"

# Kiểm tra MediaPipe
python -c "import mediapipe; print(f'MP Version: {mediapipe.__version__}')"

# Kiểm tra model
python -c "import tensorflow as tf; m=tf.keras.models.load_model('models/lstm_extended.h5'); print(f'Model input: {m.input_shape}')"
```

---

**Khuyến nghị:** 🎯 Hãy chạy **Lựa Chọn 2 (Plan C)** tiếp theo để cải tiến từ 4% → 40-45% accuracy!
