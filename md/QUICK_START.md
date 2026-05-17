# 🚀 QUICK START GUIDE - Bắt Đầu Nhanh

## 1️⃣ CÀI ĐẶT MÔI TRƯỜNG (Lần đầu)

```bash
# Bước 1: Vào folder dự án
cd C:\Users\ACER\ProjectPython

# Bước 2: Kích hoạt Python 3.11
C:/Users/ACER/AppData/Local/Programs/Python/Python311/python.exe -m pip install -r requirements.txt

# Bước 3: Kiểm tra cài đặt
C:/Users/ACER/AppData/Local/Programs/Python/Python311/python.exe -c "import mediapipe, cv2; print('✅ Cài đặt OK!')"
```

---

## 2️⃣ THU THẬP DỮ LIỆU GESTURE

### Bước 1: Chạy script thu thập
```bash
C:/Users/ACER/AppData/Local/Programs/Python/Python311/python.exe scripts/data_collection.py
```

### Bước 2: Giao diện sẽ hiển thị

```
============================================================================
📊 HAND LANDMARKS DATA COLLECTION SYSTEM
============================================================================
🎯 Mục đích: Thu thập dữ liệu gesture và lưu thành Numpy arrays
📐 Format: [30 frames, 184 features] (.npy files)

🤟 Nhập tên gesture (hoặc 'q' để thoát): 
```

### Bước 3: Nhập thông tin

**Ví dụ 1: Thu thập "hello"**
```
🤟 Nhập tên gesture: hello

📌 Chọn trạng thái cảm xúc:
  0 = Neutral (Trung tính)
  1 = Affirmative (Khẳng định)
  2 = Negative (Phủ định)
Nhập (0/1/2, mặc định 0): 1
```

### Bước 4: Ghi dữ liệu

**Camera sẽ mở:**
```
==============================================================================
🎬 Thu thập: HELLO (affirmative)
==============================================================================
📌 Chạy khi sẵn sàng để bắt đầu ghi
⌨️  [SPACE] = Bắt đầu/Dừng
⌨️  [q] = Thoát
==============================================================================

[Cửa sổ camera mở]
🔴 WAITING...
Gesture: hello | Sentiment: affirmative
```

**Nhấn SPACE để bắt đầu:**
```
🟢 Bắt đầu ghi...
🟢 RECORDING: 1/30
🟢 RECORDING: 2/30
...
🟢 RECORDING: 30/30

✅ Đã thu thập đủ 30 frames!
```

### Bước 5: Dữ liệu sẽ được lưu

```
✅ Lưu landmarks: data/landmarks/hello_affirmative_20260507_123456.npy
✅ Lưu metadata: data/labels/metadata.csv

💾 Data shape: (30, 184)
```

---

## 📊 CẤU TRÚC DỮ LIỆU ĐƯỢC LƯU

### File .npy (Numpy Binary)
```
data/landmarks/
├── hello_affirmative_20260507_123456.npy        [30 × 184]
├── hello_neutral_20260507_123457.npy            [30 × 184]
├── thank_you_affirmative_20260507_123458.npy    [30 × 184]
└── ...
```

**Cấu trúc [30, 184]:**
```
Shape: (30, 184)
├─ Dimension 0: 30 frames liên tiếp
└─ Dimension 1: 184 features
   ├─ [0:84]: Left Hand (21 điểm × 4)
   ├─ [84:168]: Right Hand (21 điểm × 4)
   └─ [168:184]: Face (4 chỉ số × 4)
```

### File .csv (Metadata)
```
data/labels/metadata.csv

gesture,sentiment,timestamp,npy_file,shape,num_frames
hello,affirmative,20260507_123456,data/landmarks/hello_affirmative_20260507_123456.npy,"(30, 184)",30
hello,neutral,20260507_123457,data/landmarks/hello_neutral_20260507_123457.npy,"(30, 184)",30
thank_you,affirmative,20260507_123458,data/landmarks/thank_you_affirmative_20260507_123458.npy,"(30, 184)",30
```

---

## 💡 TIPS THU THẬP DỮ LIỆU

### ✅ CÓ NÊN
- **Độ sáng tốt:** Đảm bảo camera nhìn rõ tay và khuôn mặt
- **Tay ở giữa frame:** Di chuyển nhẹ nhàng, không quá nhanh
- **Thu thập nhiều lần:** 5-10 lần mỗi gesture để dữ liệu đa dạng
- **Có sentiment khác nhau:** Thu thập cùng gesture với các cảm xúc khác nhau
- **Ngoài tay:** Để tay trần, không đeo đồ trang sức rườm rà

### ❌ KHÔNG NÊN
- **Ánh sáng kém:** Landmarks sẽ không được phát hiện
- **Tay ra khỏi frame:** Dữ liệu sẽ bị mất
- **Ghi quá nhanh:** Nhấn SPACE sớm, để tay còn ngoài frame
- **Chỉ ghi 1 lần:** Sẽ bị overfitting, model không tổng quát được
- **Quay mặt quá sang:** Khuôn mặt ngoài khoảng nhìn thấy

---

## 📁 FOLDER STRUCTURE HIỆN TẠI

```
ProjectPython/
├── scripts/
│   ├── data_collection.py     ← Chạy file này để thu thập
│   ├── train_lstm.py          (sắp tới)
│   ├── train_svm.py           (sắp tới)
│   └── inference.py           (sắp tới)
│
├── data/
│   ├── landmarks/             ← .npy files được lưu ở đây
│   ├── labels/                ← metadata.csv ở đây
│   ├── raw/                   (để video gốc)
│   └── processed/             (dữ liệu xử lý)
│
├── utils/
│   ├── __init__.py
│   └── landmark_extractor.py  ← Hàm tiện ích
│
├── models/                    ← Weights model (sắp tới)
├── notebooks/                 ← Jupyter notebooks (sắp tới)
│
└── PROJECT_TRACKER.md         ← Theo dõi tiến độ
```

---

## 🔍 KIỂM TRA DỮ LIỆU ĐÃ LƯU

### Cách 1: Dùng Python
```python
import numpy as np
import pandas as pd

# Đọc landmarks
landmarks = np.load('data/landmarks/hello_affirmative_20260507_123456.npy')
print(landmarks.shape)  # (30, 184)
print(landmarks[0])     # Xem frame đầu tiên

# Đọc metadata
metadata = pd.read_csv('data/labels/metadata.csv')
print(metadata)
```

### Cách 2: Command line
```bash
# Liệt kê tất cả file .npy
dir data\landmarks\

# Xem metadata
type data\labels\metadata.csv
```

---

## 🎯 MỤC TIÊU THU THẬP

**Để đạt hiệu suất tốt (F1 > 0.85):**

| Gesture | Số mẫu mục tiêu | Sentiment cần |
|---------|-----------------|---------------|
| hello | 10 | Neutral, Affirmative, Negative |
| thank_you | 10 | Neutral, Affirmative, Negative |
| sorry | 10 | Neutral, Affirmative, Negative |
| yes | 10 | Neutral, Affirmative |
| no | 10 | Neutral, Negative |
| help | 8 | Neutral, Negative |
| **... (thêm các gesture khác)** | | |
| **TỔNG** | **100+** | **Cân bằng** |

---

## ⚡ KEYBOARD SHORTCUTS

| Phím | Chức năng |
|------|----------|
| **SPACE** | Bắt đầu/Dừng ghi |
| **q** | Thoát ứng dụng |

---

## 🐛 TROUBLESHOOTING

### ❌ Lỗi: "Cannot open camera"
**Giải pháp:**
- Kiểm tra quyền truy cập camera
- Đóng các ứng dụng khác dùng camera (Zoom, Teams, etc.)
- Reconnect USB camera

### ❌ Lỗi: "ModuleNotFoundError: No module named 'mediapipe'"
**Giải pháp:**
```bash
C:/Users/ACER/AppData/Local/Programs/Python/Python311/python.exe -m pip install -r requirements.txt
```

### ❌ Không phát hiện tay/khuôn mặt
**Giải pháp:**
- Tăng độ sáng
- Để tay ở giữa frame
- Di chuyển từ từ, không quá nhanh

### ❌ Lỗi: "Module 'cv2' has no attribute 'CAP_PROP_FPS'"
**Giải pháp:**
- Cài lại opencv: `pip install --upgrade opencv-python`

---

## 📞 LIÊN HỆ & HỖ TRỢ

Nếu gặp vấn đề, hãy kiểm tra:
1. **PROJECT_TRACKER.md** - Xem tiến độ
2. **README.md** - Hướng dẫn chung
3. **USAGE.md** - Hướng dẫn chi tiết

---

**🎉 Sẵn sàng chạy `scripts/data_collection.py` để bắt đầu!**
