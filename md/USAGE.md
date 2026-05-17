# 🎯 Hướng Dẫn Chi Tiết: Từ Thu Thập Dữ Liệu Đến Nhận Diện Gesture

## 📑 Mục lục
1. [Giải thích lỗi ban đầu](#1-giải-thích-lỗi-ban-đầu)
2. [Cài đặt môi trường](#2-cài-đặt-môi-trường)
3. [Các file trong project](#3-các-file-trong-project)
4. [Hướng dẫn chi tiết sử dụng](#4-hướng-dẫn-chi-tiết-sử-dụng)
5. [Thu thập và lưu dữ liệu](#5-thu-thập-và-lưu-dữ-liệu)
6. [Bước tiếp theo](#6-bước-tiếp-theo)

---

## 1. Giải Thích Lỗi Ban Đầu

### 🔴 Vấn đề 1: Import không hoạt động
```
AttributeError: module 'mediapipe' has no attribute 'solutions'
```

**Nguyên nhân:**
- Bạn cài **mediapipe 0.10.35** - phiên bản này KHÔNG hỗ trợ `mp.solutions`
- Phiên bản 0.10.35 được thiết kế cho "MediaPipe Tasks" mới, không dùng được cách import cũ

**Giải pháp:**
```bash
# ❌ SAI - Dùng mediapipe 0.10.35
pip install mediapipe

# ✅ ĐÚNG - Dùng mediapipe 0.10.13
pip install mediapipe==0.10.13
```

---

### 🔴 Vấn đề 2: Xung đột Protobuf
```
ImportError: cannot import name 'runtime_version' from 'google.protobuf'
```

**Nguyên nhân:**
- mediapipe 0.10.35 yêu cầu `protobuf 4.25.3+`
- Nhưng phiên bản cũ của protobuf (3.20.0) không có `runtime_version`
- TensorFlow cần module này để hoạt động

**Giải pháp:**
```bash
# Xóa protobuf cũ
pip uninstall protobuf -y

# Cài đặt protobuf 4.25.9 (tương thích)
pip install protobuf==4.25.9
```

---

### 🔴 Vấn đề 3: Phiên bản Python không đúng
```
ModuleNotFoundError: No module named 'cv2'
```

**Nguyên nhân:**
- Python 3.12 không cài đặt opencv-python
- Bạn cần cài dependencies ở phiên bản Python đúng

**Giải pháp:**
```bash
# Chuyển sang Python 3.11
C:/Users/ACER/AppData/Local/Programs/Python/Python311/python.exe -m pip install -r requirements.txt
```

---

### 📊 Tóm tắt Stack hoạt động:
```
Python 3.11
    ↓
+ OpenCV 4.13.0.92 (đọc video camera)
+ MediaPipe 0.10.13 (phát hiện gesture)
+ Protobuf 4.25.9 (serialization)
+ NumPy 2.4.4 (xử lý mảng)
    ↓
✅ Hoạt động tốt
```

---

## 2. Cài Đặt Môi Trường

### Bước 1: Clone/Tải project
```bash
cd C:\Users\ACER\ProjectPython
```

### Bước 2: Cài đặt dependencies
```bash
C:/Users/ACER/AppData/Local/Programs/Python/Python311/python.exe -m pip install -r requirements.txt
```

Hoặc cài thủ công:
```bash
C:/Users/ACER/AppData/Local/Programs/Python/Python311/python.exe -m pip install opencv-python opencv-contrib-python mediapipe==0.10.13 numpy pandas protobuf==4.25.9
```

### Bước 3: Kiểm tra cài đặt
```bash
C:/Users/ACER/AppData/Local/Programs/Python/Python311/python.exe -c "import cv2, mediapipe; print('✅ All modules imported successfully!')"
```

---

## 3. Các File Trong Project

| File | Mục đích | Khi nào dùng |
|------|---------|------------|
| **test.py** | Xem landmarks trực tiếp | Test xem camera hoạt động |
| **hand_landmarks.py** | Lấy 21 điểm khung tay | Kiểm tra dữ liệu landmarks |
| **collect_data.py** | Thu thập dữ liệu gesture | Tạo dataset cho huấn luyện |
| **run.bat** | Menu chạy dễ dàng | Click để chạy các chế độ |
| **requirements.txt** | Danh sách dependencies | Cài đặt thư viện |
| **README.md** | Hướng dẫn cơ bản | Tham khảo nhanh |
| **USAGE.md** | File này | Hướng dẫn chi tiết |

---

## 4. Hướng Dẫn Chi Tiết Sử Dụng

### 🎬 Chế độ 1: Xem trực tiếp landmarks (test.py)

**Mục đích:** Kiểm tra xem camera và mediapipe hoạt động

**Cách chạy:**
```bash
C:/Users/ACER/AppData/Local/Programs/Python/Python311/python.exe test.py
```

**Kết quả:**
- Cửa sổ video hiển thị khung tay với landmarks
- Các điểm được nối với nhau bằng các đường

**Thoát:** Nhấn `q`

---

### 📍 Chế độ 2: Lấy 21 điểm khung tay (hand_landmarks.py) ⭐

**Mục đích:** Xem chính xác tọa độ của 21 điểm landmarks

**Cách chạy:**
```bash
C:/Users/ACER/AppData/Local/Programs/Python/Python311/python.exe hand_landmarks.py
```

**Kết quả (cứ mỗi 30 frames in 1 lần):**
```
================================================================================
Frame: 30 | Left Hand: ✓ | Right Hand: ✗
================================================================================

📍 LEFT HAND LANDMARKS (Tay trái):
Point  Name               X       Y       Z      Conf 
----------------------------------------------------------------------
0      Wrist             0.5234  0.4560  -0.2345  0.998
1      Thumb_CMC         0.5120  0.4890  -0.2010  0.995
2      Thumb_MCP         0.5010  0.5120  -0.1780  0.993
...
20     Pinky_Tip         0.4780  0.2340  -0.0890  0.987

💾 Left hand data shape: (21, 4)
```

**Giải thích dữ liệu:**
- **X**: Tọa độ ngang (0 = trái, 1 = phải)
- **Y**: Tọa độ dọc (0 = trên, 1 = dưới)
- **Z**: Độ sâu (âm = phía sau, dương = phía trước)
- **Conf**: Độ tin cậy (1.0 = chắc chắn nhất)

**Thoát:** Nhấn `q`

---

### 💾 Chế độ 3: Thu thập dữ liệu gesture (collect_data.py) ⭐⭐

**Mục đích:** Thu thập và lưu dữ liệu cho huấn luyện mô hình

**Cách chạy:**
```bash
C:/Users/ACER/AppData/Local/Programs/Python/Python311/python.exe collect_data.py
```

**Quy trình:**
```
1. Nhập tên cử chỉ (VD: "hello")
   → Nhập: hello
   
2. Chọn số frames (mặc định 30)
   → Nhấn ENTER (30 frames ≈ 1 giây)
   
3. Camera sẽ hiển thị:
   🔴 Chờ... → Nhấn SPACE để bắt đầu
   🟢 Thu thập... → Tay vào camera
   
4. Dữ liệu sẽ lưu vào:
   data/hello_20260506_123456.csv
```

**Cử chỉ gợi ý:**
- `hello` - Chào hỏi
- `goodbye` - Chia tay
- `thank_you` - Cảm ơn
- `sorry` - Xin lỗi
- `yes` - Đồng ý
- `no` - Từ chối
- `love` - Yêu thương
- `ok` - Tốt
- `help` - Giúp đỡ

**Kết quả:**
```
✅ Lưu thành công: data/hello_20260506_123456.csv
📊 Shape: (30, 168) (30 frames × 168 features)
```

**Giải thích CSV:**
- **30 dòng** = 30 frames
- **168 cột** = 168 features
  - 84 cột = Tay trái (21 điểm × 4 giá trị)
  - 84 cột = Tay phải (21 điểm × 4 giá trị)

---

## 5. Thu Thập Và Lưu Dữ Liệu

### Bước 1: Tạo dataset
Chạy `collect_data.py` và thu thập mỗi cử chỉ **5-10 lần**:

```bash
# Lần 1
→ Nhập: hello
→ Thu thập 30 frames
→ Lưu: data/hello_20260506_120000.csv

# Lần 2
→ Nhập: hello (lại)
→ Thu thập 30 frames
→ Lưu: data/hello_20260506_120050.csv

# Tiếp tục với các cử chỉ khác...
```

### Bước 2: Kiểm tra dữ liệu
```python
import pandas as pd

# Đọc file CSV
df = pd.read_csv('data/hello_20260506_120000.csv')
print(df.shape)  # (30, 168)
print(df.head())  # 5 dòng đầu
```

### Bước 3: Gộp dữ liệu từ nhiều file
```python
import pandas as pd
import os

# Đọc tất cả file CSV
data = []
labels = []

for file in os.listdir('data'):
    if file.endswith('.csv'):
        gesture = file.split('_')[0]  # Lấy tên cử chỉ
        df = pd.read_csv(f'data/{file}')
        data.append(df.values)
        labels.extend([gesture] * len(df))

# Ghép dữ liệu
X = np.vstack(data)
y = np.array(labels)

print(f"Dataset shape: {X.shape}")  # (N, 168)
print(f"Classes: {np.unique(y)}")   # ['goodbye', 'hello', 'thank_you', ...]
```

---

## 6. Bước Tiếp Theo

### 🤖 Huấn luyện mô hình nhận diện gesture

**Phương pháp 1: SVM (Đơn giản, Nhanh)**
```python
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
model = SVC(kernel='rbf')
model.fit(X_train, y_train)
accuracy = model.score(X_test, y_test)
print(f"Accuracy: {accuracy:.2%}")
```

**Phương pháp 2: LSTM (Nâng cao, Mạnh)**
```python
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

model = Sequential([
    LSTM(64, input_shape=(30, 168)),  # 30 frames, 168 features
    Dense(32, activation='relu'),
    Dense(num_classes, activation='softmax')
])
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(X_train, y_train, epochs=50)
```

**Phương pháp 3: Random Forest**
```python
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)
accuracy = model.score(X_test, y_test)
```

---

### 📱 Tích hợp vào ứng dụng thực tế

Sau khi có mô hình nhận diện, bạn có thể:

1. **Dịch gesture → Text**
   - hello → "Xin chào"
   - thank_you → "Cảm ơn bạn"

2. **Dịch gesture → Speech**
   - Sử dụng `pyttsx3` hoặc `gTTS`

3. **Dịch gesture → Hành động**
   - hello → Phát âm thanh chào
   - help → Mở ứng dụng hỗ trợ

---

### 🎓 Tài liệu học thêm

- **MediaPipe:** https://google.github.io/mediapipe/
- **Scikit-learn:** https://scikit-learn.org/
- **TensorFlow/Keras:** https://www.tensorflow.org/
- **OpenCV:** https://docs.opencv.org/

---

## 📋 Troubleshooting

| Vấn đề | Giải pháp |
|-------|----------|
| Camera không mở | Kiểm tra quyền truy cập, đóng app khác dùng camera |
| Không phát hiện được tay | Tay phải trực tiếp vào khung hình, lighting đủ |
| Dữ liệu landmarks = 0 | Tay không ở trong frame, confidence thấp |
| Lỗi module not found | Chạy `pip install -r requirements.txt` |
| Performance chậm | Giảm độ phân giải, dùng GPU, hoặc skip frames |

---

## ✅ Checklist Hoàn thành

- [x] Cài đặt Python 3.11
- [x] Cài đặt dependencies
- [x] Test camera với test.py
- [x] Xem landmarks với hand_landmarks.py
- [x] Thu thập dữ liệu 5-10 cử chỉ
- [x] Gộp dữ liệu từ nhiều file
- [ ] Huấn luyện mô hình
- [ ] Tích hợp vào ứng dụng

---

**Chúc bạn thành công! 🚀**
