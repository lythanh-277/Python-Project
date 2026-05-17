# 🤖 Hệ thống Nhận diện Ngôn ngữ Ký hiệu qua Camera

## 📋 Mục đích
Ứng dụng này sử dụng **MediaPipe** để phát hiện và trích xuất **21 điểm landmarks trên khung tay** từ video camera, chuẩn bị cho việc nhận diện và dịch ngôn ngữ ký hiệu.

---

## 🔧 Yêu cầu hệ thống

| Thành phần | Yêu cầu |
|-----------|--------|
| **Python** | 3.11 (bắt buộc) |
| **Camera** | Webcam hoạt động |
| **OS** | Windows 10/11 |
| **RAM** | Tối thiểu 4GB |
| **GPU** | Không bắt buộc |

---

## 📦 Cài đặt Dependencies

### 1️⃣ Chọn Python 3.11
```bash
# Kiểm tra phiên bản Python
C:/Users/ACER/AppData/Local/Programs/Python/Python311/python.exe --version
```

### 2️⃣ Cài đặt các thư viện cần thiết
```bash
C:/Users/ACER/AppData/Local/Programs/Python/Python311/python.exe -m pip install -r requirements.txt
```

Nếu chưa có `requirements.txt`, cài thủ công:
```bash
C:/Users/ACER/AppData/Local/Programs/Python/Python311/python.exe -m pip install opencv-python opencv-contrib-python mediapipe==0.10.13
```

**Danh sách thư viện:**
- `opencv-python` - Xử lý video và hình ảnh
- `opencv-contrib-python` - Các tính năng bổ sung của OpenCV
- `mediapipe==0.10.13` - Framework nhận diện gesture (CÓ TRỊ)
- `numpy` - Xử lý mảng dữ liệu
- `protobuf==4.25.9` - Serialization (tương thích với mediapipe)

---

## 🚀 Chạy ứng dụng

### **Phiên bản 1: Xem trực tiếp (test.py)**
Chỉ hiển thị landmarks trên màn hình:
```bash
cd C:\Users\ACER\ProjectPython
C:/Users/ACER/AppData/Local/Programs/Python/Python311/python.exe test.py
```

**Thoát:** Nhấn phím `q` trên cửa sổ video

---

### **Phiên bản 2: Lấy 21 điểm trên khung tay (hand_landmarks.py) ⭐ KHUYÊN DÙNG**
Trích xuất và hiển thị 21 điểm landmarks từ khung tay:
```bash
cd C:\Users\ACER\ProjectPython
C:/Users/ACER/AppData/Local/Programs/Python/Python311/python.exe hand_landmarks.py
```

**Output:** In ra tọa độ của 21 điểm trên khung tay (x, y, z) + độ tin cậy

**Thoát:** Nhấn phím `q` trên cửa sổ video

---

## 📍 21 Điểm Landmarks trên Khung Tay

MediaPipe Holistic phát hiện 21 điểm chính trên mỗi khung tay:

```
Đầu ngón tay:     21 điểm
├─ 0: Cổ tay (Wrist)
├─ 1-4: Ngón cái (Thumb)
├─ 5-8: Ngón trỏ (Index Finger)
├─ 9-12: Ngón giữa (Middle Finger)
├─ 13-16: Ngón áp út (Ring Finger)
└─ 17-20: Ngón út (Pinky)

Định dạng dữ liệu: (x, y, z, confidence)
├─ x: Tọa độ ngang (0-1, 0=trái, 1=phải)
├─ y: Tọa độ dọc (0-1, 0=trên, 1=dưới)
├─ z: Độ sâu (0-1, phía sau=0, phía trước=1)
└─ confidence: Độ tin cậy (0-1, 1=chắc chắn)
```

---

## 💡 Hướng dẫn Sử Dụng Cơ Bản

### **Bước 1: Khởi động chương trình**
```bash
C:/Users/ACER/AppData/Local/Programs/Python/Python311/python.exe hand_landmarks.py
```

### **Bước 2: Để tay vào khung hình camera**
- Di chuyển tay vào vị trí camera có thể nhìn thấy
- Chương trình sẽ tự động phát hiện và vẽ các điểm landmarks

### **Bước 3: Xem dữ liệu landmarks**
- **Trên cửa sổ video:** Các điểm được vẽ bằng các đường kết nối
- **Console/Terminal:** In ra tọa độ chính xác của từng điểm

### **Bước 4: Thu thập dữ liệu**
- Ghi lại các tư thế khác nhau
- Lưu dữ liệu landmarks vào file CSV/JSON để huấn luyện mô hình
- Sử dụng cho nhận diện ngôn ngữ ký hiệu

---

## 📊 Ví dụ Output Dữ liệu

Khi chạy chương trình, Terminal sẽ hiển thị:

```
Frame: 42 | Left Hand: 21 points | Right Hand: 21 points
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
LEFT HAND LANDMARKS:
Point 0 (Wrist):     x=0.523, y=0.456, z=-0.234, conf=0.998
Point 1 (Thumb-CMC): x=0.512, y=0.489, z=-0.201, conf=0.995
Point 2 (Thumb-MCP): x=0.501, y=0.512, z=-0.178, conf=0.993
...
Point 20 (Pinky-Tip): x=0.478, y=0.234, z=-0.089, conf=0.987

RIGHT HAND LANDMARKS:
Point 0 (Wrist):     x=0.477, y=0.456, z=-0.234, conf=0.996
...
```

---

## 🛠️ Tạo File Requirements.txt

Tạo file `requirements.txt` để dễ cài đặt lại:

```txt
opencv-python==4.13.0.92
opencv-contrib-python==4.13.0.92
mediapipe==0.10.13
numpy==2.4.4
protobuf==4.25.9
```

Cài đặt từ file:
```bash
C:/Users/ACER/AppData/Local/Programs/Python/Python311/python.exe -m pip install -r requirements.txt
```

---

## ⚠️ Ghi chú quan trọng

| Vấn đề | Giải pháp |
|-------|----------|
| **Lỗi "No module named cv2"** | Cài opencv: `pip install opencv-python` |
| **Lỗi "mediapipe has no attribute solutions"** | Dùng mediapipe 0.10.13, không dùng 0.10.35 |
| **Lỗi protobuf conflict** | Dùng protobuf 4.25.9 |
| **Camera không hoạt động** | Kiểm tra quyền truy cập camera, tắt app khác dùng camera |
| **Performance chậm** | Giảm độ phân giải video hoặc dùng GPU |

---

## 🎯 Bước tiếp theo: Huấn luyện mô hình

Sau khi có được 21 điểm landmarks, bạn có thể:

1. **Lưu dữ liệu** vào DataFrame pandas/CSV
2. **Xây dựng dataset** từ các tư thế khác nhau
3. **Huấn luyện mô hình** (SVM, KNN, LSTM, CNN, v.v.)
4. **Nhận diện gesture** và dịch ngôn ngữ ký hiệu

---

## 📚 Tài liệu tham khảo

- **MediaPipe Holistic:** https://google.github.io/mediapipe/
- **OpenCV Python:** https://docs.opencv.org/
- **MediaPipe Solutions:** https://developers.google.com/mediapipe/solutions

---

## 👤 Tác giả
Ứng dụng nhận diện ngôn ngữ ký hiệu via Camera - 2026

---

**⚡ Tip:** Chạy `hand_landmarks.py` để bắt đầu lấy dữ liệu landmarks!
