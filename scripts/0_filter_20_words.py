import os
import shutil
import json

# ==========================================
# CẤU HÌNH ĐƯỜNG DẪN (Ní kiểm tra cho khớp với máy nhé)
# ==========================================
JSON_PATH = 'WLASL_v0.3.json'          # Cuốn từ điển JSON
SOURCE_DIR = 'extracted_data'          # Thư mục chứa một đống file số .npy
DEST_DIR = 'dataset_20_words'          # Thư mục xịn sẽ tạo ra

# 20 từ giao tiếp cốt lõi
TARGET_WORDS = [
    'i', 'you', 'want', 'need', 'help', 'eat', 'drink', 'go', 
    'water', 'food', 'doctor', 'home', 'hurt', 'good', 'bad', 
    'hello', 'thank you', 'sorry', 'yes', 'no'
]

print("🚀 ĐANG DÙNG TỪ ĐIỂN JSON ĐỂ TRUY TÌM DỮ LIỆU...")

# 1. Đọc file JSON
try:
    with open(JSON_PATH, 'r') as f:
        wlasl_data = json.load(f)
except FileNotFoundError:
    print(f"❌ Lỗi: Không tìm thấy cuốn từ điển '{JSON_PATH}'. Ní để nó ở đâu rồi?")
    exit()

if not os.path.exists(DEST_DIR):
    os.makedirs(DEST_DIR)

total_copied = 0

# 2. Bắt đầu dò tìm
for word_info in wlasl_data:
    gloss = word_info['gloss'].lower() # Lấy tên từ vựng (VD: 'hello')
    
    # Nếu từ này nằm trong danh sách 20 từ của tụi mình
    if gloss in TARGET_WORDS:
        # Tạo sẵn thư mục mang tên từ vựng đó ở bên nhà mới (để LSTM dễ học)
        word_dest_dir = os.path.join(DEST_DIR, gloss)
        if not os.path.exists(word_dest_dir):
            os.makedirs(word_dest_dir)
            
        count = 0
        # Lấy danh sách các video_id (mã số) của từ này
        for instance in word_info['instances']:
            video_id = instance['video_id']
            npy_filename = f"{video_id}.npy"
            src_file = os.path.join(SOURCE_DIR, npy_filename)
            dest_file = os.path.join(word_dest_dir, npy_filename)
            
            # Nếu tìm thấy file .npy đó trong đống lộn xộn, copy ngay!
            if os.path.exists(src_file):
                shutil.copy2(src_file, dest_file)
                count += 1
                total_copied += 1
                
        print(f"✅ Đã tìm và sắp xếp gọn gàng chữ '{gloss}': {count} mẫu.")

print("\n" + "="*60)
print(f"🎉 THÀNH CÔNG RỰC RỠ! Đã nhặt được tổng cộng {total_copied} file .npy xịn.")
print(f"👉 Bây giờ ní mở thư mục '{DEST_DIR}' ra mà xem, nó đã được chia thư mục theo tên từ vựng cực kỳ ngăn nắp để chuẩn bị Train rồi đó!")
print("="*60)