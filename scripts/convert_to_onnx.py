import tensorflow as tf
import os
import sys
import shutil

# Đường dẫn chuẩn từ dự án
h5_model_path = "models/lstm_extended.h5"
saved_model_dir = "models/temp_saved_model"
onnx_model_path = "models/lstm_extended.onnx"

print("📦 Đang tải mô hình Keras (.h5)...")
model = tf.keras.models.load_model(h5_model_path)

print("💾 Đang xuất mô hình sang SavedModel theo chuẩn Keras 3 mới nhất...")
# Keras 3 dùng hàm .export() để thay thế hoàn toàn cho model.save(..., save_format="tf")
model.export(saved_model_dir)

print("🔄 Đang bẻ lái chuyển đổi từ SavedModel sang định dạng ONNX...")
python_exe = sys.executable

# Gọi công cụ dòng lệnh của tf2onnx để xử lý thư mục SavedModel vừa tạo
os.system(f'"{python_exe}" -m tf2onnx.convert --saved-model {saved_model_dir} --output {onnx_model_path}')

if os.path.exists(onnx_model_path):
    print(f"\n🎉 XUẤT FILE THÀNH CÔNG RỰC RỠ! Đã có file: {onnx_model_path}")
    # Dọn dẹp thư mục tạm
    if os.path.exists(saved_model_dir):
        shutil.rmtree(saved_model_dir)
else:
    print("\n❌ Chuyển đổi thất bại rồi ní ơi, kiểm tra lại log xem sao.")