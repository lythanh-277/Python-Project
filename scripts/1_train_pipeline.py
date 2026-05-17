"""
════════════════════════════════════════════════════════════════════════════════
🎯 TRAIN PIPELINE - Sign Language Recognition (LSTM 15-class Vocabulary)
════════════════════════════════════════════════════════════════════════════════

Mục đích:
  Bước 1: Giải nén tự động WLASL_NPY_DATA.zip → extracted_data/
  Bước 2: Lọc 15 từ vựng, nạp .npy files từ thư mục
  Bước 3: Tiền xử lý (LabelEncoder, OneHot, Train/Test Split)
  Bước 4: Xây dựng & Huấn luyện LSTM model (100 epochs)
  Bước 5: Đánh giá (Macro F1, Confusion Matrix, Classification Report)

Author: AI Engineer
Date: 2026-05-14
════════════════════════════════════════════════════════════════════════════════
"""

import json
import os
import sys
import zipfile
import warnings
import numpy as np
from pathlib import Path

# Fix UTF-8 encoding for Windows
try:
    sys.stdout.reconfigure(encoding='utf-8')
except:
    pass

# Sklearn imports
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, f1_score, classification_report

# TensorFlow/Keras imports
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

# Visualization imports
import matplotlib.pyplot as plt
import seaborn as sns

# Suppress warnings
warnings.filterwarnings('ignore')

# ═════════════════════════════════════════════════════════════════════════════
# 🎯 CONFIGURATION
# ═════════════════════════════════════════════════════════════════════════════

# Target vocabulary: 30 common signs (SORTED ALPHABET)
TARGET_WORDS = sorted([
    'accept', 'advice', 'after', 'afternoon', 'again', 'all',
    'always', 'anyone', 'around', 'ask', 'back', 'bad',
    'because', 'before', 'believe', 'best', 'better', 'between',
    'black', 'blue', 'bring', 'brother', 'busy', 'but',
    'call', 'can', 'change', 'come', 'could', 'day'
])

# Paths - Auto-detect ZIP file
def get_zip_file():
    """Tìm file ZIP (ưu tiên WLASL_NPY_DATA.zip, fallback to WLASL_Backup)"""
    if os.path.exists('WLASL_NPY_DATA.zip'):
        return 'WLASL_NPY_DATA.zip'
    # Tìm file WLASL_Backup-*.zip
    for f in os.listdir('.'):
        if f.startswith('WLASL_Backup') and f.endswith('.zip'):
            return f
    return None

ZIP_FILE = get_zip_file()
EXTRACTED_DIR = 'extracted_data'
JSON_FILE = 'WLASL_v0.3.json'
MODEL_OUTPUT_PATH = 'models/lstm_extended.h5'
CM_OUTPUT_PATH = 'models/confusion_matrix_extended.png'
TRAINING_HISTORY_PATH = 'models/training_history.png'
METRICS_OUTPUT_PATH = 'models/metrics_extended.txt'

# Training hyperparameters
TRAIN_TEST_SPLIT_RATIO = 0.2
BATCH_SIZE = 32
EPOCHS = 50  # Increased for better convergence with more data
EARLY_STOPPING_PATIENCE = 15
LEARNING_RATE = 0.001

# ═════════════════════════════════════════════════════════════════════════════
# 🔧 UTILITY FUNCTIONS
# ═════════════════════════════════════════════════════════════════════════════

def create_output_dir(path):
    """Tạo thư mục output nếu chưa tồn tại."""
    os.makedirs(os.path.dirname(path), exist_ok=True)

def step_1_extract_zip():
    """
    BƯ ỚC 1: Giải nén tự động WLASL_NPY_DATA.zip
    Kiểm tra nếu extracted_data/ đã tồn tại → bỏ qua
    Nếu chưa → giải nén vào extracted_data/
    """
    print("\n" + "=" * 80)
    print("📦 BƯỚC 1: GIẢI NÉN DỮ LIỆU TỰ ĐỘNG")
    print("=" * 80)
    
    if ZIP_FILE is None:
        print(f"❌ ERROR: Không tìm thấy file ZIP nào!")
        print(f"   Cần: WLASL_NPY_DATA.zip hoặc WLASL_Backup-*.zip")
        return False
    
    if os.path.exists(EXTRACTED_DIR):
        print(f"✅ Thư mục '{EXTRACTED_DIR}' đã tồn tại, bỏ qua giải nén")
        return True
    
    if not os.path.exists(ZIP_FILE):
        print(f"❌ ERROR: File '{ZIP_FILE}' không tìm thấy!")
        print(f"   Đảm bảo file {ZIP_FILE} nằm trong thư mục hiện tại")
        return False
    
    try:
        print(f"📂 Giải nén {ZIP_FILE} vào {EXTRACTED_DIR}/...")
        with zipfile.ZipFile(ZIP_FILE, 'r') as zip_ref:
            zip_ref.extractall(EXTRACTED_DIR)
        
        # Đếm số file .npy
        npy_files = list(Path(EXTRACTED_DIR).rglob('*.npy'))
        print(f"✅ Giải nén thành công!")
        print(f"   📊 Tìm thấy {len(npy_files)} file .npy")
        return True
    
    except Exception as e:
        print(f"❌ ERROR giải nén: {str(e)}")
        return False

def step_2_load_data(json_file, extracted_dir):
    """
    BƯỚC 2: LỌC DỮ LIỆU & NẠP TỪ .NPY FILES
    Đọc JSON, quét extracted_dir để tìm .npy files tương ứng
    """
    print("\n" + "=" * 80)
    print("🔍 BƯỚC 2: LỌC DỮ LIỆU & NẠP .NPY FILES")
    print("=" * 80)
    
    # Bước 2.1: Đọc JSON metadata
    print(f"\n📖 Đang đọc {json_file}...")
    try:
        with open(json_file, 'r', encoding='utf-8') as f:
            metadata = json.load(f)
        print(f"✅ Đọc thành công: {len(metadata)} entries")
    except FileNotFoundError:
        print(f"❌ ERROR: {json_file} không tìm thấy!")
        return None, None
    
    # Bước 2.2: Lọc video_id theo TARGET_WORDS
    print(f"\n🔎 Lọc dữ liệu cho {len(TARGET_WORDS)} từ vựng...")
    video_map = {word: [] for word in TARGET_WORDS}
    
    for entry in metadata:
        word = entry.get('gloss', '').lower().strip()
        if word in TARGET_WORDS:
            instances = entry.get('instances', [])
            for instance in instances:
                video_id = instance.get('video_id')
                if video_id:
                    video_map[word].append(video_id)
    
    total_videos = sum(len(v) for v in video_map.values())
    print(f"✅ Tìm thấy {total_videos} videos cho {len(TARGET_WORDS)} từ vựng")
    
    # Bước 2.3: Nạp .npy files từ extracted_dir
    print(f"\n📂 Nạp .npy files từ {extracted_dir}/...")
    X, y = [], []
    word_counts = {word: 0 for word in TARGET_WORDS}
    
    for word in TARGET_WORDS:
        video_ids = video_map.get(word, [])
        
        for video_id in video_ids:
            # Tìm file .npy (có thể ở trong subfolder)
            npy_files = list(Path(extracted_dir).rglob(f"{video_id}.npy"))
            
            if npy_files:
                npy_path = npy_files[0]
                try:
                    landmarks = np.load(npy_path, allow_pickle=True)
                    
                    # Kiểm tra shape
                    if landmarks.shape == (30, 156):
                        X.append(landmarks)
                        y.append(word)
                        word_counts[word] += 1
                    else:
                        print(f"⚠️  WARNING: {npy_path} shape không đúng: {landmarks.shape}")
                
                except Exception as e:
                    print(f"⚠️  WARNING: Không thể load {npy_path}: {e}")
    
    # In báo cáo
    print("\n📊 DATASET SUMMARY:")
    print("─" * 60)
    print(f"{'Từ vựng':<20} {'Số mẫu':<10} {'Tỷ lệ':<10}")
    print("─" * 60)
    
    total_samples = 0
    for word in TARGET_WORDS:
        count = word_counts[word]
        total_samples += count
        ratio = f"{count/max(1, total_samples)*100:.1f}%" if total_samples > 0 else "0%"
        print(f"{word:<20} {count:<10} {ratio:<10}")
    
    print("─" * 60)
    print(f"{'TỔNG CỘNG':<20} {total_samples:<10}")
    print("─" * 60)
    
    if total_samples == 0:
        print("❌ ERROR: Không tải được dữ liệu nào!")
        return None, None
    
    return np.array(X), np.array(y)

def step_3_preprocess(X, y):
    """
    BƯỚC 3: TIỀN XỬ LÝ DỮ LIỆU
    LabelEncoder → OneHot → Train/Test Split
    """
    print("\n" + "=" * 80)
    print("⚙️  BƯỚC 3: TIỀN XỬ LÝ DỮ LIỆU")
    print("=" * 80)
    
    # LabelEncoder
    print("\n🔤 LabelEncoder...")
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    print(f"✅ Encode thành công: {len(label_encoder.classes_)} classes")
    
    # OneHot Encoding
    print("\n🔄 OneHot Encoding...")
    num_classes = len(label_encoder.classes_)
    y_categorical = to_categorical(y_encoded, num_classes=num_classes)
    print(f"✅ OneHot shape: {y_categorical.shape}")
    
    # Train/Test Split (stratified)
    print("\n📊 Train/Test Split (80/20, stratified)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_categorical,
        test_size=TRAIN_TEST_SPLIT_RATIO,
        stratify=y_encoded,
        random_state=42
    )
    
    print(f"✅ Train set: {X_train.shape[0]} samples")
    print(f"✅ Test set: {X_test.shape[0]} samples")
    print(f"✅ Input shape: (samples, 30 frames, 156 features)")
    
    return X_train, X_test, y_train, y_test, label_encoder, num_classes

def step_4_build_and_train(X_train, X_test, y_train, y_test, num_classes):
    """
    BƯỚC 4: XÂY DỰNG & HUẤN LUYỆN LSTM MODEL
    Architecture:
      LSTM(128) + Dropout(0.3)
      → LSTM(128) + Dropout(0.3)
      → Dense(128, ReLU) + BatchNorm
      → Dense(15, softmax)
    """
    print("\n" + "=" * 80)
    print("🏗️  BƯỚC 4: XÂY DỰNG & HUẤN LUYỆN LSTM MODEL")
    print("=" * 80)
    
    # Build model
    print("\n🏗️  Xây dựng mô hình LSTM...")
    model = Sequential([
        LSTM(128, return_sequences=True, input_shape=(30, 156)),
        Dropout(0.3),
        LSTM(128, return_sequences=False),
        Dropout(0.3),
        Dense(128, activation='relu'),
        BatchNormalization(),
        Dense(num_classes, activation='softmax')
    ])
    
    # Compile
    optimizer = Adam(learning_rate=LEARNING_RATE)
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print("\n✅ Model Architecture:")
    model.summary()
    
    # Callbacks
    create_output_dir(MODEL_OUTPUT_PATH)
    
    checkpoint = ModelCheckpoint(
        MODEL_OUTPUT_PATH,
        save_best_only=True,
        monitor='val_loss',
        verbose=1
    )
    
    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=EARLY_STOPPING_PATIENCE,
        verbose=1,
        restore_best_weights=True
    )
    
    # Train
    print("\n▶️  TRAINING STARTED...")
    print(f"   Epochs: {EPOCHS}")
    print(f"   Batch Size: {BATCH_SIZE}")
    print(f"   Early Stopping Patience: {EARLY_STOPPING_PATIENCE}")
    print("─" * 80)
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[checkpoint, early_stop],
        verbose=1
    )
    
    print("\n✅ TRAINING COMPLETE!")
    
    return model, history

def step_5_evaluate(model, X_test, y_test, label_encoder, history):
    """
    BƯỚC 5: ĐÁNH GIÁ MÔ HÌNH
    Macro F1-Score, Confusion Matrix, Classification Report
    """
    print("\n" + "=" * 80)
    print("📊 BƯỚC 5: ĐÁNH GIÁ MÔ HÌNH")
    print("=" * 80)
    
    # Predict
    print("\n🔮 Dự đoán trên test set...")
    y_pred_proba = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_proba, axis=1)
    y_test_labels = np.argmax(y_test, axis=1)
    
    # Metrics
    accuracy = np.mean(y_pred == y_test_labels)
    f1_macro = f1_score(y_test_labels, y_pred, average='macro')
    
    print("\n📈 KEY METRICS:")
    print("─" * 60)
    print(f"  ✅ Accuracy:        {accuracy:.4f}")
    print(f"  ✅ Macro F1-Score:  {f1_macro:.4f}")
    print("─" * 60)
    
    # Classification Report
    class_names = label_encoder.classes_
    print("\n📋 CLASSIFICATION REPORT:")
    print(classification_report(
        y_test_labels, y_pred,
        target_names=class_names,
        digits=4
    ))
    
    # Confusion Matrix
    print("\n🎨 Vẽ Confusion Matrix...")
    cm = confusion_matrix(y_test_labels, y_pred)
    
    plt.figure(figsize=(14, 10))
    sns.heatmap(
        cm, annot=True, fmt='d',
        xticklabels=class_names,
        yticklabels=class_names,
        cmap='Blues',
        cbar_kws={'label': 'Count'}
    )
    plt.title('Confusion Matrix - Extended LSTM (15-class)', fontsize=14, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    create_output_dir(CM_OUTPUT_PATH)
    plt.savefig(CM_OUTPUT_PATH, dpi=300, bbox_inches='tight')
    print(f"✅ Confusion matrix saved: {CM_OUTPUT_PATH}")
    plt.close()
    
    # Training History
    print("\n📈 Vẽ Training History...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    axes[0].plot(history.history['loss'], label='Train Loss', linewidth=2)
    axes[0].plot(history.history['val_loss'], label='Val Loss', linewidth=2)
    axes[0].set_title('Model Loss', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    axes[1].plot(history.history['accuracy'], label='Train Accuracy', linewidth=2)
    axes[1].plot(history.history['val_accuracy'], label='Val Accuracy', linewidth=2)
    axes[1].set_title('Model Accuracy', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    
    plt.tight_layout()
    create_output_dir(TRAINING_HISTORY_PATH)
    plt.savefig(TRAINING_HISTORY_PATH, dpi=300, bbox_inches='tight')
    print(f"✅ Training history saved: {TRAINING_HISTORY_PATH}")
    plt.close()
    
    # Save metrics report
    print("\n💾 Lưu metrics report...")
    create_output_dir(METRICS_OUTPUT_PATH)
    
    with open(METRICS_OUTPUT_PATH, 'w', encoding='utf-8') as f:
        f.write("═" * 70 + "\n")
        f.write("EXTENDED LSTM TRAINING - FINAL METRICS REPORT\n")
        f.write("═" * 70 + "\n\n")
        
        f.write("MODEL CONFIGURATION:\n")
        f.write(f"  Target Vocabulary: {len(label_encoder.classes_)} classes\n")
        f.write(f"  Architecture: LSTM(128) → LSTM(128) → Dense(128) → Dense(15)\n")
        f.write(f"  Regularization: Dropout(0.3) + BatchNormalization\n\n")
        
        f.write("TRAINING CONFIGURATION:\n")
        f.write(f"  Epochs: {EPOCHS}\n")
        f.write(f"  Batch Size: {BATCH_SIZE}\n")
        f.write(f"  Learning Rate: {LEARNING_RATE}\n")
        f.write(f"  Early Stopping Patience: {EARLY_STOPPING_PATIENCE}\n\n")
        
        f.write("EVALUATION METRICS:\n")
        f.write(f"  Accuracy: {accuracy:.4f}\n")
        f.write(f"  Macro F1-Score: {f1_macro:.4f}\n\n")
        
        f.write("TARGET CLASSES:\n")
        for i, class_name in enumerate(label_encoder.classes_):
            f.write(f"  {i:2d}: {class_name}\n")
    
    print(f"✅ Metrics report saved: {METRICS_OUTPUT_PATH}")
    
    return accuracy, f1_macro

# ═════════════════════════════════════════════════════════════════════════════
# 🚀 MAIN EXECUTION
# ═════════════════════════════════════════════════════════════════════════════

def main():
    print("\n" + "█" * 80)
    print("█" + " " * 78 + "█")
    print("█" + "  🎯 SIGN LANGUAGE RECOGNITION - COMPLETE TRAINING PIPELINE".center(78) + "█")
    print("█" + " " * 78 + "█")
    print("█" * 80)
    
    # Bước 1: Giải nén
    if not step_1_extract_zip():
        print("\n❌ Pipeline dừng tại Bước 1")
        return
    
    # Bước 2: Load data
    X, y = step_2_load_data(JSON_FILE, EXTRACTED_DIR)
    if X is None or len(X) == 0:
        print("\n❌ Pipeline dừng tại Bước 2")
        return
    
    # Bước 3: Preprocess
    X_train, X_test, y_train, y_test, label_encoder, num_classes = step_3_preprocess(X, y)
    
    # Bước 4: Build & Train
    model, history = step_4_build_and_train(X_train, X_test, y_train, y_test, num_classes)
    
    # Bước 5: Evaluate
    accuracy, f1_macro = step_5_evaluate(model, X_test, y_test, label_encoder, history)
    
    # Final summary
    print("\n" + "█" * 80)
    print("█" + " " * 78 + "█")
    print("█" + "  ✅ PIPELINE COMPLETE!".center(78) + "█")
    print("█" + " " * 78 + "█")
    print("█" * 80)
    
    print(f"\n📁 OUTPUT FILES:")
    print(f"   ✅ {MODEL_OUTPUT_PATH}")
    print(f"   ✅ {CM_OUTPUT_PATH}")
    print(f"   ✅ {TRAINING_HISTORY_PATH}")
    print(f"   ✅ {METRICS_OUTPUT_PATH}")
    
    print(f"\n🎯 FINAL METRICS:")
    print(f"   ✅ Accuracy: {accuracy:.4f}")
    print(f"   ✅ Macro F1-Score: {f1_macro:.4f}")
    
    print(f"\n📝 TARGET WORDS ({len(TARGET_WORDS)} classes):")
    for idx, word in enumerate(TARGET_WORDS):
        print(f"   {idx:2d}: {word}")
    
    print("\n✨ Hãy chạy 2_test_webcam.py để test real-time!\n")

if __name__ == "__main__":
    main()
