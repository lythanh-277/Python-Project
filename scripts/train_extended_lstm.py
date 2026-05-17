"""
════════════════════════════════════════════════════════════════════════════════
📊 EXTENDED LSTM TRAINING SCRIPT - Sign Language Recognition (15-class Vocabulary)
════════════════════════════════════════════════════════════════════════════════

Mục đích:
  - Đọc dữ liệu từ WLASL_v0.3.json và WLASL_Backup/ (pre-extracted landmarks)
  - Lọc 15 từ vựng thông dụng
  - Xây dựng mô hình LSTM mạnh (128+128 units)
  - Huấn luyện với Early Stopping và ModelCheckpoint
  - Đánh giá bằng Macro F1-Score và Confusion Matrix
  - Lưu kết quả: model, visualizations, metrics

Author: AI Engineer
Date: 2026-05-14
════════════════════════════════════════════════════════════════════════════════
"""

import json
import os
import warnings
import numpy as np
import pandas as pd
from pathlib import Path

# Sklearn imports
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, f1_score, classification_report

# TensorFlow/Keras imports
import tensorflow as tf
from tensorflow import keras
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

# Target vocabulary: 15 common signs
TARGET_WORDS = [
    'hello', 'thank you', 'please', 'yes', 'no', 'help',
    'doctor', 'hospital', 'water', 'food', 'coffee',
    'school', 'student', 'work', 'time'
]

# Paths
WLASL_METADATA = 'WLASL_Backup/WLASL_v0.3.json'
WLASL_BACKUP_DIR = 'WLASL_Backup/'
MODEL_OUTPUT_PATH = 'models/lstm_extended.h5'
CM_OUTPUT_PATH = 'models/confusion_matrix_extended.png'
TRAINING_HISTORY_PATH = 'models/training_history.png'
METRICS_OUTPUT_PATH = 'models/metrics_extended.txt'

# Training hyperparameters
TRAIN_TEST_SPLIT_RATIO = 0.2
BATCH_SIZE = 32
EPOCHS = 100
EARLY_STOPPING_PATIENCE = 15
LEARNING_RATE = 0.001

# ═════════════════════════════════════════════════════════════════════════════
# 📁 UTILITY FUNCTIONS
# ═════════════════════════════════════════════════════════════════════════════

def create_output_dir(path):
    """Tạo thư mục output nếu chưa tồn tại."""
    os.makedirs(os.path.dirname(path), exist_ok=True)

def load_wlasl_metadata(metadata_path):
    """Đọc WLASL_v0.3.json, trả về danh sách video metadata."""
    try:
        with open(metadata_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        print(f"✅ Loaded WLASL metadata: {len(data)} entries")
        return data
    except FileNotFoundError:
        print(f"❌ Error: {metadata_path} not found!")
        return None

def filter_videos_by_words(metadata, target_words):
    """
    Lọc danh sách video_id theo target_words.
    
    Returns:
        dict: {word: [video_ids]}
    """
    video_map = {word: [] for word in target_words}
    
    for entry in metadata:
        # WLASL format: entry có 'gloss' (từ) và 'instances' (video list)
        word = entry.get('gloss', '').lower().strip()
        
        if word in target_words:
            instances = entry.get('instances', [])
            for instance in instances:
                video_id = instance.get('video_id')
                if video_id:
                    video_map[word].append(video_id)
    
    return video_map

def load_landmarks_from_backup(video_map, backup_dir, target_words):
    """
    Quét WLASL_Backup/ để đọc file .npy.
    
    Returns:
        tuple: (X, y) - Arrays landmarks và labels
    """
    X, y = [], []
    word_counts = {word: 0 for word in target_words}
    
    for word in target_words:
        video_ids = video_map.get(word, [])
        
        for video_id in video_ids:
            # Tìm file .npy
            npy_path = os.path.join(backup_dir, f"{video_id}.npy")
            
            if os.path.exists(npy_path):
                try:
                    landmarks = np.load(npy_path, allow_pickle=True)
                    
                    # Verify shape
                    if landmarks.shape == (30, 156):
                        X.append(landmarks)
                        y.append(word)
                        word_counts[word] += 1
                except Exception as e:
                    print(f"⚠️  Warning: Failed to load {npy_path}: {e}")
    
    print("\n📊 Dataset Summary:")
    print("─" * 50)
    total_samples = 0
    for word in target_words:
        count = word_counts[word]
        total_samples += count
        print(f"  {word:15s}: {count:4d} samples")
    print("─" * 50)
    print(f"  {'TOTAL':15s}: {total_samples:4d} samples\n")
    
    if total_samples == 0:
        print("❌ No data found! Check WLASL_Backup/ path.")
        return None, None
    
    return np.array(X), np.array(y)

def preprocess_data(X, y):
    """
    Preprocess: Label encoding + one-hot encoding.
    
    Returns:
        tuple: (X_train, X_test, y_train, y_test, label_encoder, num_classes)
    """
    # Label encoding
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    
    # One-hot encoding
    num_classes = len(label_encoder.classes_)
    y_categorical = to_categorical(y_encoded, num_classes=num_classes)
    
    # Stratified train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_categorical,
        test_size=TRAIN_TEST_SPLIT_RATIO,
        stratify=y_encoded,
        random_state=42
    )
    
    print(f"✅ Preprocessing complete:")
    print(f"   - Training set: {X_train.shape[0]} samples")
    print(f"   - Test set: {X_test.shape[0]} samples")
    print(f"   - Classes: {num_classes}")
    print(f"   - Tensor shape: (samples, 30 frames, 156 features)\n")
    
    return X_train, X_test, y_train, y_test, label_encoder, num_classes

def build_lstm_model(num_classes, input_shape=(30, 156)):
    """
    Xây dựng mô hình LSTM mạnh cho 15 lớp từ vựng.
    
    Architecture:
      - LSTM(128, return_sequences=True) + Dropout(0.3)
      - LSTM(128, return_sequences=False) + Dropout(0.3)
      - Dense(128, ReLU) + BatchNormalization
      - Dense(num_classes, softmax)
    """
    model = Sequential([
        # Layer 1: LSTM with return_sequences
        LSTM(128, return_sequences=True, input_shape=input_shape),
        Dropout(0.3),
        
        # Layer 2: LSTM without return_sequences
        LSTM(128, return_sequences=False),
        Dropout(0.3),
        
        # Dense layers with BatchNorm
        Dense(128, activation='relu'),
        BatchNormalization(),
        
        # Output layer
        Dense(num_classes, activation='softmax')
    ])
    
    # Compile
    optimizer = Adam(learning_rate=LEARNING_RATE)
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print("✅ LSTM Model Architecture:")
    model.summary()
    print()
    
    return model

def train_model(model, X_train, X_test, y_train, y_test):
    """
    Huấn luyện mô hình với callbacks.
    
    Returns:
        history: Training history object
    """
    # Callbacks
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
    
    print("🔄 Training LSTM model...\n")
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[checkpoint, early_stop],
        verbose=1
    )
    
    print("\n✅ Training complete!\n")
    
    return history

def evaluate_model(model, X_test, y_test, label_encoder):
    """
    Đánh giá mô hình: Accuracy, Macro F1-Score, Confusion Matrix.
    
    Returns:
        tuple: (f1_score_macro, y_pred_labels)
    """
    # Predict
    y_pred_proba = model.predict(X_test)
    y_pred = np.argmax(y_pred_proba, axis=1)
    y_test_labels = np.argmax(y_test, axis=1)
    
    # Metrics
    accuracy = np.mean(y_pred == y_test_labels)
    f1_macro = f1_score(y_test_labels, y_pred, average='macro')
    
    print("📊 Model Evaluation Metrics:")
    print("═" * 50)
    print(f"  Accuracy:        {accuracy:.4f}")
    print(f"  Macro F1-Score:  {f1_macro:.4f}")
    print("═" * 50)
    print()
    
    # Classification Report
    class_names = label_encoder.classes_
    print("📋 Classification Report:")
    print(classification_report(
        y_test_labels, y_pred,
        target_names=class_names,
        digits=4
    ))
    
    return f1_macro, y_pred, y_test_labels, class_names

def plot_confusion_matrix(y_true, y_pred, class_names, output_path):
    """
    Vẽ và lưu Confusion Matrix.
    """
    cm = confusion_matrix(y_true, y_pred)
    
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
    
    create_output_dir(output_path)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ Confusion matrix saved: {output_path}")
    plt.close()

def plot_training_history(history, output_path):
    """
    Vẽ và lưu Training History (Loss & Accuracy).
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss
    axes[0].plot(history.history['loss'], label='Train Loss', linewidth=2)
    axes[0].plot(history.history['val_loss'], label='Val Loss', linewidth=2)
    axes[0].set_title('Model Loss', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    # Accuracy
    axes[1].plot(history.history['accuracy'], label='Train Accuracy', linewidth=2)
    axes[1].plot(history.history['val_accuracy'], label='Val Accuracy', linewidth=2)
    axes[1].set_title('Model Accuracy', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    
    plt.tight_layout()
    
    create_output_dir(output_path)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ Training history saved: {output_path}")
    plt.close()

def save_metrics(f1_score_macro, output_path, label_encoder, accuracy):
    """
    Lưu các chỉ số đánh giá vào file text.
    """
    create_output_dir(output_path)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("═" * 60 + "\n")
        f.write("EXTENDED LSTM TRAINING - METRICS REPORT\n")
        f.write("═" * 60 + "\n\n")
        
        f.write(f"Model: LSTM with Extended Architecture\n")
        f.write(f"Target Vocabulary: {len(label_encoder.classes_)} classes\n")
        f.write(f"Training Configuration:\n")
        f.write(f"  - Epochs: {EPOCHS}\n")
        f.write(f"  - Batch Size: {BATCH_SIZE}\n")
        f.write(f"  - Learning Rate: {LEARNING_RATE}\n")
        f.write(f"  - Early Stopping Patience: {EARLY_STOPPING_PATIENCE}\n\n")
        
        f.write("Evaluation Metrics:\n")
        f.write(f"  - Accuracy: {accuracy:.4f}\n")
        f.write(f"  - Macro F1-Score: {f1_score_macro:.4f}\n\n")
        
        f.write("Target Classes:\n")
        for i, class_name in enumerate(label_encoder.classes_):
            f.write(f"  {i:2d}: {class_name}\n")
    
    print(f"✅ Metrics saved: {output_path}")

# ═════════════════════════════════════════════════════════════════════════════
# 🚀 MAIN EXECUTION
# ═════════════════════════════════════════════════════════════════════════════

def main():
    print("\n" + "═" * 80)
    print("🎯 EXTENDED LSTM TRAINING PIPELINE - SIGN LANGUAGE RECOGNITION")
    print("═" * 80 + "\n")
    
    # Step 1: Load WLASL metadata
    print("📖 Step 1: Loading WLASL Metadata...")
    metadata = load_wlasl_metadata(WLASL_METADATA)
    if metadata is None:
        print("❌ Failed to load metadata. Exiting.")
        return
    print()
    
    # Step 2: Filter videos by target words
    print("🔍 Step 2: Filtering Videos by Target Words...")
    video_map = filter_videos_by_words(metadata, TARGET_WORDS)
    total_videos = sum(len(v) for v in video_map.values())
    print(f"Found {total_videos} videos for {len(TARGET_WORDS)} target words.\n")
    
    # Step 3: Load landmarks from backup
    print("📂 Step 3: Loading Landmarks from WLASL_Backup/...")
    X, y = load_landmarks_from_backup(video_map, WLASL_BACKUP_DIR, TARGET_WORDS)
    if X is None or len(X) == 0:
        print("❌ No data loaded. Exiting.")
        return
    
    # Step 4: Preprocess data
    print("⚙️  Step 4: Preprocessing Data...")
    X_train, X_test, y_train, y_test, label_encoder, num_classes = preprocess_data(X, y)
    
    # Step 5: Build model
    print("🏗️  Step 5: Building LSTM Model...")
    model = build_lstm_model(num_classes)
    
    # Step 6: Train model
    print("▶️  Step 6: Training Model...")
    history = train_model(model, X_train, X_test, y_train, y_test)
    
    # Step 7: Evaluate model
    print("📊 Step 7: Evaluating Model...")
    f1_macro, y_pred, y_test_labels, class_names = evaluate_model(
        model, X_test, y_test, label_encoder
    )
    
    # Step 8: Generate visualizations
    print("📈 Step 8: Generating Visualizations...")
    plot_confusion_matrix(y_test_labels, y_pred, class_names, CM_OUTPUT_PATH)
    plot_training_history(history, TRAINING_HISTORY_PATH)
    
    # Step 9: Save metrics
    print("💾 Step 9: Saving Metrics...")
    accuracy = np.mean(y_pred == y_test_labels)
    save_metrics(f1_macro, METRICS_OUTPUT_PATH, label_encoder, accuracy)
    
    print("\n" + "═" * 80)
    print("✅ TRAINING COMPLETE!")
    print("═" * 80)
    print(f"\n📁 Output Files:")
    print(f"   - Model weights: {MODEL_OUTPUT_PATH}")
    print(f"   - Confusion matrix: {CM_OUTPUT_PATH}")
    print(f"   - Training history: {TRAINING_HISTORY_PATH}")
    print(f"   - Metrics report: {METRICS_OUTPUT_PATH}")
    print(f"\n🎯 Key Metrics:")
    print(f"   - Accuracy: {accuracy:.4f}")
    print(f"   - Macro F1-Score: {f1_macro:.4f}")
    print()

if __name__ == "__main__":
    main()
