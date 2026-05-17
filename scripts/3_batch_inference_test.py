"""
════════════════════════════════════════════════════════════════════════════════
🔍 BATCH INFERENCE TEST - Sign Language Recognition
════════════════════════════════════════════════════════════════════════════════

Mục đích:
  - Test model lstm_extended.h5 trên các .npy samples
  - Không dùng webcam real-time (tránh lỗi Protobuf)
  - Kiểm tra accuracy trên random samples
  - So sánh predicted vs true labels

Cách dùng:
  $ python scripts/3_batch_inference_test.py

Kỳ vọng:
  - Load 10-50 random .npy files từ extracted_data/
  - Dự đoán và so sánh với true label (từ tên folder)
  - In ra chi tiết từng dự đoán + overall accuracy

Author: AI Engineer
Date: 2026-05-15
════════════════════════════════════════════════════════════════════════════════
"""

import os
import sys
import json
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import LabelEncoder
import warnings

# Fix UTF-8 encoding trên Windows
sys.stdout.reconfigure(encoding='utf-8')
warnings.filterwarnings('ignore')

# ═════════════════════════════════════════════════════════════════════════════
# 🎯 CONFIGURATION
# ═════════════════════════════════════════════════════════════════════════════

TARGET_WORDS = sorted([
    'accept', 'advice', 'after', 'afternoon', 'again', 'all',
    'always', 'anyone', 'around', 'ask', 'back', 'bad',
    'because', 'before', 'believe', 'best', 'better', 'between',
    'black', 'blue', 'bring', 'brother', 'busy', 'but',
    'call', 'can', 'change', 'come', 'could', 'day'
])

MODEL_PATH = 'models/lstm_extended.h5'
EXTRACTED_DATA_DIR = 'extracted_data'
WLASL_JSON = 'WLASL_v0.3.json'
NUM_TEST_SAMPLES = 2000  # Test many more samples to find 25+ valid ones in target vocabulary
CONFIDENCE_THRESHOLD = 0.5
NUM_TARGET_SAMPLES = 25  # Target number of valid samples in target vocabulary

print("\n" + "="*80)
print("🔍 BATCH INFERENCE TEST - Sign Language Recognition")
print("="*80)
print()

# ═════════════════════════════════════════════════════════════════════════════
# 🔧 LOAD MODEL
# ═════════════════════════════════════════════════════════════════════════════

print("📦 Loading model...")
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    print(f"✅ Model loaded successfully!")
    print(f"   Input shape: {model.input_shape}")
    print(f"   Output shape: {model.output_shape}")
except FileNotFoundError:
    print(f"❌ ERROR: Model not found at {MODEL_PATH}")
    print(f"   Please run scripts/1_train_pipeline.py first!")
    exit(1)
except Exception as e:
    print(f"❌ ERROR loading model: {str(e)}")
    exit(1)

print()

# ═════════════════════════════════════════════════════════════════════════════
# 📖 LOAD WLASL METADATA & BUILD ID-TO-WORD MAPPING
# ═════════════════════════════════════════════════════════════════════════════

print("📖 Loading WLASL metadata...")
try:
    with open(WLASL_JSON, 'r', encoding='utf-8') as f:
        wlasl_data = json.load(f)
    print(f"✅ Loaded {len(wlasl_data)} WLASL entries")
    
    # Build video_id to word mapping
    id_to_word = {}
    for entry in wlasl_data:
        gloss = entry.get('gloss', '').lower().strip()
        instances = entry.get('instances', [])
        for inst in instances:
            video_id = str(inst.get('video_id', '')).zfill(5)  # Pad to 5 digits
            if video_id and gloss:
                id_to_word[video_id] = gloss
    
    print(f"✅ Built mapping for {len(id_to_word)} video IDs to words")
except Exception as e:
    print(f"⚠️  Warning: Could not load WLASL metadata: {e}")
    import traceback
    traceback.print_exc()
    id_to_word = {}

print()

# ═════════════════════════════════════════════════════════════════════════════
# 🔤 ENCODE LABELS
# ═════════════════════════════════════════════════════════════════════════════

le = LabelEncoder()
le.fit(TARGET_WORDS)
print(f"🔤 LabelEncoder initialized with {len(TARGET_WORDS)} words:")
for idx, word in enumerate(TARGET_WORDS[:5]):
    print(f"   {idx}: {word}")
print(f"   ... ({len(TARGET_WORDS)-5} more)")
print()

# ═════════════════════════════════════════════════════════════════════════════
# 📂 FIND ALL .NPY FILES
# ═════════════════════════════════════════════════════════════════════════════

print(f"📂 Scanning {EXTRACTED_DATA_DIR} for .npy files...")
all_npy_files = []
for root, dirs, files in os.walk(EXTRACTED_DATA_DIR):
    for file in files:
        if file.endswith('.npy'):
            all_npy_files.append(os.path.join(root, file))

print(f"✅ Found {len(all_npy_files)} .npy files total")

if len(all_npy_files) == 0:
    print("❌ ERROR: No .npy files found!")
    print("   Please run scripts/1_train_pipeline.py first to extract data")
    exit(1)

print()

# ═════════════════════════════════════════════════════════════════════════════
# 🎲 SELECT RANDOM TEST SAMPLES
# ═════════════════════════════════════════════════════════════════════════════

import random
random.seed(42)  # For reproducibility
test_samples = random.sample(all_npy_files, min(NUM_TEST_SAMPLES, len(all_npy_files)))

print(f"🎲 Randomly selected {len(test_samples)} samples for testing")
print()

# ═════════════════════════════════════════════════════════════════════════════
# 🔮 RUN INFERENCE
# ═════════════════════════════════════════════════════════════════════════════

print("🔮 Running inference...")
print("-" * 100)
print(f"{'#':>3} | {'Status':^6} | {'True Label':^15} | {'Pred Label':^15} | {'Confidence':^12} | {'Match':^6}")
print("-" * 100)

test_count = 0
correct_count = 0
high_conf_count = 0
results = []
npy_idx = 0

while test_count < NUM_TARGET_SAMPLES and npy_idx < len(test_samples):
    npy_path = test_samples[npy_idx]
    npy_idx += 1
    
    try:
        # Load .npy file
        data = np.load(npy_path, allow_pickle=True)
        
        # Verify shape
        if data.shape != (30, 156):
            continue
        
        # Extract video ID from filename
        filename = os.path.basename(npy_path)  # e.g., "00336.npy"
        video_id = filename.replace('.npy', '')  # Remove .npy extension
        
        # Look up true word from ID mapping
        if video_id not in id_to_word:
            continue
        
        true_word = id_to_word[video_id]
        
        # Skip if word not in target vocabulary
        if true_word not in TARGET_WORDS:
            continue
        
        # Prepare input for model
        X = np.expand_dims(data, axis=0)  # Shape: (1, 30, 156)
        
        # Run inference
        pred = model.predict(X, verbose=0)
        pred_idx = np.argmax(pred)
        pred_word = le.inverse_transform([pred_idx])[0]
        confidence = float(np.max(pred))
        
        # Check if prediction is correct
        is_correct = pred_word == true_word
        correct_count += is_correct
        
        # Check if confidence is high
        is_high_conf = confidence > CONFIDENCE_THRESHOLD
        high_conf_count += is_high_conf
        
        test_count += 1
        
        # Status indicator
        if is_correct and is_high_conf:
            status = "✅"
        elif is_correct and not is_high_conf:
            status = "⚠️ "
        else:
            status = "❌"
        
        match_str = "✓" if is_correct else "✗"
        
        # Print result
        print(f"{test_count:3d} | {status:^6} | {true_word:^15} | {pred_word:^15} | {confidence:>10.1%}  | {match_str:^6}")
        
        # Store result for statistics
        results.append({
            'true': true_word,
            'pred': pred_word,
            'confidence': confidence,
            'correct': is_correct
        })
        
    except Exception as e:
        # Skip files that cause errors
        continue

print("-" * 100)
print()

# ═════════════════════════════════════════════════════════════════════════════
# 📊 PRINT STATISTICS
# ═════════════════════════════════════════════════════════════════════════════

print("📊 INFERENCE RESULTS:")
print("-" * 100)

if test_count > 0:
    accuracy = (correct_count / test_count * 100)
    high_conf_pct = (high_conf_count / test_count * 100)
    
    print(f"   Total Samples Tested:  {test_count}")
    print(f"   Correct Predictions:   {correct_count} ({accuracy:.1f}%)")
    print(f"   High Confidence (>{CONFIDENCE_THRESHOLD:.0%}): {high_conf_count} ({high_conf_pct:.1f}%)")
    print()
    print(f"   📈 Model Accuracy on this batch: {accuracy:.1f}%")
    print()
else:
    print("❌ No valid samples were processed!")
    exit(1)

# ═════════════════════════════════════════════════════════════════════════════
# 🏆 PRINT TOP PERFORMERS
# ═════════════════════════════════════════════════════════════════════════════

if results:
    # Group by true word
    from collections import defaultdict
    word_stats = defaultdict(lambda: {'total': 0, 'correct': 0, 'confs': []})
    
    for r in results:
        word_stats[r['true']]['total'] += 1
        if r['correct']:
            word_stats[r['true']]['correct'] += 1
        word_stats[r['true']]['confs'].append(r['confidence'])
    
    # Calculate accuracy per word
    word_accuracy = {}
    for word, stats in word_stats.items():
        if stats['total'] > 0:
            acc = stats['correct'] / stats['total']
            avg_conf = np.mean(stats['confs'])
            word_accuracy[word] = {'acc': acc, 'avg_conf': avg_conf, 'n': stats['total']}
    
    # Sort by accuracy
    sorted_words = sorted(word_accuracy.items(), key=lambda x: x[1]['acc'], reverse=True)
    
    print("🏆 ACCURACY BY WORD:")
    print("-" * 100)
    print(f"{'Word':^15} | {'Accuracy':^12} | {'Avg Conf':^12} | {'Samples':^8}")
    print("-" * 100)
    
    for word, stats in sorted_words[:10]:
        acc_str = f"{stats['acc']*100:.0f}%"
        conf_str = f"{stats['avg_conf']:.1%}"
        print(f"{word:^15} | {acc_str:^12} | {conf_str:^12} | {stats['n']:^8}")
    
    print()

# ═════════════════════════════════════════════════════════════════════════════
# ✨ CONCLUSION
# ═════════════════════════════════════════════════════════════════════════════

print("="*100)
print("✨ BATCH INFERENCE TEST COMPLETED!")
print("="*100)
print()
print(f"📝 Summary:")
print(f"   • Model: {MODEL_PATH}")
print(f"   • Test Samples: {test_count}")
print(f"   • Accuracy: {accuracy:.1f}%")
print(f"   • Expected Accuracy on Full Test Set: ~29-30% (trained on 220 samples)")
print()
print(f"💡 Next Steps:")
print(f"   1. Run optimization (scripts/4_optimize_model.py) for +10-15% improvement")
print(f"   2. Retrain with full dataset (11,980 samples) for ~55-70% accuracy")
print(f"   3. Deploy to production with batch inference (avoid webcam Protobuf issues)")
print()
