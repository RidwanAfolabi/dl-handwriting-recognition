"""
train.py - Training Script for Writer Identification (Character-Based)

This script performs complete training pipeline:
1. Character extraction from training images
2. CNN model training on character images
3. Saves model.keras and labels.json

Usage:
    python train.py --train_dir <path> --epochs 80 --batch_size 64
"""

import os
import sys
import json
import random
import argparse
from pathlib import Path
from collections import Counter

import cv2
import numpy as np
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.utils import to_categorical
from tqdm import tqdm

# Set seeds
random.seed(42)
np.random.seed(42)
tf.random.set_seed(42)


# =============================================================================
# CONFIGURATION
# =============================================================================

CHAR_H = 64
CHAR_W = 64
MIN_CHAR_WIDTH = 6
MIN_LINE_HEIGHT = 6
MIN_WORD_SIZE = 8
NUM_VERTICAL_SPLITS = 3


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def list_images(folder):
    """List all image files."""
    p = Path(folder)
    exts = (".png", ".jpg", ".jpeg", ".bmp", ".tiff")
    return sorted([str(fp) for fp in p.rglob("*") if fp.suffix.lower() in exts])


def label_from_filename(fp):
    """Extract writer label from filename."""
    return Path(fp).name[:2]


def to_grayscale(img):
    """Convert to grayscale."""
    if img is None:
        return None
    if len(img.shape) == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def resize_and_normalize_char(ch_img, target_h=CHAR_H, target_w=CHAR_W):
    """Resize and normalize character."""
    if len(ch_img.shape) == 2:
        ch = cv2.cvtColor(ch_img, cv2.COLOR_GRAY2RGB)
    else:
        ch = ch_img.copy()
    
    h, w = ch.shape[:2]
    scale = min(target_w / max(1, w), target_h / max(1, h))
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    
    resized = cv2.resize(ch, (nw, nh), interpolation=cv2.INTER_AREA)
    
    pad_left = (target_w - nw) // 2
    pad_top = (target_h - nh) // 2
    padded = 255 * np.ones((target_h, target_w, 3), dtype=np.uint8)
    padded[pad_top:pad_top+nh, pad_left:pad_left+nw, :] = resized
    
    return padded.astype(np.float32) / 255.0


# =============================================================================
# SEGMENTATION FUNCTIONS
# =============================================================================

def segment_lines(gray):
    """Segment into lines."""
    h = gray.shape[0]
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3))
    closed = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel, iterations=1)
    
    proj = np.sum(closed, axis=1)
    if proj.max() == 0:
        return [(0, h)]
    
    thresh = max(1, int(0.03 * proj.max()))
    lines = []
    in_line = False
    start = 0
    
    for y, v in enumerate(proj):
        if v > thresh and not in_line:
            in_line = True
            start = y
        elif v <= thresh and in_line:
            end = y
            in_line = False
            if end - start >= MIN_LINE_HEIGHT:
                lines.append((max(0, start - 2), min(h, end + 2)))
    
    if in_line:
        lines.append((start, h))
    
    return lines if lines else [(0, h)]


def segment_words_from_line(line_img):
    """Segment line into words."""
    gray = to_grayscale(line_img)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))
    dilated = cv2.dilate(th, kernel, iterations=1)
    
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    bboxes = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w < MIN_WORD_SIZE or h < MIN_WORD_SIZE:
            continue
        bboxes.append((x, y, w, h))
    
    bboxes = sorted(bboxes, key=lambda b: b[0])
    words = [line_img[y:y+h, x:x+w] for (x, y, w, h) in bboxes]
    
    return words if words else [line_img]


def segment_chars_from_word(word_img):
    """Segment word into characters."""
    gray = to_grayscale(word_img)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    cols = np.sum(th, axis=0)
    if cols.max() == 0:
        return []
    
    thresh = max(1, int(0.05 * cols.max()))
    separators = cols <= thresh
    
    chars = []
    in_char = False
    start = 0
    
    for i, is_sep in enumerate(separators):
        if not is_sep and not in_char:
            in_char = True
            start = i
        elif is_sep and in_char:
            end = i
            in_char = False
            if end - start >= MIN_CHAR_WIDTH:
                chars.append(word_img[:, start:end])
    
    if in_char:
        end = len(separators)
        if end - start >= MIN_CHAR_WIDTH:
            chars.append(word_img[:, start:end])
    
    return chars


# =============================================================================
# AUGMENTATION
# =============================================================================

augmentation_pipeline = tf.keras.Sequential([
    layers.RandomRotation(0.15),
    layers.RandomTranslation(0.08, 0.08),
    layers.RandomZoom(0.10, 0.10),
    layers.RandomContrast(0.15),
], name="pre_segmentation_augmentation")

@tf.function
def _augment_tensor(x):
    return augmentation_pipeline(x, training=True)


def augment_image_numpy(img_uint8):
    """Apply augmentation to uint8 image."""
    img = img_uint8.astype(np.float32) / 255.0
    t = tf.convert_to_tensor(img[None, ...], dtype=tf.float32)
    aug = _augment_tensor(t)
    aug_np = aug[0].numpy()
    return np.clip(aug_np * 255.0, 0, 255).astype(np.uint8)


def extract_characters_from_image(img, apply_augmentation=False):
    """Extract characters from image."""
    H, W = img.shape[:2]
    
    third = W // NUM_VERTICAL_SPLITS
    patches = [img[:, i*third:(i+1)*third] for i in range(NUM_VERTICAL_SPLITS)]
    if W % NUM_VERTICAL_SPLITS != 0:
        patches[-1] = img[:, (NUM_VERTICAL_SPLITS-1)*third:]
    
    enhanced_patches = []
    for p in patches:
        enhanced_patches.append(p)
        if apply_augmentation:
            try:
                aug = augment_image_numpy(p)
                enhanced_patches.append(aug)
            except:
                enhanced_patches.append(p.copy())
    
    all_chars = []
    for patch in enhanced_patches:
        gray = to_grayscale(patch)
        lines = segment_lines(gray)
        
        for y1, y2 in lines:
            line_img = patch[y1:y2, :]
            words = segment_words_from_line(line_img)
            
            if not words:
                words = [line_img]
            
            for word in words:
                chars = segment_chars_from_word(word)
                
                if not chars:
                    ch = resize_and_normalize_char(word)
                    all_chars.append(ch)
                else:
                    for c in chars:
                        ch = resize_and_normalize_char(c)
                        all_chars.append(ch)
    
    return all_chars


# =============================================================================
# MODEL DEFINITION
# =============================================================================

def build_model(input_shape, num_classes):
    """Build character-based CNN model."""
    inp = layers.Input(shape=input_shape)
    
    # In-model augmentation
    x = layers.RandomRotation(0.05)(inp)
    x = layers.RandomTranslation(0.03, 0.03)(x)
    
    for filters in [32, 64, 128, 256, 256]:
        x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D()(x)
        x = layers.Dropout(0.25)(x)
    
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(1024, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(num_classes, activation="softmax")(x)
    
    return models.Model(inp, out)


# =============================================================================
# MAIN TRAINING FUNCTION
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Train Writer Identification Model")
    parser.add_argument("--train_dir", type=str, default=None)
    parser.add_argument("--model_out", type=str, default="model.keras")
    parser.add_argument("--labels_out", type=str, default="preprocessed/labels.json")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--val_fraction", type=float, default=0.10)
    args = parser.parse_args()
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Resolve paths
    if args.train_dir is None:
        train_dir = os.path.join(os.path.dirname(script_dir), 'dataset', 'train')
    else:
        train_dir = args.train_dir
    
    model_path = os.path.join(script_dir, args.model_out)
    labels_path = os.path.join(script_dir, args.labels_out)
    
    print("=" * 60)
    print("WRITER IDENTIFICATION - TRAINING")
    print("=" * 60)
    print(f"Train directory: {train_dir}")
    print(f"Model output: {model_path}")
    print(f"Labels output: {labels_path}")
    print()
    
    # Find training images
    train_files = list_images(train_dir)
    if not train_files:
        print(f"ERROR: No images found in {train_dir}")
        sys.exit(1)
    
    print(f"Found {len(train_files)} training images")
    
    # Get labels
    labels = sorted({label_from_filename(f) for f in train_files})
    label_to_idx = {lab: i for i, lab in enumerate(labels)}
    num_classes = len(labels)
    print(f"Writers (classes): {num_classes}")
    
    # Extract characters
    print("\nExtracting characters from training images...")
    X, y = [], []
    
    for fp in tqdm(train_files, desc="Processing"):
        img = cv2.imread(fp)
        if img is None:
            continue
        
        writer_label = label_from_filename(fp)
        writer_idx = label_to_idx[writer_label]
        
        chars = extract_characters_from_image(img, apply_augmentation=True)
        
        for ch in chars:
            X.append(ch)
            y.append(writer_idx)
    
    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int32)
    
    print(f"\nExtracted {len(X)} characters")
    print(f"X shape: {X.shape}")
    
    # Shuffle
    perm = np.random.permutation(len(X))
    X = X[perm]
    y = y[perm]
    
    # One-hot encode
    y_cat = to_categorical(y, num_classes=num_classes)
    
    # Train/val split
    val_count = max(1, int(args.val_fraction * len(X)))
    X_val, y_val = X[:val_count], y_cat[:val_count]
    X_train, y_train = X[val_count:], y_cat[val_count:]
    
    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    
    # Class weights
    counts = Counter(y.tolist())
    class_weight = {i: (len(y) / (len(counts) * counts[i])) for i in counts}
    
    # Build model
    print("\nBuilding model...")
    model = build_model((CHAR_H, CHAR_W, 3), num_classes)
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    model.summary()
    
    # Callbacks
    os.makedirs(os.path.dirname(labels_path), exist_ok=True)
    
    training_callbacks = [
        callbacks.ModelCheckpoint(model_path, monitor="val_accuracy", save_best_only=True, verbose=1),
        callbacks.EarlyStopping(monitor="val_accuracy", patience=12, restore_best_weights=True, verbose=1),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, verbose=1)
    ]
    
    # Train
    print("\nTraining model...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        shuffle=True,
        class_weight=class_weight,
        callbacks=training_callbacks
    )
    
    # Save model and labels
    model.save(model_path)
    with open(labels_path, "w") as f:
        json.dump(labels, f, indent=2)
    
    print(f"\n✓ Model saved to {model_path}")
    print(f"✓ Labels saved to {labels_path}")
    
    # Summary
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"Best validation accuracy: {max(history.history['val_accuracy']):.4f}")
    print(f"Epochs trained: {len(history.history['loss'])}")


if __name__ == "__main__":
    main()
