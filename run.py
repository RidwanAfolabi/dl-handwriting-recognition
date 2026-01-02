"""
run.py - Deployment Script for Writer Identification (Character-Based)

This script loads the trained model and performs predictions on test images
using character-level segmentation and aggregation.

Requirements:
- Python 3.11+
- TensorFlow 2.x (CPU version)
- OpenCV
- NumPy
- Pandas

Usage:
    python run.py --test_dir <path_to_test_images>
    python run.py  # Uses default test directory
"""

import os
import sys
import json
import argparse
from pathlib import Path

# Force CPU mode (no GPU required)
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras

print(f"TensorFlow version: {tf.__version__}")
print(f"Running on: CPU (as per project requirements)")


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
    """List all image files in a folder."""
    p = Path(folder)
    exts = (".png", ".jpg", ".jpeg", ".bmp", ".tiff")
    return sorted([str(fp) for fp in p.rglob("*") if fp.suffix.lower() in exts])


def to_grayscale(img):
    """Convert image to grayscale if needed."""
    if img is None:
        return None
    if len(img.shape) == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def resize_and_normalize_char(ch_img, target_h=CHAR_H, target_w=CHAR_W):
    """Resize and normalize character image."""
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
    """Segment image into text lines."""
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


def extract_characters_from_image(img):
    """Extract all characters from an image."""
    H, W = img.shape[:2]
    
    third = W // NUM_VERTICAL_SPLITS
    patches = [img[:, i*third:(i+1)*third] for i in range(NUM_VERTICAL_SPLITS)]
    if W % NUM_VERTICAL_SPLITS != 0:
        patches[-1] = img[:, (NUM_VERTICAL_SPLITS-1)*third:]
    
    all_chars = []
    for patch in patches:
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
# AGGREGATION FUNCTION
# =============================================================================

def aggregate_predictions(char_probs, method='weighted_mean'):
    """Aggregate character predictions to image-level."""
    if len(char_probs) == 0:
        return 0, 0.0
    
    if method == 'weighted_mean':
        confidences = np.max(char_probs, axis=1)
        weights = confidences ** 2
        weights = weights / np.sum(weights)
        aggregated = np.sum(char_probs * weights[:, np.newaxis], axis=0)
    else:
        aggregated = np.mean(char_probs, axis=0)
    
    predicted_class = np.argmax(aggregated)
    confidence = aggregated[predicted_class]
    
    return predicted_class, confidence


# =============================================================================
# MAIN PREDICTION FUNCTION
# =============================================================================

def predict_image(model, img_path, labels):
    """Predict writer for a single image."""
    img = cv2.imread(img_path)
    if img is None:
        return "ERROR", 0.0, 0
    
    chars = extract_characters_from_image(img)
    
    if len(chars) == 0:
        return "UNKNOWN", 0.0, 0
    
    char_array = np.array(chars, dtype=np.float32)
    char_probs = model.predict(char_array, verbose=0)
    
    pred_class, confidence = aggregate_predictions(char_probs)
    predicted_label = labels[pred_class]
    
    return predicted_label, confidence, len(chars)


# =============================================================================
# MAIN FUNCTION
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Writer Identification - Run Predictions")
    parser.add_argument("--test_dir", type=str, default=None)
    parser.add_argument("--model", type=str, default="model.keras")
    parser.add_argument("--labels", type=str, default="preprocessed/labels.json")
    parser.add_argument("--output", type=str, default="result.csv")
    args = parser.parse_args()
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    model_path = os.path.join(script_dir, args.model) if not os.path.isabs(args.model) else args.model
    labels_path = os.path.join(script_dir, args.labels) if not os.path.isabs(args.labels) else args.labels
    output_path = os.path.join(script_dir, args.output) if not os.path.isabs(args.output) else args.output
    
    if args.test_dir is None:
        test_dir = os.path.join(os.path.dirname(script_dir), 'dataset', 'test')
    else:
        test_dir = args.test_dir
    
    print("=" * 60)
    print("WRITER IDENTIFICATION - INFERENCE")
    print("=" * 60)
    print(f"Model: {model_path}")
    print(f"Labels: {labels_path}")
    print(f"Test directory: {test_dir}")
    print(f"Output: {output_path}")
    print()
    
    if not os.path.exists(model_path):
        print(f"ERROR: Model not found at {model_path}")
        sys.exit(1)
    
    if not os.path.exists(labels_path):
        print(f"ERROR: Labels not found at {labels_path}")
        sys.exit(1)
    
    if not os.path.exists(test_dir):
        print(f"ERROR: Test directory not found at {test_dir}")
        sys.exit(1)
    
    print("Loading model...")
    model = keras.models.load_model(model_path)
    print(f"  Model loaded: {model.input_shape} -> {model.output_shape}")
    
    with open(labels_path, 'r') as f:
        labels = json.load(f)
    print(f"  Labels loaded: {len(labels)} writers")
    
    test_files = list_images(test_dir)
    print(f"\nFound {len(test_files)} test images")
    
    if len(test_files) == 0:
        print("No images found. Exiting.")
        sys.exit(1)
    
    print("\nProcessing images...")
    print("-" * 60)
    
    results = []
    correct = 0
    total = 0
    
    for img_path in test_files:
        filename = os.path.basename(img_path)
        actual_label = filename[:2]
        
        pred_label, confidence, num_chars = predict_image(model, img_path, labels)
        
        is_correct = (pred_label == actual_label)
        if is_correct:
            correct += 1
        total += 1
        
        status = "✓" if is_correct else "✗"
        print(f"  {status} {filename}: {pred_label} (actual: {actual_label}, chars: {num_chars})")
        
        results.append({
            'filename': filename,
            'actual_label': actual_label,
            'predicted_label': pred_label
        })
    
    print("-" * 60)
    df = pd.DataFrame(results)
    df.to_csv(output_path, index=False)
    print(f"\n✓ Results saved to: {output_path}")
    
    accuracy = correct / total if total > 0 else 0
    print(f"\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Total images: {total}")
    print(f"Correct: {correct}")
    print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print("=" * 60)


if __name__ == "__main__":
    main()
