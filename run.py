"""
run.py - Deployment & Evaluation Script for Handwriting Recognition Model

This script loads the trained model and performs predictions on test images,
saving results to result.csv
"""

import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing import image
import glob

# Configuration
IMG_HEIGHT = 28
IMG_WIDTH = 28

def load_model():
    """Load the trained model"""
    model_path = os.path.join(os.path.dirname(__file__), 'model.keras')
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}. Please run train.py first.")
    
    model = keras.models.load_model(model_path)
    print(f"Model loaded from: {model_path}")
    return model

def preprocess_image(img_path):
    """Preprocess a single image for prediction"""
    img = image.load_img(img_path, target_size=(IMG_HEIGHT, IMG_WIDTH), color_mode='grayscale')
    img_array = image.img_to_array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

def predict_single_image(model, img_path, class_names=None):
    """Make prediction on a single image"""
    img_array = preprocess_image(img_path)
    predictions = model.predict(img_array, verbose=0)
    predicted_class = np.argmax(predictions[0])
    confidence = np.max(predictions[0])
    
    if class_names:
        label = class_names[predicted_class]
    else:
        label = str(predicted_class)
    
    return label, confidence, predictions[0]

def evaluate_test_set(model, test_dir, class_names=None):
    """Evaluate model on all images in test directory"""
    results = []
    
    # Get all image files
    image_extensions = ['*.png', '*.jpg', '*.jpeg', '*.bmp']
    image_files = []
    
    for ext in image_extensions:
        image_files.extend(glob.glob(os.path.join(test_dir, '**', ext), recursive=True))
    
    if not image_files:
        print(f"No images found in {test_dir}")
        return None
    
    print(f"Found {len(image_files)} images in test directory")
    print("\nProcessing images...")
    
    for img_path in image_files:
        try:
            label, confidence, probs = predict_single_image(model, img_path, class_names)
            
            # Get relative path for cleaner output
            rel_path = os.path.relpath(img_path, test_dir)
            
            results.append({
                'image_path': rel_path,
                'predicted_label': label,
                'confidence': f"{confidence:.4f}",
            })
            
            print(f"  {rel_path}: {label} (confidence: {confidence:.4f})")
            
        except Exception as e:
            print(f"  Error processing {img_path}: {e}")
            results.append({
                'image_path': os.path.relpath(img_path, test_dir),
                'predicted_label': 'ERROR',
                'confidence': '0.0000',
            })
    
    return results

def save_results(results, output_path):
    """Save prediction results to CSV"""
    df = pd.DataFrame(results)
    df.to_csv(output_path, index=False)
    print(f"\nResults saved to: {output_path}")

def run():
    """Main deployment function"""
    print("=" * 50)
    print("Handwriting Recognition Model - Deployment")
    print("=" * 50)
    
    # Load model
    print("\nLoading model...")
    model = load_model()
    
    # Define paths
    base_dir = os.path.dirname(__file__)
    test_dir = os.path.join(base_dir, 'test')
    output_path = os.path.join(base_dir, 'result.csv')
    
    # Check if test directory exists
    if not os.path.exists(test_dir):
        print(f"\nTest directory not found: {test_dir}")
        print("Please add test images to the 'test' folder.")
        return
    
    # Get class names from training directory if available
    train_dir = os.path.join(base_dir, 'train')
    class_names = None
    if os.path.exists(train_dir):
        class_names = sorted([d for d in os.listdir(train_dir) 
                             if os.path.isdir(os.path.join(train_dir, d))])
        if class_names:
            print(f"\nDetected classes: {class_names}")
    
    # Evaluate test set
    print("\nEvaluating test images...")
    results = evaluate_test_set(model, test_dir, class_names)
    
    if results:
        # Save results
        save_results(results, output_path)
        
        # Print summary
        print("\n" + "=" * 50)
        print("Evaluation Summary")
        print("=" * 50)
        print(f"Total images processed: {len(results)}")
        errors = sum(1 for r in results if r['predicted_label'] == 'ERROR')
        if errors:
            print(f"Errors: {errors}")
    
    print("\nDeployment completed!")

if __name__ == "__main__":
    run()
