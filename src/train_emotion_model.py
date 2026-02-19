import os
import cv2
import numpy as np
import tensorflow as tf
from src.emotion_detector import build_emotion_model

DATA_DIR = 'datasets/emotion_dataset'
IMG_SIZE = 48
EMOTIONS = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
# Mapping folder names to indices to match main.py labels
LABEL_MAP = {
    'angry': 0, 
    'disgust': 1, 
    'fear': 2, 
    'happy': 3, 
    'sad': 4, 
    'surprise': 5, 
    'neutral': 6
}

def load_data(directory, limit=None):
    if not os.path.exists(directory):
        print(f"Directory not found: {directory}")
        return np.array([]), np.array([])
        
    images = []
    labels = []
    print(f"Scanning {directory}...")
    
    for emotion, label_idx in LABEL_MAP.items():
        path = os.path.join(directory, emotion)
        if not os.path.isdir(path):
            print(f"Warning: {path} not found.")
            continue
            
        print(f"Loading {emotion}...")
        files = os.listdir(path)
        if limit:
            files = files[:limit]
        
        for img_name in files:
            img_path = os.path.join(path, img_name)
            try:
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if img is None: continue
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                images.append(img)
                labels.append(label_idx)
            except Exception as e:
                print(f"Error loading {img_path}: {e}")
    
    if not images:
        return np.array([]), np.array([])
        
    X = np.array(images).reshape(-1, IMG_SIZE, IMG_SIZE, 1) / 255.0
    y = tf.keras.utils.to_categorical(np.array(labels), num_classes=len(LABEL_MAP))
    return X, y

import argparse

def train(epochs=15, batch_size=64, limit=None):
    print("Loading training data...")
    X_train, y_train = load_data(os.path.join(DATA_DIR, 'train'), limit=limit)
    print(f"Loaded {len(X_train)} training images.")
    
    print("Loading testing data...")
    X_test, y_test = load_data(os.path.join(DATA_DIR, 'test'), limit=limit)
    print(f"Loaded {len(X_test)} testing images.")
    
    if len(X_train) == 0:
        print("Error: No training data found!")
        return

    model = build_emotion_model()
    
    print(f"Starting training for {epochs} epochs...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test) if len(X_test) > 0 else None,
        epochs=epochs,
        batch_size=batch_size,
        verbose=1 
    )
    
    if not os.path.exists('models'):
        os.makedirs('models')
        
    model.save('models/emotion_model.h5')
    print("Model saved to models/emotion_model.h5")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=15, help='Number of epochs to train')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size')
    parser.add_argument('--limit', type=int, default=None, help='Limit number of images per class')
    args = parser.parse_args()
    
    train(epochs=args.epochs, batch_size=args.batch_size, limit=args.limit)
