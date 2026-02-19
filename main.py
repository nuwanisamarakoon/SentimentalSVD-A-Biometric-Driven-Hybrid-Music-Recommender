import cv2
import numpy as np
import tensorflow as tf
from src.recommender_engine import HybridEngine
import os
import random
import argparse
import time

# --- Setup ---
labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral'] # Case sensitive match to folder names? No, labels in train script were lowercase. Folder names were lower too. But labels in main.py step 12 were Capitalized. 
# src/train_emotion_model.py uses strict lowercase: 'angry', etc.
# But main.py display uses Capitalized. I should map them.
EMOTION_MAP = {0: 'angry', 1: 'disgust', 2: 'fear', 3: 'happy', 4: 'sad', 5: 'surprise', 6: 'neutral'}
DISPLAY_MAP = {'angry': 'Angry', 'disgust': 'Disgust', 'fear': 'Fear', 'happy': 'Happy', 'sad': 'Sad', 'surprise': 'Surprise', 'neutral': 'Neutral'}

def load_resources():
    print("Loading resources...")
    # Load AI Model
    model_path = 'models/emotion_model.h5'
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}. Please run src/train_emotion_model.py first.")
        return None, None
        
    try:
        model = tf.keras.models.load_model(model_path)
        print("Emotion Model Loaded.")
    except Exception as e:
        print(f"Error loading model: {e}")
        return None, None

    # Load Recommender Engine
    engine = HybridEngine()
    print("Training Recommender Engine...")
    rmse, mae = engine.train()
    print(f"Recommender Engine Ready. RMSE: {rmse:.4f}, MAE: {mae:.4f}")
    
    return model, engine

def predict_emotion(model, face_img):
    # Preprocess
    face_roi = cv2.resize(face_img, (48, 48))
    face_roi = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY) if len(face_roi.shape) == 3 else face_roi
    face_roi = face_roi.astype('float32') / 255.0
    face_roi = np.expand_dims(face_roi, axis=0)
    face_roi = np.expand_dims(face_roi, axis=-1)
    
    # Predict
    prediction = model.predict(face_roi, verbose=0)
    idx = np.argmax(prediction)
    emotion_key = EMOTION_MAP.get(idx, 'neutral')
    return emotion_key, prediction[0]

def run_simulation(model, engine):
    print("\n--- Running Simulation Mode ---")
    test_dir = 'datasets/emotion_dataset/test'
    if not os.path.exists(test_dir):
        print(f"Test directory {test_dir} not found.")
        return

    # Pick random images
    emotions_found = [d for d in os.listdir(test_dir) if os.path.isdir(os.path.join(test_dir, d))]
    
    if not emotions_found:
        print("No emotions found in test dataset.")
        return

    print("Simulating detection on random test images...")
    
    for _ in range(5): # Simulate 5 interactions
        emotion = random.choice(emotions_found)
        emotion_path = os.path.join(test_dir, emotion)
        images = os.listdir(emotion_path)
        if not images: continue
        
        img_name = random.choice(images)
        img_path = os.path.join(emotion_path, img_name)
        
        img = cv2.imread(img_path)
        if img is None: continue
        
        predicted_key, probs = predict_emotion(model, img)
        predicted_label = DISPLAY_MAP.get(predicted_key, predicted_key.capitalize())
        
        print(f"\n[Image: {img_name}] (True: {emotion}) -> Detected: {predicted_label}")
        
        # Recommend
        user = f"User_{random.randint(1, 60)}"
        recs = engine.get_hybrid_recs(user, predicted_label) # Engine expects Capitalized? 
        # Wait, recommender_engine.py:
        # mood_songs = self.songs[self.songs['mood'] == detected_emotion]['song_id'].tolist()
        # data_preprocessing.py generates capitalized moods: 'Angry', etc.
        # So I must pass Capitalized label to engine.
        
        print(f"Top Recommendations for {user} ({predicted_label}):")
        for rank, (song, score) in enumerate(recs, 1):
            print(f"  {rank}. {song} (Score: {score:.2f})")
            
        time.sleep(1)

def run_webcam(model, engine):
    print("\n--- Starting Webcam Demo (Press 'q' to quit) ---")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    while True:
        ret, frame = cap.read()
        if not ret: break
        
        # Face detection (simple)
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        emotion_label = "Neutral"
        
        for (x, y, w, h) in faces:
            roi = frame[y:y+h, x:x+w]
            key, _ = predict_emotion(model, roi)
            emotion_label = DISPLAY_MAP.get(key, key.capitalize())
            
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, emotion_label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            
            # Recommendation triggering (e.g. every few frames or on keypress)
            # For demo, just display current emotion
            
        cv2.imshow('Biometric Recommender', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            # On quit, show one final recommendation based on last emotion
            print(f"\nFinal Detected Emotion: {emotion_label}")
            user = "User_1" # Demo user
            recs = engine.get_hybrid_recs(user, emotion_label)
            print(f"Recommendations for {user}: {recs}")
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SentimentalSVD Demo")
    parser.add_argument('--simulate', action='store_true', help="Run in simulation mode using test dataset")
    args = parser.parse_args()
    
    model, engine = load_resources()
    
    if model and engine:
        if args.simulate:
            run_simulation(model, engine)
        else:
            # Check if webcam is available by trying to open it briefly? 
            # Or just try run_webcam and catch error.
            # In headless env, cv2.imshow might fail.
            try:
                run_webcam(model, engine)
            except Exception as e:
                print(f"Webcam/Display error: {e}")
                print("Falling back to simulation...")
                run_simulation(model, engine)
