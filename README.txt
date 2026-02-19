# SentimentalSVD: A Biometric-Driven Hybrid Music Recommender

## Problem Definition
This project implements a Hybrid Recommender System that suggests music based on the user's current emotional state (detected via facial expressions) and their past listening history.
- **Users**: 60 simulated users.
- **Items**: 100 songs, tagged with emotions (Happy, Sad, Angry, etc.).
- **Interactions**: 800 ratings (1-5 scale).

## Dataset
1. **Emotion Dataset**: FER-2013 style dataset of facial expressions (train/test split).
2. **Music Dataset**: Simulated song metadata and user-rating interactions.
   - Users: 60
   - Items: 100
   - Interactions: 800
   - Sparsity Calculation: 1 - (800 / (60 * 100)) = 1 - 0.133 = 86.67% sparsity.

## Algorithm choice
We chose a **Hybrid Approach**:
1. **Content-Based Filtering (Context)**: Filters songs that match the detected emotion (e.g., Happy -> Happy songs).
2. **Collaborative Filtering (Matrix Factorization)**: Ranks the filtered songs using TruncatedSVD to predict user preference based on past ratings.
Justification: SVD handles sparse data well and uncovers latent factors in user-item interactions. Combining it with emotion filtering ensures recommendations are contextually relevant (mood-appropriate).

## Prerequisites
- Python 3.8+
- Libraries: pandas, numpy, opencv-python, tensorflow, scikit-learn

## Setup & Running
1. **Install Dependencies**:
   ```
   pip install -r requirements.txt
   ```

2. **Prepare Data**:
   Generates the simulated music dataset.
   ```
   python src/data_preprocessing.py
   ```

3. **Train Emotion Model**:
   Trains the CNN on the emotion dataset. This creates `models/emotion_model.h5`.
   ```
   python -m src.train_emotion_model
   ```

4. **Run the Application**:
   - **Webcam Mode** (default):
     ```
     python main.py
     ```
     Press 'q' to quit and see recommendations.
   
   - **Simulation Mode** (if no webcam):
     ```
     python main.py --simulate
     ```
     Randomly picks test images and generates recommendations.

## Evaluation
The recommender engine evaluates performance using:
- **RMSE (Root Mean Square Error)**
- **MAE (Mean Absolute Error)**
Comparison with baseline (Global Average) is implicitly handled by the SVD model's improvement over mean-based filling during training.

## Expected Output
- The script prints `RMSE` and `MAE` after training the SVD.
- In Demo mode, it outputs the detected emotion and the top 5 song recommendations for the user.
