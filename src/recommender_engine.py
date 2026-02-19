import pandas as pd
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import mean_squared_error, mean_absolute_error
import os

class HybridEngine:
    def __init__(self):
        # Handle potential path variations
        if os.path.exists('dataset/processed_songs.csv'):
            self.songs = pd.read_csv('dataset/processed_songs.csv')
            self.ratings = pd.read_csv('dataset/interactions.csv')
        elif os.path.exists('datasets/processed_songs.csv'):
            self.songs = pd.read_csv('datasets/processed_songs.csv')
            self.ratings = pd.read_csv('datasets/interactions.csv')
        else:
            print("Warning: Dataset not found. Creating empty defaults.")
            self.songs = pd.DataFrame(columns=['song_id', 'title', 'mood'])
            self.ratings = pd.DataFrame(columns=['user_id', 'song_id', 'rating'])

        # Create Utility Matrix (User-Item Matrix)
        if not self.ratings.empty:
            self.pivot_table = self.ratings.pivot_table(index='user_id', columns='song_id', values='rating').fillna(0)
            self.user_ids = self.pivot_table.index.tolist()
            self.song_ids = self.pivot_table.columns.tolist()
            self.X = self.pivot_table.values
        else:
            self.pivot_table = None
            self.user_ids = []
            self.song_ids = []
            self.X = None
            
        # Initialize
        self.algo = None
        self.matrix_reconstructed = None
        
    def train(self):
        if self.X is None:
            return 0.0, 0.0
            
        # Ensure n_components is valid (needs to be < min dim)
        n_components = min(20, min(self.X.shape) - 1) 
        if n_components < 1: n_components = 1
        
        self.algo = TruncatedSVD(n_components=n_components, random_state=42)
        
        # Fit logic
        matrix_reduced = self.algo.fit_transform(self.X)
        self.matrix_reconstructed = self.algo.inverse_transform(matrix_reduced)
        
        # Calculate RMSE/MAE on known ratings
        mask = self.X > 0
        original_ratings = self.X[mask]
        predicted_ratings = self.matrix_reconstructed[mask]
        
        rmse = np.sqrt(mean_squared_error(original_ratings, predicted_ratings)) if len(original_ratings) > 0 else 0.0
        mae = mean_absolute_error(original_ratings, predicted_ratings) if len(original_ratings) > 0 else 0.0
        
        return rmse, mae

    def predict_rating(self, user_id, song_id):
        if self.matrix_reconstructed is None:
            return 3.0 # Default fallback
            
        # Handle cold start (users/items not in training set)
        if user_id not in self.user_ids:
            return 3.0 # New user -> average rating (could be improved)
        if song_id not in self.song_ids:
            return 3.0 # New item -> average rating

        u_idx = self.user_ids.index(user_id)
        s_idx = self.song_ids.index(song_id)
        
        return self.matrix_reconstructed[u_idx, s_idx]

    def get_hybrid_recs(self, user_id, detected_emotion, top_n=5):
        # 1. Filter songs by the emotion identified by AI
        if 'mood' not in self.songs.columns:
            return []
            
        mood_songs = self.songs[self.songs['mood'] == detected_emotion]['song_id'].tolist()
        
        if not mood_songs:
            return [] # No songs for this mood
        
        # 2. Rank filtered songs using Collaborative Filtering (SVD)
        rankings = []
        for sid in mood_songs:
            pred = self.predict_rating(user_id, sid)
            rankings.append((sid, pred))
        
        rankings.sort(key=lambda x: x[1], reverse=True)
        return rankings[:top_n]