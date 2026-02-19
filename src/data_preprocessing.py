import pandas as pd
import numpy as np
import os

def setup_music_data():
    if not os.path.exists('dataset'): os.makedirs('dataset')
    
    # 1. Create Song List tagged with FER-2013 Emotions
    emotions = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
    songs_data = []
    for i in range(1, 101): # 100 songs
        mood = np.random.choice(emotions)
        songs_data.append([f"Song_{i}", f"Track Name {i}", mood])
    
    songs_df = pd.DataFrame(songs_data, columns=['song_id', 'title', 'mood'])
    songs_df.to_csv('dataset/processed_songs.csv', index=False)

    # 2. Create 800 User Interactions (Min 500 required)
    users = [f"User_{i}" for i in range(1, 61)] # 60 users
    interactions = []
    for _ in range(800):
        interactions.append([np.random.choice(users), np.random.choice(songs_df['song_id']), np.random.randint(1, 6)])
    
    inter_df = pd.DataFrame(interactions, columns=['user_id', 'song_id', 'rating'])
    inter_df.to_csv('dataset/interactions.csv', index=False)
    print("Music datasets prepared successfully.")

if __name__ == "__main__":
    setup_music_data()