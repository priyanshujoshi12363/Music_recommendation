import pandas as pd
import pickle
import numpy as np

FEATURES = [
    "danceability",
    "energy",
    "loudness",
    "tempo",
    "valence",
    "acousticness",
    "speechiness",
    "liveness",
    "instrumentalness"
]

with open("models/kmeans.pkl", "rb") as f:
    kmeans = pickle.load(f)

with open("models/scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

df = pd.read_csv("models/clustered_songs.csv")


def recommend(song_name, top_n=5):
    matches = df[df["track_name"].str.lower().str.contains(song_name.lower())]

    if matches.empty:
        print("Song not found")
        return

    song = matches.iloc[0]
    cluster_id = song["cluster"]

    cluster_songs = df[df["cluster"] == cluster_id].copy()

    base_vector = song[FEATURES].values.astype(float)

    cluster_songs["distance"] = cluster_songs[FEATURES].apply(
        lambda row: np.linalg.norm(base_vector - row.values.astype(float)),
        axis=1
    )

    recs = cluster_songs.sort_values("distance").iloc[1:top_n+1]

    for s in recs["track_name"]:
        print(s)


while True:
    name = input("Enter song name (or exit): ").strip()
    if name.lower() == "exit":
        break
    recommend(name)