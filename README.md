# 🎧 Music Mood Clustering & Recommendation System

A machine learning project that groups songs into moods using **unsupervised learning (K-Means)** and provides **similar song recommendations** based on audio features.

---

## 🚀 Overview

This project explores how to build a recommendation system **without labels** by discovering patterns in music data.

We:

* Cluster songs into mood-based groups
* Analyze cluster behavior
* Improve recommendations using similarity (distance)
* Visualize patterns using PCA

---

## 🧠 Core Idea

```text
Audio Features → Clustering → Similarity → Recommendation
```

Instead of training on labeled data (like “happy/sad”), the model **learns patterns automatically**.

---

## 📊 Dataset

Spotify-style dataset containing audio features:

* danceability
* energy
* loudness
* tempo
* valence
* acousticness
* speechiness
* liveness
* instrumentalness

These features represent the **musical characteristics** of each track.

---

## ⚙️ Methodology

### 1. Feature Selection

We selected only **relevant numerical audio features** to represent song mood.

Irrelevant fields (like track name, artist) were excluded from training.

---

### 2. Data Preprocessing

* Standardization using `StandardScaler`
* Ensures all features contribute equally

---

### 3. Clustering (K-Means)

We applied:

```text
K-Means Clustering
```

Initially tried:

* K = 3
* K = 5

But results were inconsistent.

---

### 4. Finding Optimal Clusters (Elbow Method)

We used the **Elbow Method**:

* Plotted WCSS vs K
* Observed sharp drop until K = 4
* After that, improvement slowed

Final choice:

```text
K = 4 (Optimal)
```

---

### 5. Cluster Interpretation

Each cluster represents a **music mood group**:

* High energy, high tempo → energetic songs
* High acousticness → calm / chill songs
* High speechiness → rap / spoken content
* Low valence → sad / emotional songs

Clusters are **interpreted manually** based on feature averages.

---

### 6. PCA (Principal Component Analysis)

Used PCA to:

* Reduce dimensions (9 → 2)
* Visualize clusters
* Understand data structure

PCA helped identify:

* Strong clusters
* Overlapping regions
* Data distribution patterns

---

### 7. Recommendation System

Initial approach:

```text
Random songs from same cluster ❌
```

Improved approach:

```text
Distance-based similarity (Euclidean distance) ✅
```

Final logic:

1. Find input song
2. Get its cluster
3. Compute distance to other songs in same cluster
4. Return closest songs

---

## 🏗️ Project Structure

```text
music_mood_clustering/
│
├── src/
│   ├── data/
│   │   └── dataset.csv
│   │
│   └── training/
│       ├── training.py
│       └── elbow.py
│
├── models/
│   ├── kmeans.pkl
│   ├── scaler.pkl
│   └── clustered_songs.csv
│
├── recommend.py
└── README.md
```

---

## 💾 Model Saving

We saved:

* Trained K-Means model (`kmeans.pkl`)
* Scaler (`scaler.pkl`)
* Clustered dataset

This allows reuse without retraining.

---

## ▶️ How to Run

### 1. Train model

```bash
python src/training/training.py
```

---

### 2. Run recommender

```bash
python recommend.py
```

---

### 3. Input

Enter any song name from dataset:

```text
Enter song name: Comedy
```

---

### 4. Output

```text
Song A
Song B
Song C
...
```

---

## 📈 Key Learnings

* Unsupervised learning can discover hidden patterns
* Feature engineering is more important than model complexity
* K-Means requires careful selection of K
* PCA helps in understanding, not just visualization
* Clustering alone is not enough → similarity improves results

---

## ⚠️ Limitations

* Depends only on audio features (no lyrics/context)
* Cluster interpretation is manual
* Dataset quality affects results
* Similarity is based on numeric distance, not semantic meaning

---

## 🔮 Future Improvements

* Add lyrics-based embeddings (NLP)
* Hybrid recommendation system
* Use neural networks for deeper pattern learning
* Build web interface (React / Flask API)
* Integrate real-time Spotify API

---

## 💬 Conclusion

This project demonstrates how to move from:

```text
Basic clustering → Real recommendation system
```

By combining:

* K-Means (grouping)
* PCA (understanding)
* Distance metrics (precision)

---

## 👨‍💻 Author

Built as part of hands-on learning in Machine Learning and AI systems.
