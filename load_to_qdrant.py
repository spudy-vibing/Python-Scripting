from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
import pandas as pd
import numpy as np

# Connect to Qdrant
client = QdrantClient("localhost", port=6333)

# Load your data
movies = pd.read_csv('movies_cleaned.csv')
embeddings = np.load('movie_embeddings.npy')

# Clean: fill NaN vote_average with 0
movies['vote_average'] = movies['vote_average'].fillna(0.0)

# Create a collection
collection_name = "movies"
client.recreate_collection(
    collection_name=collection_name,
    vectors_config=VectorParams(size=384, distance=Distance.COSINE),
)

# Prepare points
points = []
for idx, row in movies.iterrows():
    points.append(
        PointStruct(
            id=idx,
            vector=embeddings[idx].tolist(),
            payload={
                "title": row['title'],
                "overview": row['overview'],
                "vote_average": float(row['vote_average'])  # Ensure it's a valid float
            }
        )
    )

# Upload to Qdrant (in batches for better performance)
batch_size = 100
for i in range(0, len(points), batch_size):
    batch = points[i:i+batch_size]
    client.upsert(collection_name=collection_name, points=batch)
    print(f"Uploaded batch {i//batch_size + 1}/{(len(points)-1)//batch_size + 1}")

print(f"Successfully uploaded {len(points)} movies to Qdrant!")