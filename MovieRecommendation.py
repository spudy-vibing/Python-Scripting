import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Load the dataset
df = pd.read_csv('tmdb_5000_movies.csv')

# Select the features to use for similarity calculation
features = ['title', 'overview', 'cast', 'director']

print(df.head())
print(df.columns)   
print("Total Movie  in the dataset  : ", len(df))
print("Total Features : ", len(features))
print("First Movie Overview: ", df['overview'][0])
print("Any missing overview: ", df['overview'].isnull().sum())
# Drop rows with missing overview
df = df.dropna(subset=['overview'])
print("Total Movie  in the dataset  : ", len(df))
print("Any missing overview: ", df['overview'].isnull().sum())  

# Load the embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Generate embeddings for all movie overviews
print("Generating embeddings...")
embeddings = model.encode(df['overview'].tolist())
print("Embeddings generated successfully!")

# Save embeddings to a file
np.save('movie_embeddings.npy', embeddings)

print("Embeddings saved to movie_embeddings.npy")
#save cleaned data to csv
df.to_csv('movies_cleaned.csv', index=False)
print("Cleaned data saved to movies_cleaned.csv")
# Test with a new movie
new_movie = "A sci-fi movie about aliens invading Earth"
new_embedding = model.encode([new_movie])

#Print Embetting shape
print("Shape of embeddings: ", embeddings.shape)
print("Shape of new embedding: ", new_embedding.shape)  

# Calculate similarity scores
print("Calculating similarity scores...")

cosine_similarity = cosine_similarity(new_embedding, embeddings)
print("Shape of cosine similarity: ", cosine_similarity.shape)
similarities = cosine_similarity[0]
# Get top 5 similar movies
top_5_indices = np.argsort(similarities)[::-1][:5]
top_5_movies = df.iloc[top_5_indices]['title'].tolist()

print(f"\nNew movie: '{new_movie}'")
print("Top 5 similar movies:")
for i, movie in enumerate(top_5_movies):
    print(f"{i+1}. {movie}")

