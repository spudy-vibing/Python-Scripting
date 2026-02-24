from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import os

# Load the embedding model (downloads ~80MB on first run)
model = SentenceTransformer('all-MiniLM-L6-v2')

# Your example prompts
if os.path.exists("embeddings.npy"):
    print("Loading embeddings from file...")
    embeddings = np.load("embeddings.npy")
else:
    print("Generating embeddings...")
    example_prompts = [
        "Write a blog post about artificial intelligence",
        "Create an email to my boss requesting time off",
        "Explain quantum computing to a 10-year old",
        "Generate Python code to sort a list",
        "Summarize the key points from this meeting"
    ]

    # Convert all prompts to embeddings
    embeddings = model.encode(example_prompts)
np.save("embeddings.npy", embeddings)
# Test with a new prompt
while True:
    new_prompt = input("Enter a new prompt (or 'exit' to quit): ")
    
    if new_prompt == "quit":
        break

    new_embedding = model.encode([new_prompt])
    print(f"Shape of embeddings: {embeddings.shape}")
    # Calculate similarity scores
    similarities = cosine_similarity(new_embedding, embeddings)[0]

    # Show results
    print(f"\nNew prompt: '{new_prompt}'\n")
    print("Similarity scores:")
    for i, (prompt, score) in enumerate(zip(example_prompts, similarities)):
        print(f"{score:.4f} - {prompt}")

    # Find most similar
    most_similar_idx = np.argmax(similarities)
    print(f"\nMost similar: '{example_prompts[most_similar_idx]}'")