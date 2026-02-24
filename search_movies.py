from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer
from qdrant_client.models import Filter, FieldCondition, Range
# Initialize
client = QdrantClient("localhost", port=6333)
model = SentenceTransformer('all-MiniLM-L6-v2')
collection_name = "movies"


def search_movies(query, top_k=5, min_rating=7.0):
    # Generate embedding for query
    query_embedding = model.encode([query])[0].tolist()
    search_filter = None
    if min_rating:
        search_filter = Filter(
            must=[
                FieldCondition(
                    key="vote_average",
                    range=Range(gte=min_rating)  # Changed from 'operator=' to 'range='
                )
            ]
        )

    # Search in Qdrant
    results = client.query_points(
        collection_name=collection_name,
        query=query_embedding,
        limit=top_k,
        query_filter=search_filter
    )
    
    # Display results
    print(f"\nQuery: '{query}'\n")
    print(f"Top {top_k} similar movies:")
    for i, result in enumerate(results.points, 1):
        print(f"\n{i}. {result.payload['title']}")
        print(f"   Score: {result.score:.4f}")
        print(f"   Rating: {result.payload['vote_average']}/10")
        print(f"   Plot: {result.payload['overview'][:150]}...")

# Interactive loop
while True:
    query = input("\nDescribe a movie (or 'quit' to exit): ")
    
    if query.lower() == 'quit':
        break
    
    search_movies(query, top_k=5)

print("Goodbye!")