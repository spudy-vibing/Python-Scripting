from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer
from qdrant_client.models import Filter, FieldCondition, Range
import requests
import json
import re

# Initialize Qdrant and Model
client = QdrantClient("localhost", port=6333)
model = SentenceTransformer('all-MiniLM-L6-v2')
collection_name = "movies"

# LLM Configuration
OLLAMA_URL = "http://localhost:11434/api/generate"
LLM_MODEL = "llama3.2"  # Or "llama3.1" if you prefer

def get_llm_response(prompt):
    """Sends a prompt to the local Ollama LLM and returns the response."""
    try:
        payload = {
            "model": LLM_MODEL,
            "prompt": prompt,
            "stream": False  # Set to False to get the full response at once
        }
        
        response = requests.post(OLLAMA_URL, json=payload)
        
        if response.status_code == 200:
            data = response.json()
            return data.get("response", "Error: No response text.")
        else:
            return f"Error: API call failed with status {response.status_code}"
            
    except Exception as e:
        return f"Error: Could not connect to Ollama. {str(e)}"

def search_movies(query, top_k=5, min_rating=7.0):
    # 1. Generate Embedding for Query
    query_embedding = model.encode([query])[0].tolist()
    
    # 2. Search in Qdrant (Vector Search)
    search_filter = Filter(
        must=[
            FieldCondition(
                key="vote_average",
                range=Range(gte=min_rating)
            )
        ]
    )

    results = client.query_points(
        collection_name=collection_name,
        query=query_embedding,
        limit=top_k,
        query_filter=search_filter
    )
    
    # 3. Prepare Context for LLM
    context_docs = []
    for result in results.points:
        doc = {
            "title": result.payload['title'],
            "rating": result.payload['vote_average'],
            "plot": result.payload['overview'][:200], # Truncate plot for context
            "score": result.score
        }
        context_docs.append(doc)
    
    # 4. Ask LLM to Rank/Select based on Query
    context_str = json.dumps(context_docs, indent=2)
    
    prompt = f"""
You are a movie recommendation expert.

Here is the user's query: "{query}"

Here are the top 5 movies retrieved from a vector database:
{context_str}

Your task:
1. Analyze the user's query and the movie details.
2. Select the BEST movie from the list that matches the query.
3. If none match well, say so.
4. Return the result in the following JSON format:
{{
  "best_movie": "Movie Title",
  "reason": "Brief explanation"
}}
"""
    
    llm_response_text = get_llm_response(prompt)
    #add logs
    print("\n=== DEBUG: Raw LLM Response ===")
    print(llm_response_text)
    print("=== END DEBUG ===\n")
    # 5. Parse LLM Response
    try:
    # Clean up potential markdown code blocks
        if "```json" in llm_response_text:
            llm_response_text = llm_response_text.split("```json")[1].split("```")[0].strip()
        elif "```" in llm_response_text:
            llm_response_text = llm_response_text.split("```")[1].split("```")[0].strip()
        
        # NEW: Extract JSON object even if there's explanatory text before it
        json_match = re.search(r'\{.*\}', llm_response_text, re.DOTALL)
        if json_match:
            json_str = json_match.group(0)
            final_choice = json.loads(json_str)
        else:
            raise json.JSONDecodeError("No JSON found", "", 0)
        
        return final_choice
    
    except json.JSONDecodeError:
        # Fallback if LLM doesn't return perfect JSON
        print("\n[LLM returned non-standard JSON, falling back to vector results...]")
        return {
            "best_movie": results.points[0].payload['title'] if results.points else "None",
            "reason": "LLM formatting error, using vector similarity"
    }

# Interactive loop
while True:
    query = input("\nDescribe a movie (or 'quit' to exit): ")
    
    if query.lower() == 'quit':
        break
    
    print("\nThinking... (Querying Qdrant and consulting LLM)")
    result = search_movies(query, top_k=5)
    
    print(f"\nQuery: '{query}'")
    print(f"\nRecommended Movie: {result['best_movie']}")
    print(f"Reason: {result['reason']}")

print("Goodbye!")

    