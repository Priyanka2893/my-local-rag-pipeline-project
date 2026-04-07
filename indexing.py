from sentence_transformers import SentenceTransformer
from opensearchpy import OpenSearch
from extraction import extract_text
from chunking import get_text_chunks
from enrichment import enrich_chunks
import os

# 1. Connect to our local OpenSearch Database (running in Docker)
client = OpenSearch(
    hosts=[{'host': 'localhost', 'port': 9200}],
    use_ssl=False,
    verify_certs=False
)

# We name our database table
INDEX_NAME = "my-enriched-docs"

def setup_database():
    print("Step 4: Setting up the Vector Database with Metadata support...")
    
    # We define the "schema" for our database table
    index_body = {
        "settings": {
            "index": {
                "knn": True # Enables Vector Math search
            }
        },
        "mappings": {
            "properties": {
                "text": {"type": "text"},
                # We tell the database to expect our newly created metadata!
                "metadata": {
                    "properties": {
                        "source_document": {"type": "keyword"},
                        "chunk_id": {"type": "integer"},
                        "entities": {"type": "keyword"},
                        "word_count": {"type": "integer"}
                    }
                },
                "embedding": {
                    "type": "knn_vector", 
                    "dimension": 384,     # Our AI model outputs 384 numbers per chunk
                    "method": {
                        "name": "hnsw",
                        "space_type": "cosine" # Measures angles between vectors
                    }
                }
            }
        }
    }
    
    # Create the index if it doesn't exist yet
    if not client.indices.exists(index=INDEX_NAME):
        client.indices.create(index=INDEX_NAME, body=index_body)
        print(f"Created new database index: '{INDEX_NAME}'")
    else:
        print(f"Index '{INDEX_NAME}' already exists. We will add to it.")

def index_documents(enriched_chunks):
    print("Step 5: Downloading AI Embedding Model and generating vectors...")
    model = SentenceTransformer('all-MiniLM-L6-v2') 
    
    for doc in enriched_chunks:
        # Turn the text into math
        vector = model.encode(doc["text"]).tolist()
        
        # Create the final document payload containing EVERYTHING
        payload = {
            "text": doc["text"],
            "metadata": doc["metadata"],
            "embedding": vector
        }
        
        # Save it to OpenSearch
        client.index(index=INDEX_NAME, body=payload)
        
    print(f"✅ Successfully saved {len(enriched_chunks)} enriched chunks to OpenSearch!")

if __name__ == "__main__":
    my_file = "docs/rag.pdf" 
    
    if not os.path.exists(my_file):
        print(f"Error: I cannot find '{my_file}'.")
    else:
        try:
            # --- THE MASTER PIPELINE ---
            # 1. Extract raw text from PDF
            raw_text = extract_text(my_file)
            
            # 2. Chop into manageable pieces
            chunks = get_text_chunks(raw_text)
            
            # 3. Add tags, entities, and word counts
            enriched_data = enrich_chunks(chunks, "rag.pdf")
            
            # 4. Prepare the database
            setup_database()
            
            # 5. Turn into math and save!
            index_documents(enriched_data)
            
        except Exception as e:
            print(f"Oops, something went wrong: {e}")