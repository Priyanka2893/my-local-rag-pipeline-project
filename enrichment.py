import spacy

# Load the local English NLP model we just downloaded
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    print("Error: Please run 'python -m spacy download en_core_web_sm' in your terminal first.")

def enrich_chunks(chunks, source_filename):
    print(f"Step 3.5: Enriching {len(chunks)} chunks with Metadata and Entities...")
    
    enriched_data = []
    
    for index, chunk_text in enumerate(chunks):
        # 1. METADATA: Basic info about where this text came from
        metadata = {
            "source_document": source_filename,
            "chunk_id": index
        }
        
        # 2. ENTITY EXTRACTION: Let spaCy read the text and find proper nouns
        doc = nlp(chunk_text)
        entities = []
        for ent in doc.ents:
            # ent.text is the word (e.g., "Apple"), ent.label_ is what it is (e.g., "ORG" for Organization)
            entities.append(f"{ent.text} ({ent.label_})") 
            
        # We remove duplicates so our list is clean
        metadata["entities"] = list(set(entities))
        
        # 3. ENGINEERED FEATURES: Calculate useful metrics
        # Example: Let's calculate a simple 'word_count' to know how dense the chunk is
        word_count = len(chunk_text.split())
        metadata["word_count"] = word_count
        
        # Combine everything into one neat package
        enriched_chunk = {
            "text": chunk_text,
            "metadata": metadata
        }
        
        enriched_data.append(enriched_chunk)
        
    return enriched_data

# Let's test it out!
if __name__ == "__main__":
    # We will just use dummy text to test this specific file
    test_chunks = [
        "In Q3 of 2023, Microsoft acquired Activision Blizzard for 68 billion dollars in Seattle.",
        "Priyanka is building a completely local RAG system on her Mac."
    ]
    
    results = enrich_chunks(test_chunks, "test_document.pdf")
    
    print("\n✅ SUCCESS! Here is what our Enriched Data looks like:\n")
    for r in results:
        print(f"Text: {r['text']}")
        print(f"Metadata: {r['metadata']}")
        print("-" * 50)