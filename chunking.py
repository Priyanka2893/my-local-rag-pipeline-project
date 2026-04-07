# We import LangChain's text splitting tool
from langchain_text_splitters import RecursiveCharacterTextSplitter

# We import the exact extraction function YOU just built!
from extraction import extract_text
import os

def get_text_chunks(text):
    print("Step 3: Breaking text into manageable chunks...")
    
    # Configure how we want to chop up the document
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,     # Max 500 characters per chunk
        chunk_overlap=50,   # Let the chunks overlap by 50 characters so we don't lose context between them
        length_function=len
    )
    
    # Do the actual splitting
    chunks = text_splitter.split_text(text)
    return chunks

if __name__ == "__main__":
    my_file = "docs/rag.pdf" 
    
    if not os.path.exists(my_file):
        print(f"Error : Please check if this file exists {my_file} and try again.")
    else:
        try:
            # 1. First, we get the raw text using your extraction.py code
            raw_text = extract_text(my_file)
            
            # 2. Next, we slice it into chunks
            document_chunks = get_text_chunks(raw_text)
            
            print(f"\n✅ SUCCESS! We broke the document into {len(document_chunks)} separate chunks.")
            print("=" * 50)
            print("Here is Chunk #1:\n")
            print(document_chunks[0])
            print("=" * 50)
            print("Here is Chunk #2:\n")
            print(document_chunks[1])
            print("=" * 50)
            
        except Exception as e:
            print(f"Oops, something went wrong: {e}")