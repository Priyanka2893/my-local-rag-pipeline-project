# We import the tools we installed earlier. 
# Think of these like importing standard Java libraries.
import pytesseract
from pdf2image import convert_from_path

def extract_text(pdf_path):
    print(f"Step 1: Opening {pdf_path}...")
    
    # PDF readers can't read scanned images, so we first convert 
    # every page of the PDF into a picture (JPEG/PNG).
    pages = convert_from_path(pdf_path)
    
    full_text = ""

    # We loop through every single picture (page) we just created
    for page_number, page_image in enumerate(pages):
        print(f"Step 2: Using OCR to scan page {page_number + 1}...")
        
        # Pytesseract looks at the picture and guesses the English words
        text = pytesseract.image_to_string(page_image)
        
        # We add the text from this page to our main pile of text
        full_text += text + "\n--- End of Page ---\n"

    return full_text

# This is the "main" method equivalent in Python. 
# It only runs if we execute this specific file.
if __name__ == "__main__":
    # Put a dummy PDF in your folder and change this name!
    my_file = "docs/rag.pdf" 
    
    try:
        result = extract_text(my_file)
        print("\nSUCCESS! Here are the first 500 characters we found:\n")
        print(result[:500]) # Prints just the first 500 characters
    except Exception as e:
        print(f"Oops, something went wrong: {e}")