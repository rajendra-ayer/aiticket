import os
from pdf_loader import load_pdf_text, chunk_text
from vector_store import ChromaStore

PDF_FOLDER = "data/pdfs"

def build_chroma_index(pdf_folder=PDF_FOLDER, chunk_size=500):
    store = ChromaStore()
    all_chunks = []

    for filename in os.listdir(pdf_folder):
        if filename.endswith(".pdf"):
            pdf_path = os.path.join(pdf_folder, filename)
            print(f"Processing {pdf_path}...")
            text = load_pdf_text(pdf_path)
            chunks = chunk_text(text, chunk_size=chunk_size)
            all_chunks.extend(chunks)

    store.add_texts(all_chunks)
    print(f"ChromaDB index built with {len(all_chunks)} chunks.")

if __name__ == "__main__":
    build_chroma_index()
