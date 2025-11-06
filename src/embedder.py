from sentence_transformers import SentenceTransformer

# Load MiniLM embeddings model
model = SentenceTransformer('all-MiniLM-L6-v2')

def get_embeddings(text_list):
    return model.encode(text_list, convert_to_numpy=True)
