import chromadb
from chromadb.utils import embedding_functions
from embedder import get_embeddings

class ChromaStore:
    def __init__(self, collection_name="ai_manuals"):
        # Persistent local storage
        self.client = chromadb.PersistentClient(path="embeddings/chroma_db")

        # Try to get collection, else create it
        try:
            self.collection = self.client.get_collection(name=collection_name)
        except chromadb.errors.NotFoundError:
            self.collection = self.client.create_collection(name=collection_name)

        # MiniLM embeddings
        self.embedding_function = embedding_functions.DefaultEmbeddingFunction()

    def add_texts(self, texts):
        ids = [f"id_{i}" for i in range(len(texts))]
        embeddings = get_embeddings(texts).tolist()
        self.collection.add(
            ids=ids,
            documents=texts,
            embeddings=embeddings
        )

    def search(self, query, top_k=3):
        query_embedding = get_embeddings([query]).tolist()[0]
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )
        return results['documents'][0]
