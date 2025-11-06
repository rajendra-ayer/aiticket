from vector_store import ChromaStore
from transformers import pipeline

# Load Chroma vector store
store = ChromaStore()

# HuggingFace text-generation pipeline
generator = pipeline("text-generation", model="distilgpt2")

def rag_answer(query, top_k=3, confidence_threshold=0.6):
    chunks = store.search(query, top_k=top_k)
    context = " ".join(chunks)

    prompt = f"Use the following context to answer the question:\n{context}\n\nQuestion: {query}\nAnswer:"
    output = generator(prompt, max_length=200, do_sample=True)
    answer = output[0]['generated_text'].split("Answer:")[-1].strip()

    confidence = min(1.0, len(context)/len(answer)/10)
    return answer, confidence, chunks
