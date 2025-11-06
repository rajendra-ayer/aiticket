import streamlit as st
from rag_pipeline import rag_answer

st.set_page_config(page_title="AI Support Ticket Assistant")
st.title("AI Support Ticket Assistant")

if 'history' not in st.session_state:
    st.session_state['history'] = []

query = st.text_input("Enter your question:")

if st.button("Ask") and query:
    answer, confidence, chunks = rag_answer(query)
    st.session_state['history'].append((query, answer, confidence, chunks))

for q, a, c, ctx in st.session_state['history']:
    st.markdown(f"**You:** {q}")
    st.markdown(f"**AI:** {a}")
    st.markdown(f"**Confidence:** {c:.2f}")
    if c < 0.5:
        st.markdown("⚠️ Escalate to human agent")
    with st.expander("Context from PDFs"):
        for i, chunk in enumerate(ctx):
            st.markdown(f"**Chunk {i+1}:** {chunk[:200]}...")  # Show first 200 chars
