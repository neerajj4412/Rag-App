from dotenv import load_dotenv
load_dotenv()




import streamlit as st
from rag_backend import (
    load_documents_from_folder,
    chunk_documents,
    create_vectorstore,
    rag_answer
)

# -----------------------------
# Streamlit Page Config
# -----------------------------
st.set_page_config(
    page_title="RAG Q&A Assistant",
    layout="wide"
)

st.title("📄 Retrieval-Augmented Q&A System")
st.caption("Ask questions grounded in internal documents")

# -----------------------------
# Load & Cache Vector Store
# -----------------------------
@st.cache_resource
def initialize_vectorstore():
    documents = load_documents_from_folder("docs")
    chunks = chunk_documents(documents, chunk_size=500)
    vectorstore = create_vectorstore(chunks)
    return vectorstore

with st.spinner("Initializing knowledge base..."):
    vectorstore = initialize_vectorstore()

st.success("Knowledge base loaded successfully!")

# -----------------------------
# User Input
# -----------------------------
query = st.text_input(
    "Ask a question based on the documents:",
    placeholder="e.g. How does the system reduce hallucinations?"
)

# -----------------------------
# Answer Generation
# -----------------------------
if query:
    with st.spinner("Generating answer..."):
        answer, sources = rag_answer(query, vectorstore)

    st.subheader("Answer")
    st.write(answer)

    st.subheader("Sources")
    if sources:
        for src in sources:
            st.write(f"- {src}")
    else:
        st.write("No sources available")
