import os
import io
import hashlib
from typing import List, Dict

import streamlit as st
import chromadb
from pypdf import PdfReader
from docx import Document
from google import genai

st.set_page_config(page_title="Chat With Your Documents", page_icon="📚", layout="wide")

GENERATION_MODEL = "gemini-3.5-flash-lite"
EMBEDDING_MODEL = "gemini-embedding-001"

st.title("📚 Chat With Your Documents")
st.caption("Upload PDFs or DOCX files, then ask questions grounded in your documents.")

def get_api_key():
    try:
        return st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        return os.getenv("GEMINI_API_KEY", "")

def extract_text(uploaded_file) -> str:
    name = uploaded_file.name.lower()
    raw = uploaded_file.getvalue()
    if name.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(raw))
        pages = []
        for page_num, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                pages.append(f"[Page {page_num}]\n{text}")
        return "\n\n".join(pages)
    if name.endswith(".docx"):
        doc = Document(io.BytesIO(raw))
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    if name.endswith(".txt"):
        return raw.decode("utf-8", errors="ignore")
    raise ValueError("Unsupported file type. Upload PDF, DOCX, or TXT.")

def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 150) -> List[str]:
    words = text.split()
    if not words:
        return []
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end]).strip()
        if chunk:
            chunks.append(chunk)
        if end == len(words):
            break
        start = max(end - overlap, start + 1)
    return chunks

def embed_texts(client, texts: List[str], task_type: str) -> List[List[float]]:
    vectors = []
    # Small batches keep requests manageable.
    for start in range(0, len(texts), 20):
        batch = texts[start:start + 20]
        response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=batch,
            config={"task_type": task_type, "output_dimensionality": 768},
        )
        vectors.extend([item.values for item in response.embeddings])
    return vectors

def init_state():
    if "chroma_client" not in st.session_state:
        st.session_state.chroma_client = chromadb.Client()
        st.session_state.collection = st.session_state.chroma_client.create_collection(
            name="document_chunks"
        )
    if "processed_files" not in st.session_state:
        st.session_state.processed_files = []
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "chunk_count" not in st.session_state:
        st.session_state.chunk_count = 0

init_state()
api_key = get_api_key()

with st.sidebar:
    st.header("⚙️ Settings")
    top_k = st.slider("Retrieved chunks", min_value=2, max_value=8, value=4)
    temperature = st.slider("Answer creativity", 0.0, 1.0, 0.2, 0.1)
    st.caption("Lower temperature gives more focused, document-grounded answers.")
    st.divider()
    st.markdown("**API setup**")
    st.caption("Add GEMINI_API_KEY in Streamlit Secrets. Never paste your key into this app or GitHub.")
    st.markdown(f"Generation model: `{GENERATION_MODEL}`")
    st.markdown(f"Embedding model: `{EMBEDDING_MODEL}`")

if not api_key:
    st.warning("Gemini API key not found. Add this to Streamlit → Manage app → Settings → Secrets:")
    st.code('GEMINI_API_KEY = "YOUR_API_KEY"')
    st.stop()

client = genai.Client(api_key=api_key)

st.subheader("1. Upload your documents")
uploads = st.file_uploader(
    "Choose PDF, DOCX, or TXT files",
    type=["pdf", "docx", "txt"],
    accept_multiple_files=True,
)

if st.button("Process documents", type="primary", disabled=not uploads):
    try:
        all_chunks = []
        metadatas = []
        ids = []
        for uploaded in uploads:
            file_hash = hashlib.sha256(uploaded.getvalue()).hexdigest()[:12]
            if file_hash in st.session_state.processed_files:
                continue
            extracted = extract_text(uploaded)
            if not extracted.strip():
                st.warning(f"No readable text found in {uploaded.name}. Scanned PDFs need OCR before upload.")
                continue
            pieces = chunk_text(extracted)
            for index, piece in enumerate(pieces):
                all_chunks.append(piece)
                metadatas.append({"source": uploaded.name, "chunk": index + 1})
                ids.append(f"{file_hash}_{index}")
            st.session_state.processed_files.append(file_hash)

        if all_chunks:
            with st.spinner("Creating embeddings and storing document chunks..."):
                vectors = embed_texts(client, all_chunks, "RETRIEVAL_DOCUMENT")
                st.session_state.collection.add(
                    ids=ids,
                    documents=all_chunks,
                    metadatas=metadatas,
                    embeddings=vectors,
                )
                st.session_state.chunk_count += len(all_chunks)
            st.success(f"Processed {len(all_chunks)} chunks successfully.")
        else:
            st.info("No new readable document chunks were found.")
    except Exception as exc:
        st.error(f"Document processing failed: {exc}")

if st.session_state.chunk_count:
    st.success(f"Knowledge base ready: {st.session_state.chunk_count} text chunks.")
    with st.expander("Processed documents"):
        st.write("Uploaded files are indexed in this app session. Re-upload after an app restart.")
        st.write(f"Unique files processed: {len(st.session_state.processed_files)}")

st.subheader("2. Ask questions")
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Sources used"):
                for source in message["sources"]:
                    st.write(f"• {source}")

question = st.chat_input("Ask something about your uploaded documents...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    if st.session_state.collection.count() == 0:
        answer = "Please upload and process at least one document before asking a question."
        sources = []
    else:
        try:
            with st.spinner("Searching your documents and generating an answer..."):
                query_vector = embed_texts(client, [question], "RETRIEVAL_QUERY")[0]
                results = st.session_state.collection.query(
                    query_embeddings=[query_vector],
                    n_results=min(top_k, st.session_state.collection.count()),
                    include=["documents", "metadatas", "distances"],
                )
                docs = results.get("documents", [[]])[0]
                metas = results.get("metadatas", [[]])[0]
                context_parts = []
                sources = []
                for doc, meta in zip(docs, metas):
                    source_name = meta.get("source", "Uploaded document")
                    chunk_no = meta.get("chunk", "?")
                    context_parts.append(f"Source: {source_name}, chunk {chunk_no}\n{doc}")
                    sources.append(f"{source_name} (chunk {chunk_no})")
                context = "\n\n---\n\n".join(context_parts)
                prompt = f"""You are a careful document question-answering assistant.
Answer the user's question using ONLY the context below.
If the answer is not present in the context, clearly say: "I couldn't find that information in the uploaded documents."
Do not invent facts. Mention relevant source filenames in your answer when useful.

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}
"""
                response = client.models.generate_content(
                    model=GENERATION_MODEL,
                    contents=prompt,
                    config={"temperature": temperature, "max_output_tokens": 800},
                )
                answer = response.text or "I couldn't generate a response. Please try again."
        except Exception as exc:
            answer = f"An error occurred: {exc}"
            sources = []

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )
    with st.chat_message("assistant"):
        st.markdown(answer)
        if sources:
            with st.expander("Sources used"):
                for source in sources:
                    st.write(f"• {source}")

st.divider()
st.caption("Built with Streamlit, Gemini embeddings, ChromaDB vector search, and Gemini LLM.")
