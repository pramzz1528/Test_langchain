"""
Streamlit app: LangChain-style PDF loader + text splitter + embeddings
- Supports OpenAI (recommended) and Google GenAI (Gemini) as sidebar options.
- Uses modern package imports and includes helpful fallbacks and errors.

Install required packages before running:

pip install -U streamlit langchain-text-splitters pypdf openai google-generative-ai

Notes:
- For OpenAI embeddings: set environment variable OPENAI_API_KEY or paste key in sidebar.
- For Gemini embeddings: install `google-generative-ai` and set GOOGLE_API_KEY (or configure as described in package docs).

Run:
streamlit run streamlit_langchain_app.py
"""

import os
import io
import streamlit as st
from typing import List

# Robust imports
try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except Exception:
    st.error("❌ Missing module 'langchain-text-splitters'. Run: pip install -U langchain-text-splitters")
    st.stop()

try:
    import openai
    OPENAI_AVAILABLE = True
except Exception:
    OPENAI_AVAILABLE = False

try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except Exception:
    GEMINI_AVAILABLE = False

try:
    from pypdf import PdfReader
except Exception:
    st.error("❌ Missing module 'pypdf'. Run: pip install -U pypdf")
    st.stop()


# ------------------- Utility functions -------------------

def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extract text from PDF using PyPDF."""
    reader = PdfReader(io.BytesIO(file_bytes))
    pages = []
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception:
            pages.append("")
    return "\n\n".join(pages)


def get_openai_embeddings(api_key: str, texts: List[str], model: str = "text-embedding-3-small") -> List[List[float]]:
    """Get embeddings using OpenAI."""
    if not OPENAI_AVAILABLE:
        raise RuntimeError("openai package not installed. Run: pip install openai")
    openai.api_key = api_key
    embeddings = []
    for t in texts:
        resp = openai.Embedding.create(input=t, model=model)
        embeddings.append(resp["data"][0]["embedding"])
    return embeddings


def get_gemini_embeddings(api_key: str, texts: List[str], model: str = "models/embedding-001") -> List[List[float]]:
    """Get embeddings using Gemini (Google GenAI)."""
    if not GEMINI_AVAILABLE:
        raise RuntimeError("google-generativeai package not installed. Run: pip install google-generative-ai")

    genai.configure(api_key=api_key)
    embeddings = []
    for t in texts:
        try:
            resp = genai.embed_content(
                model=model,
                content=t,
            )
            emb = resp.get("embedding") if isinstance(resp, dict) else None
            embeddings.append(emb or [])
        except Exception as e:
            print("Gemini embedding error:", e)
            embeddings.append([])
    return embeddings


# ------------------- Streamlit UI -------------------

st.set_page_config(page_title="LangChain-style PDF → Embeddings", layout="wide")

# Sidebar controls
with st.sidebar:
    st.header("Settings")
    provider = st.selectbox("Embeddings provider", ["OpenAI (recommended)", "Gemini (Google GenAI)"])

    if provider.startswith("OpenAI"):
        openai_key = st.text_input("OpenAI API Key (or set OPENAI_API_KEY env)", type="password")
    else:
        openai_key = ""

    if provider.startswith("Gemini"):
        gemini_key = st.text_input("Gemini (Google) API Key (or set GOOGLE_API_KEY env)", type="password")
    else:
        gemini_key = ""

    st.markdown("---")
    st.markdown("**Splitter settings**")
    chunk_size = st.number_input("Chunk size", min_value=50, max_value=5000, value=1000, step=50)
    chunk_overlap = st.number_input("Chunk overlap", min_value=0, max_value=500, value=200, step=10)
    st.markdown("---")
    st.markdown("*This app only demonstrates splitting + embedding. You can expand it to build a vector DB and a RAG pipeline.*")


# Main layout: center the uploader
st.title("📄 PDF → 🧩 Chunks → 🔢 Embeddings")

col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    uploaded_file = st.file_uploader("Drag and drop a PDF file here", type=["pdf"], accept_multiple_files=False)

if uploaded_file is None:
    st.info("Upload a PDF to start. Use the sidebar to choose provider and keys.")
    st.stop()

# Read bytes
file_bytes = uploaded_file.read()
text = extract_text_from_pdf(file_bytes)

if not text.strip():
    st.error("No extractable text found in the PDF. The PDF may be image-based. Try OCR first.")
    st.stop()

# Split text
splitter = RecursiveCharacterTextSplitter(chunk_size=int(chunk_size), chunk_overlap=int(chunk_overlap))
chunks = splitter.split_text(text)

st.success(f"✅ Extracted text and split into {len(chunks)} chunks.")

# Show first few chunks
st.subheader("🧾 Preview Chunks")
for i, c in enumerate(chunks[:5]):
    st.markdown(f"**Chunk {i+1}** (len={len(c)} chars)")
    st.write(c)

# Embeddings
st.subheader("🧠 Create Embeddings")

if provider.startswith("OpenAI (recommended)"):
    effective_openai_key = openai_key or os.getenv("OPENAI_API_KEY", "")
    if not effective_openai_key:
        st.warning("⚠️ No OpenAI API key provided.")
    else:
        try:
            with st.spinner("Creating OpenAI embeddings..."):
                embs = get_openai_embeddings(effective_openai_key, chunks[:10])  # demo: first 10 chunks
            st.success("✅ Created embeddings for first 10 chunks.")
            st.write(f"Embedding vector length: {len(embs[0]) if embs and embs[0] else 'N/A'}")
        except Exception as e:
            st.error(f"OpenAI embedding error: {e}")

else:
    effective_gemini_key = gemini_key or os.getenv("GOOGLE_API_KEY", "")
    if not effective_gemini_key:
        st.warning("⚠️ No Gemini API key provided.")
    else:
        try:
            with st.spinner("Creating Gemini embeddings..."):
                embs = get_gemini_embeddings(effective_gemini_key, chunks[:10])
            st.success("✅ Created embeddings for first 10 chunks.")
            st.write(f"Embedding vector length: {len(embs[0]) if embs and embs[0] else 'N/A'}")
        except Exception as e:
            st.error(f"Gemini embedding error: {e}")

st.markdown("---")
st.caption("This app is intentionally minimal and designed to be a stable starting point. Expand by adding Vector DB (Chroma/FAISS) and chat functionality for a full RAG system.")
