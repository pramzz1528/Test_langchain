📘 LangChain-style PDF → Embeddings App

A Streamlit web app that demonstrates how to process PDF documents, split them into text chunks, and generate embeddings using either OpenAI or Google Gemini (GenAI) models.
This serves as a foundation for building Retrieval-Augmented Generation (RAG) applications.

🚀 Features

📄 PDF text extraction using PyPDF

🧩 Text chunking with RecursiveCharacterTextSplitter

🧠 Embedding generation with:

OpenAI (text-embedding-3-small)

Gemini (Google Generative AI)`

⚙️ Customizable chunk size and overlap from the sidebar

🔍 Extensible for RAG systems with Vector DB (Chroma, FAISS, Pinecone)

🧰 Requirements

Install all required dependencies before running:

pip install -U streamlit langchain-text-splitters pypdf openai google-generative-ai

🔑 API Keys

You’ll need to set at least one of the following:

Provider	Environment Variable	Description
OpenAI	OPENAI_API_KEY	For OpenAI embeddings
Google GenAI	GOOGLE_API_KEY	For Gemini embeddings

You can also paste API keys directly in the Streamlit sidebar.

▶️ How to Run

Save the file as test_langchain.py.

Open a terminal in the same directory.

Run:

streamlit run test_langchain.py


Open the local URL (usually http://localhost:8501) to view the app.

🧠 How It Works

Upload PDF:
The app reads and extracts text using PyPDF.PdfReader.

Split Text:
The text is chunked using LangChain’s RecursiveCharacterTextSplitter, allowing configurable chunk size and overlap.

Generate Embeddings:

If using OpenAI, embeddings are created using the text-embedding-3-small model.

If using Gemini, embeddings are generated with models/embedding-001.

Output:
Displays the extracted chunks and embedding statistics (vector length, etc.).

🧩 Extend This App

You can extend this simple demo into a full RAG pipeline by integrating:

🗂️ ChromaDB, FAISS, or Pinecone for vector storage

💬 LangChain Chains for context retrieval and LLM queries

🧠 Memory modules for conversational context retention

🤖 Chat-based UI for document QA

Example extensions:

from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings

⚠️ Common Errors
Error	Cause	Fix
ModuleNotFoundError: No module named 'streamlit'	Streamlit not installed	pip install streamlit
❌ Missing module 'langchain-text-splitters'	LangChain splitters not installed	pip install -U langchain-text-splitters
openai.error.AuthenticationError	Missing or invalid API key	Check OPENAI_API_KEY
Gemini embedding error	Missing google-generative-ai or invalid key	Install and configure correctly
📚 Credits

Developed as an educational tool for understanding:

LangChain text processing

Embedding models

RAG (Retrieval-Augmented Generation) pipelines
