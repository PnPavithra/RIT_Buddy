# rag_pipeline.py

import os
import io
import tempfile
from typing import Optional, List

import fitz  # PyMuPDF
import pytesseract
from PIL import Image

from langchain_core.documents import Document
from sentence_transformers import SentenceTransformer
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama

# Folder where FAISS index is saved
INDEX_FOLDER = "faiss_index"


# -----------------------------------------------------
# Embeddings (MiniLM)
# -----------------------------------------------------

class LocalEmbeddings(Embeddings):
    def __init__(self):
        self.model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    def embed_documents(self, texts: List[str]):
        return self.model.encode(texts).tolist()

    def embed_query(self, text: str):
        return self.model.encode([text])[0].tolist()


embeddings = LocalEmbeddings()


# -----------------------------------------------------
# Local LLM (Mistral 7B via Ollama)
# -----------------------------------------------------

llm = ChatOllama(
    model="mistral",
    temperature=0.2
)


# -----------------------------------------------------
# Load existing FAISS index (multi-PDF persistent mode)
# -----------------------------------------------------

vector_store: Optional[FAISS] = None

if os.path.exists(INDEX_FOLDER):
    try:
        vector_store = FAISS.load_local(
            INDEX_FOLDER,
            embeddings,
            allow_dangerous_deserialization=True
        )
        print("🔄 Loaded existing FAISS index from disk.")
    except Exception as e:
        print("⚠️ Failed to load FAISS index:", e)
else:
    print("ℹ️ No FAISS index found. It will be created on first PDF upload.")


# -----------------------------------------------------
# OCR Extraction
# -----------------------------------------------------

def extract_text_with_ocr(pdf_path: str) -> List[str]:
    """Extract text from each page using OCR."""
    text_pages = []
    doc = fitz.open(pdf_path)

    for page in doc:
        pix = page.get_pixmap()
        img = Image.open(io.BytesIO(pix.tobytes()))
        text = pytesseract.image_to_string(img)
        text_pages.append(text)

    return text_pages


# -----------------------------------------------------
# Index PDF (APPEND MODE ALWAYS)
# -----------------------------------------------------

def index_pdf_bytes(pdf_bytes: bytes, file_name: str, reset_store: bool = False):
    """
    Index a new PDF by adding it to the existing FAISS index.
    reset_store=False ensures MULTI-PDF history is kept forever.
    """
    global vector_store

    # Save PDF temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(pdf_bytes)
        pdf_path = tmp.name

    # Step 1: Try PyMuPDF text extraction
    doc = fitz.open(pdf_path)
    text_pages = []

    for page in doc:
        extracted = page.get_text()
        if extracted.strip():
            text_pages.append(extracted)

    # Step 2: If no text → OCR fallback
    if len(text_pages) == 0:
        print("⚠️ No text found — using OCR...")
        text_pages = extract_text_with_ocr(pdf_path)

    if all(not t.strip() for t in text_pages):
        raise Exception("PDF has no extractable text even after OCR.")

    # Convert to LangChain Documents
    docs = [Document(page_content=t) for t in text_pages]

    # Chunk documents
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = splitter.split_documents(docs)

    print(f"📄 Extracted {len(chunks)} chunks from: {file_name}")

    # Step 3: Build or append to FAISS index
    if reset_store or vector_store is None:
        # Create new index
        vector_store = FAISS.from_documents(chunks, embeddings)
    else:
        # Append to existing index (MULTI-PDF MODE)
        vector_store.add_documents(chunks)

    # Step 4: Save index
    os.makedirs(INDEX_FOLDER, exist_ok=True)
    vector_store.save_local(INDEX_FOLDER)

    print("💾 FAISS index updated and saved to disk.")


# -----------------------------------------------------
# Querying Function
# -----------------------------------------------------

def ask_from_pdf(question: str) -> str:
    global vector_store

    if vector_store is None:
        return "❌ No PDFs indexed yet. Upload a PDF first."

    docs = vector_store.similarity_search(question, k=4)

    if not docs:
        return "❌ I couldn't find relevant information in any indexed PDFs."

    context = "\n\n".join(d.page_content for d in docs)

    prompt = f"""
You are a helpful college assistant.
Answer ONLY using the context below.

If the answer is not present, clearly say:
"I don't know based on the available PDFs."

Context:
{context}

Question:
{question}

Answer:
"""

    response = llm.invoke(prompt)
    return response.content
