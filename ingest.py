import os
import glob
from pathlib import Path
from typing import List

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

DATA_DIR = Path("data")
VS_DIR = Path("vectorstore")
EMB_MODEL = os.getenv("EMBEDDINGS_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

def load_pdfs(paths: List[Path]):
    docs = []
    for p in paths:
        try:
            loader = PyMuPDFLoader(str(p))
            docs.extend(loader.load())
        except Exception as e:
            print(f"[WARN] Failed to load {p}: {e}")
    return docs

def build_splits(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", " ", ""],
    )
    return splitter.split_documents(docs)

def build_store(chunks):
    embeddings = HuggingFaceEmbeddings(model_name=EMB_MODEL)
    vs = FAISS.from_documents(chunks, embeddings)
    VS_DIR.mkdir(parents=True, exist_ok=True)
    vs.save_local(str(VS_DIR))
    print(f"[OK] Vector store saved to {VS_DIR.resolve()}")

def main():
    pdfs = sorted([Path(p) for p in glob.glob(str(DATA_DIR / "*.pdf"))])
    if not pdfs:
        print("[ERR] No PDFs found in ./data. Add files and rerun.")
        return
    print(f"[INFO] Loading {len(pdfs)} PDFs...")
    docs = load_pdfs(pdfs)
    print(f"[INFO] Loaded {len(docs)} raw pages. Splitting...")
    chunks = build_splits(docs)
    print(f"[INFO] {len(chunks)} chunks. Building FAISS...")
    build_store(chunks)

if __name__ == "__main__":
    main()
