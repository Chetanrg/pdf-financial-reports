# PDF Financial Reports RAG

RAG over local PDF financial reports using LangChain + FAISS + Groq/Hugging Face. Built for Hugging Face Spaces with **uv**.

## 0) Put PDFs
Place your PDFs in `./data/` (e.g., annual reports, investor presentations, quarterly results).

## 1) Local run (uv)
```bash
uv sync
uv run ingest           # builds ./vectorstore
uv run app              # starts Gradio on http://localhost:7860
