import os
from pathlib import Path
from typing import Dict, List, Tuple

import gradio as gr
from dotenv import load_dotenv

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.prompts import ChatPromptTemplate
from langchain.schema import Document

# LLMs
from langchain_groq import ChatGroq
from langchain_community.llms import HuggingFaceHub

load_dotenv()

VS_DIR = Path("vectorstore")
EMB_MODEL = os.getenv("EMBEDDINGS_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# LLM selection
PROVIDER = os.getenv("LLM_PROVIDER", "groq").lower()  # groq | hf
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")  # fast + free-tier
HF_TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN", "")
HF_REPO_ID = os.getenv("HF_REPO_ID", "mistralai/Mistral-7B-Instruct-v0.3")  # fallback; change if rate-limited

SYSTEM_PROMPT = (
    "You are a precise financial-analyst assistant. "
    "Answer ONLY from the provided context chunks (which come from company PDF financial reports). "
    "If the answer is not in context, say you don't know. "
    "Be concise and cite sources using [Doc page x] style where x is metadata 'page' if present."
)

PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", "Question:\n{question}\n\nContext:\n{context}\n\nAnswer:"),
    ]
)

def load_vectorstore():
    if not VS_DIR.exists():
        raise RuntimeError(
            "Vector store not found. Run `uv run ingest` locally or ensure Space ran the ingest step."
        )
    embeddings = HuggingFaceEmbeddings(model_name=EMB_MODEL)
    vs = FAISS.load_local(str(VS_DIR), embeddings, allow_dangerous_deserialization=True)
    return vs

def make_llm():
    if PROVIDER == "groq":
        if not GROQ_API_KEY:
            raise RuntimeError("GROQ_API_KEY not set.")
        return ChatGroq(model=GROQ_MODEL, temperature=0.2, max_tokens=1024, timeout=60)
    elif PROVIDER == "hf":
        if not HF_TOKEN:
            raise RuntimeError("HUGGINGFACEHUB_API_TOKEN not set.")
        return HuggingFaceHub(
            repo_id=HF_REPO_ID,
            huggingfacehub_api_token=HF_TOKEN,
            model_kwargs={"temperature": 0.2, "max_new_tokens": 1024},
        )
    else:
        raise RuntimeError("LLM_PROVIDER must be 'groq' or 'hf'.")

def format_context(docs: List[Document]) -> Tuple[str, str]:
    # Build a readable context string and a compact citations string
    ctx_lines = []
    cites = []
    for i, d in enumerate(docs, 1):
        page = d.metadata.get("page", "NA")
        src = d.metadata.get("source", "doc")
        cites.append(f"[Doc page {page}]")
        # Keep context tight to avoid token bloat
        snippet = d.page_content.strip()
        ctx_lines.append(f"---\nSource: {src} | page {page}\n{snippet}")
    return "\n".join(ctx_lines), " ".join(cites)

def answer_query(query: str, k: int = 4) -> Dict[str, str]:
    vs = load_vectorstore()
    retriever = vs.as_retriever(search_kwargs={"k": k})
    docs = retriever.get_relevant_documents(query)
    if not docs:
        return {
            "answer": "I don't have enough information in the indexed PDFs to answer that.",
            "citations": "",
            "contexts": "",
        }
    context_text, cites = format_context(docs)
    llm = make_llm()
    chain = PROMPT | llm
    resp = chain.invoke({"question": query, "context": context_text})
    text = resp.content if hasattr(resp, "content") else str(resp)
    return {"answer": text, "citations": cites, "contexts": context_text}

# -------- Gradio UI --------
with gr.Blocks(title="PDF Financials RAG") as demo:
    gr.Markdown("# 📊 PDF Financial Reports — RAG\nAsk questions answered strictly from your PDF reports.")
    with gr.Row():
        provider = gr.Dropdown(["groq", "hf"], value=PROVIDER, label="LLM Provider (env overrides)")
        top_k = gr.Slider(1, 10, value=4, step=1, label="Top-K Chunks")
    q = gr.Textbox(label="Your question", placeholder="e.g., What is the company's gross NPA for FY24?")
    ask = gr.Button("Ask")
    with gr.Row():
        ans = gr.Markdown()
    with gr.Accordion("Retrieved Context", open=False):
        ctx = gr.Markdown()
    with gr.Accordion("Citations", open=False):
        cite = gr.Markdown()

    def _run(query, prov, k):
        # allow user override at runtime without relying on env
        global PROVIDER
        PROVIDER = prov
        out = answer_query(query, int(k))
        return out["answer"], "```\n" + out["contexts"] + "\n```", out["citations"]

    ask.click(_run, inputs=[q, provider, top_k], outputs=[ans, ctx, cite])

def main():
    demo.launch(server_name="127.0.0.1", server_port=int(os.getenv("PORT", "7860")))

if __name__ == "__main__":
    main()
