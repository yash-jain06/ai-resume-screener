
"""Resume Screener - single file. Run: streamlit run resume_screener.py"""
import streamlit as st
from dotenv import load_dotenv

load_dotenv()  # reads .env so keys never live in code

#"""Core logic (LangChain v1 style).

#Flow:  file -> text -> chunks -> embeddings -> Chroma
 #      job description -> retrieve best resume chunks -> LLM (structured output) -> report
#Models are injected, so the same code runs with Gemini, Groq, OpenAI, Claude or a fake (tests).
#"""
import os
import tempfile
from pathlib import Path
from typing import Literal

from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field

# ---------------------------------------------------------------- output schema
# Structured output replaces the old regex trick: the LLM must return this shape.
class ResumeReport(BaseModel):
    suitability_score: int = Field(ge=0, le=100, description="Overall fit, 0-100")
    verdict: Literal["strong_fit", "partial_fit", "weak_fit"]
    summary: str = Field(description="2-3 sentence overall impression")
    matched_skills: list[str] = Field(description="Skills required by the job that the resume shows")
    missing_skills: list[str] = Field(description="Required skills the resume does not show")
    key_concerns: list[str]
    recommendations: list[str] = Field(description="How the candidate could improve the resume for this job")


# ---------------------------------------------------------------- model factories
def get_llm() -> BaseChatModel:
    """Any provider via one string, e.g. MODEL='google_genai:gemini-2.5-flash',
    'groq:llama-3.3-70b-versatile', 'openai:gpt-5-mini', 'anthropic:claude-sonnet-4-5'."""
    from langchain.chat_models import init_chat_model
    return init_chat_model(os.getenv("MODEL", "google_genai:gemini-2.5-flash"), temperature=0.2)


def get_embeddings() -> Embeddings:
    """Stick to ONE embedding model per vector store (vectors from different models don't match)."""
    from langchain_google_genai import GoogleGenerativeAIEmbeddings
    return GoogleGenerativeAIEmbeddings(model=os.getenv("EMBED_MODEL", "models/gemini-embedding-001"))


# ---------------------------------------------------------------- 1. load file -> text
def _read_pdf(path: str) -> str:
    from pypdf import PdfReader
    return "\n".join((p.extract_text() or "") for p in PdfReader(path).pages)


def _read_docx(path: str) -> str:
    import docx2txt
    return docx2txt.process(path)


def _read_txt(path: str) -> str:
    return Path(path).read_text(encoding="utf-8", errors="ignore")


LOADERS = {".pdf": _read_pdf, ".docx": _read_docx, ".txt": _read_txt}


def extract_text(filename: str, data: bytes) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix not in LOADERS:
        raise ValueError(f"Unsupported file type '{suffix}'. Use PDF, DOCX or TXT.")
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(data)
        path = tmp.name
    try:
        text = LOADERS[suffix](path).strip()
    finally:
        os.remove(path)
    if not text:
        raise ValueError("No text found (scanned PDF? it would need OCR).")
    return text


# ---------------------------------------------------------------- 2. chunk + embed + store
def build_vectorstore(resume_text: str, embeddings: Embeddings,
                      persist_dir: str | None = None) -> Chroma:
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)  # characters
    chunks = splitter.create_documents([resume_text])
    # In-memory by default, so every upload is a fresh resume (no mixing candidates).
    return Chroma.from_documents(chunks, embeddings, persist_directory=persist_dir)


# ---------------------------------------------------------------- 3. retrieve + analyse
PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are an expert technical recruiter. Judge the resume ONLY on the evidence given. "
     "Do not invent skills. If something is not in the excerpts, treat it as missing."),
    ("human",
     "JOB DESCRIPTION:\n{job}\n\nMOST RELEVANT RESUME EXCERPTS:\n{context}\n\n"
     "Return the structured report."),
])


def analyze(job: str, store: Chroma, llm: BaseChatModel, k: int = 6) -> ResumeReport:
    hits = store.similarity_search(job, k=k)                    # retriever step (real RAG)
    context = "\n---\n".join(h.page_content for h in hits)
    chain = PROMPT | llm.with_structured_output(ResumeReport)   # LCEL: prompt | model-with-schema
    return chain.invoke({"job": job, "context": context})


def screen(filename: str, data: bytes, job: str, llm=None, embeddings=None) -> tuple[ResumeReport, str]:
    """End-to-end helper used by the UI. Returns (report, resume_text)."""
    text = extract_text(filename, data)
    store = build_vectorstore(text, embeddings or get_embeddings())
    return analyze(job, store, llm or get_llm()), text


# ================================================================ UI (Streamlit)

st.set_page_config(page_title="Resume Screener", page_icon="📄", layout="wide")
st.title("📄 Resume Screener (LangChain + Chroma)")

left, right = st.columns(2)
job = left.text_area("Job description", height=300, placeholder="Paste the job requirements here...")
upload = right.file_uploader("Resume", type=["pdf", "docx", "txt"])

if st.button("Analyze", type="primary", disabled=not (job and upload)):
    try:
        with st.spinner("Reading resume, retrieving evidence, scoring..."):
            report, text = screen(upload.name, upload.getvalue(), job)
    except Exception as e:  # show friendly errors instead of a traceback
        st.error(f"Could not analyze: {e}")
        st.stop()

    c1, c2 = st.columns([1, 3])
    c1.metric("Suitability", f"{report.suitability_score}%")
    c1.caption(report.verdict.replace("_", " ").title())
    c2.write(report.summary)

    a, b = st.columns(2)
    a.subheader("✅ Matched skills");  a.write(report.matched_skills or "-")
    b.subheader("❌ Missing skills");  b.write(report.missing_skills or "-")
    st.subheader("⚠️ Key concerns");   st.write(report.key_concerns or "-")
    st.subheader("💡 Recommendations"); st.write(report.recommendations or "-")

    with st.expander("Extracted resume text"):
        st.text(text)
    st.download_button("Download report (JSON)", report.model_dump_json(indent=2), "report.json")
