# AI Resume Screener

A Streamlit app that compares a resume against a job description and returns a structured fit report: score, verdict, matched and missing skills, concerns, and recommendations.

It uses **retrieval-augmented generation (RAG)**: the resume is split into chunks and embedded, then only the chunks most relevant to the job description are sent to the LLM. The model returns a validated Pydantic object, so there is no regex parsing of free text.

## How it works

```
resume (PDF/DOCX/TXT)
   -> extract text
   -> split into chunks (500 chars, 50 overlap)
   -> embed chunks -> in-memory Chroma vector store
job description
   -> retrieve top-k most similar resume chunks
   -> prompt + LLM with structured output (Pydantic)
   -> report shown in the UI
```

## Workflow

```mermaid
flowchart TD
    A[Upload resume<br/>PDF, DOCX or TXT] --> B[Extract text]
    B --> C[Split into chunks<br/>500 chars, 50 overlap]
    C --> D[Embed chunks]
    D --> E[(Chroma vector store<br/>in memory)]
    F[Paste job description] --> G[Retrieve top 6<br/>most similar chunks]
    E --> G
    G --> H[Prompt + LLM<br/>structured output]
    H --> I[Validated ResumeReport<br/>score, verdict, skills, concerns]
    I --> J[Streamlit UI shows the report]
```

1. **Upload:** the user adds a resume (PDF, DOCX or TXT) and pastes a job description.
2. **Extract:** the file is read into plain text.
3. **Chunk:** the text is split into overlapping pieces so no sentence is cut off from its context.
4. **Embed and store:** each chunk becomes a vector and is stored in an in-memory Chroma index.
5. **Retrieve:** the job description is embedded, and the 6 closest resume chunks are fetched.
6. **Analyze:** those chunks and the job description go into a prompt, and the LLM returns a report that matches a Pydantic schema.
7. **Display:** Streamlit shows the score, verdict, matched and missing skills, concerns and recommendations.

## Design choices

| Step | Choice |
|------|--------|
| Chunking | `RecursiveCharacterTextSplitter`, 500 chars, 50 overlap |
| Embeddings | Google Gemini embeddings (configurable) |
| Vector store | Chroma, in memory, rebuilt per upload |
| Retrieval | similarity search, `k = 6` |
| LLM | any provider via `init_chat_model` (Gemini by default) |
| Output | Pydantic `ResumeReport` through `with_structured_output` |
| UI | Streamlit |

## Report format

- `suitability_score` (0-100)
- `verdict`: strong_fit, partial_fit or weak_fit
- `summary`
- `matched_skills`, `missing_skills`
- `key_concerns`
- `recommendations`

## Setup

Requires Python 3.10+.

```bash
git clone https://github.com/Yash-jain06/ai-resume-screener.git
cd ai-resume-screener

python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file (see `.env.example`):

```
GOOGLE_API_KEY=your_key_here
MODEL=google_genai:gemini-3.5-flash-lite
```

Get a free key at [Google AI Studio](https://aistudio.google.com). Model names change over time; if you see a "model not found" error, copy a current model ID from AI Studio into `MODEL`. The embedding model can be overridden with `EMBED_MODEL`.

## Run

```bash
streamlit run resume.py
```

Upload a resume, paste a job description, and click analyze.

## Configuration

| Variable | Purpose | Default |
|----------|---------|---------|
| `GOOGLE_API_KEY` | API key for Gemini | required |
| `MODEL` | `provider:model-name` string | `google_genai:gemini-3.5-flash-lite` |
| `EMBED_MODEL` | embedding model | Gemini embedding model |

To use another provider, install its LangChain package (for example `langchain-openai`), set its API key, and change `MODEL`. Keep the same embedding model for storing and querying.

## Limitations and responsible use

- This is a decision-support demo, not a hiring tool. Scores should not be used to reject candidates automatically.
- LLMs can reflect bias and can be wrong. A human should review every result.
- Resumes contain personal data. Nothing is stored on disk, but the text is sent to the model provider you configure.
- Resume text is untrusted input and could contain hidden instructions aimed at the model.
- Scanned (image-only) PDFs are not supported because there is no OCR step.

## Possible improvements

- Compare several resumes against one job description and rank them
- Add OCR for scanned PDFs
- Evaluate retrieval quality (for example with Ragas)
- Add a local model option with Ollama

## Tech stack

Python, LangChain, Chroma, Pydantic, Streamlit, Google Gemini