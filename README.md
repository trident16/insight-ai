# insight.ai 🔎

[![CI](https://github.com/trident16/insight-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/trident16/insight-ai/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-blue)
![Hugging Face](https://img.shields.io/badge/LLM-Hugging%20Face-yellow)

**Ask questions about your own documents.** Upload PDFs, Word files, text or Markdown, then chat with them. insight.ai finds the passages that answer your question and has an LLM write an answer that **cites its sources**, or tells you honestly that the answer isn't in your documents.

Built with **Python, Retrieval-Augmented Generation (RAG), Hugging Face (embeddings + LLM), FAISS and Streamlit**.

## How it works

```mermaid
flowchart LR
    subgraph Indexing[When you upload]
        D[PDF / DOCX / TXT / MD] --> L[Extract text<br/>with page numbers]
        L --> C[Split into<br/>overlapping chunks]
        C --> E1[Embed<br/>all-MiniLM-L6-v2]
        E1 --> V[(FAISS index)]
    end

    subgraph Answering[When you ask]
        Q[Question] --> E2[Embed]
        E2 --> S[Find top-k<br/>similar chunks]
        V --> S
        S -->|similarity ≥ threshold| P[Grounded prompt<br/>numbered passages]
        S -->|nothing relevant| N["I couldn't find that<br/>in your documents."]
        P --> LLM[LLM<br/>Qwen2.5-7B-Instruct]
        LLM --> A[Answer with<br/>citations 1, 2]
    end
```

1. **Load:** text is extracted from each file, keeping page numbers for PDFs.
2. **Chunk:** text is split into ~800-character chunks that overlap by 150 characters and end at paragraph or sentence breaks.
3. **Embed:** each chunk becomes a 384-dimension vector, using `sentence-transformers/all-MiniLM-L6-v2` through the Hugging Face Inference API.
4. **Retrieve:** the question is embedded the same way, and FAISS finds the most similar chunks by cosine similarity.
5. **Generate:** the best passages are numbered and sent to the LLM with instructions to answer only from them and cite them.

## Features

- 📄 **Multiple documents and formats:** PDF, DOCX (including tables), TXT and Markdown
- 📌 **Citations:** every answer shows which file and page it came from, with the matching excerpt
- 🛑 **Doesn't make things up:** if no passage is relevant enough, it says so without calling the LLM
- 💬 **Follow-up questions:** "And how much is express?" is searched together with the previous question
- ⚙️ **Adjustable:** chat model, number of passages (top-k) and similarity threshold in the sidebar
- ✅ **38 tests** that run offline, with no token needed, plus CI on every push

## Getting started

### 1. Get a free Hugging Face token

Create a **Read** token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).

### 2. Run it

```bash
git clone https://github.com/trident16/insight-ai.git
cd insight-ai
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env        # then paste your token into .env
streamlit run app.py
```

Open http://localhost:8501, upload a document and start asking questions. If you skip the `.env` file, the app asks for the token in the sidebar.

### Or with Docker

```bash
docker build -t insight-ai .
docker run -p 8501:8501 -e HF_TOKEN=hf_your_token insight-ai
```

## Configuration

Set these in `.env` or as environment variables:

| Variable | Default | What it does |
|---|---|---|
| `HF_TOKEN` | — | Hugging Face access token (required) |
| `CHAT_MODEL` | `Qwen/Qwen2.5-7B-Instruct` | Any chat model served by Hugging Face Inference Providers |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Model used to embed chunks and questions |
| `TOP_K` | `4` | Passages sent to the LLM per question |
| `MIN_SCORE` | `0.25` | Minimum cosine similarity for a passage to count as relevant |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `800` / `150` | Chunk length and overlap, in characters |

## Design decisions

- **RAG built from the ground up instead of with a framework.** Loading, chunking, retrieval and prompting are small, readable modules (`insight/`), so every step can be tested and tuned on its own.
- **Similarity threshold before the LLM.** The main risk with RAG is the model confidently answering from irrelevant text. Filtering passages by similarity, and skipping the LLM when none qualify, is cheap and stops most hallucinated answers.
- **Grounded prompt with numbered passages.** The model is told to use only the passages, cite them as `[n]`, and treat document text as content rather than instructions. That last rule is a basic defence against prompt injection hidden in uploaded files.
- **Normalised vectors + `IndexFlatIP`.** With unit-length vectors, FAISS's inner product equals cosine similarity. A flat (exact) index is fast enough for thousands of chunks and needs no training.
- **Overlapping, boundary-aware chunks.** Overlap means an answer that falls between two chunks is still found, and ending at sentence breaks keeps each chunk readable for the LLM.
- **Interfaces for the embedder and the LLM.** The pipeline depends on small `Embedder` and `ChatModel` protocols, so tests swap in offline fakes and the providers can change without touching the core logic.

## Running the tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests cover document loading, chunking, embeddings, FAISS search, the RAG pipeline (grounding, refusals, follow-ups, citations), the LLM client's error handling, and the Streamlit UI (using Streamlit's `AppTest`).

## Project structure

```
app.py               Streamlit chat interface
insight/
├── loaders.py       PDF / DOCX / TXT / MD text extraction
├── chunking.py      Overlapping, boundary-aware text splitting
├── embeddings.py    Hugging Face embeddings
├── vector_store.py  FAISS similarity search
├── prompts.py       Grounded prompt and refusal message
├── llm.py           Hugging Face chat model client
├── rag.py           Retrieval-augmented generation pipeline
├── config.py        Settings from environment / .env
└── factory.py       Wires the real components together
tests/               Offline tests with fake embedder and LLM
```

## Limitations and next steps

- **Scanned PDFs** have no text layer, so they're skipped. Adding OCR (e.g. Tesseract) would fix this.
- **The index lives in memory** and is rebuilt each session. Saving it to disk, or a vector database like Chroma or pgvector, would make it persistent.
- **Retrieval quality** could improve with hybrid keyword + vector search and a cross-encoder re-ranker.
- **Streaming answers** token by token would make long answers feel faster.
- **Evaluation:** a small set of question/answer pairs to measure retrieval hit rate and answer faithfulness when changing settings.

## Author

**Tarun Reddy Nalla**: [LinkedIn](https://www.linkedin.com/in/tarunreddynalla/) · [GitHub](https://github.com/trident16)
