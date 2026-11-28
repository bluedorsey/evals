# Local RAG Evaluation Lab

A small, local-first playground for retrieving useful context from session transcripts and exploring retrieval-augmented generation (RAG) with a locally served language model.

> **At a glance:** eight WebVTT transcripts → chunking → MiniLM embeddings → a persistent Chroma store → top-5 context retrieval.

## What’s inside

- **Transcript retrieval** powered by LangChain, Chroma, and `sentence-transformers/all-MiniLM-L6-v2`.
- **Local LLM example** configured for Phi-3.5 Mini through Ollama.
- **Evaluation metric definitions** for contextual precision and contextual recall.

## How retrieval works

```text
data/*.vtt
    ↓ remove caption timestamps and blank lines
one document per session (session metadata retained)
    ↓ split into 1,000-character chunks with 150-character overlap
MiniLM embeddings
    ↓
Chroma database in chroma_store_minilm/
    ↓ similarity search (top 5)
retrieved transcript passages
```

The first retrieval run creates the local vector store. Later runs reuse it. The embedding model is downloaded on first use and cached by Hugging Face.

## Quick start

### 1. Requirements

- Python 3.12 or newer
- Internet access on first run to install dependencies and download the embedding model

### 2. Install dependencies

From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On macOS or Linux, activate the environment with:

```bash
source .venv/bin/activate
```

### 3. Run retrieval

```bash
python src/retreiver.py
```

The example searches for “what is regression testing?” and prints up to five matching passages with their session numbers. The source file is currently named `retreiver.py`.

To try a different query in your own Python code:

```python
from src.retreiver import build_retriever

retriever = build_retriever()
results = retriever.invoke("How do you evaluate a language model?")

for result in results:
    print(f"[Session {result.metadata['session']}] {result.page_content}")
```

## Optional: run the local language model

The retrieval example works independently of Ollama. To run the separate Phi-3.5 Mini example:

1. Install [Ollama](https://ollama.com/) and make sure its service is running.
2. Obtain the `Phi-3.5-mini-instruct-Q4_K_M.gguf` model file and place it in the repository root beside `Modelfile`. Model weights are intentionally excluded from Git.
3. Create the Ollama model:

   ```bash
   ollama create phi35-local -f Modelfile
   ```

4. Run the example:

   ```bash
   python src/llmservice.py
   ```

The LLM helper uses a 4,096-token context, deterministic temperature (`0.0`), and a 512-token generation limit by default.

## Evaluation metrics

The definitions in [`formula.md`](formula.md) are:

- **Contextual precision** = relevant retrieved chunks / total retrieved chunks
- **Contextual recall** = relevant retrieved chunks / total relevant chunks available

`golden/retriever_goldens.json` is currently empty, so this repository does not yet include populated relevance labels or an automated evaluation runner.

## Project layout

| Path | Purpose |
| --- | --- |
| `data/` | Eight session transcripts in WebVTT format |
| `src/retreiver.py` | Transcript loading, chunking, vector-store creation, and retrieval |
| `src/llmservice.py` | Ollama-backed Phi-3.5 Mini example |
| `Modelfile` | Ollama model template and stop sequences |
| `formula.md` | Contextual precision and recall definitions |
| `golden/retriever_goldens.json` | Placeholder for retrieval evaluation examples |
| `chroma_store_minilm/` | Generated local vector database (not tracked by Git) |

## Notes

- Transcript files are read from `data/`; session numbers are extracted from their filenames.
- The generated Chroma database, local environment, `.env`, and `*.gguf` model files are excluded from Git.
- Rebuild the vector store after changing the transcripts so its embeddings reflect the updated data.
