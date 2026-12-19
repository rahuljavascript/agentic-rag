# Agentic RAG

An **Adaptive / Self-Reflective Agentic RAG** pipeline built with **LangGraph**, **LangChain**, **Chroma**, **Google Gemini**, and **Tavily Web Search**.

The graph routes incoming questions between a local vectorstore and web search, grades retrieved documents for relevance, falls back to Tavily search when needed, and verifies each generated answer for hallucinations and usefulness before returning it.

## Workflow Graph

![Agentic RAG Workflow](graph.png)

*Generated automatically by `app.get_graph().draw_mermaid_png(output_file_path="graph.png")` in [`graph/graph.py`](graph/graph.py).*

### How it works

1. **Route Question (`route_question`)** — Classifies the user query via `question_router`:
   - `vectorstore` → goes to `retrieve` (for questions about agents, prompt engineering, or adversarial attacks)
   - `websearch` → jumps straight to `websearch` for everything else
2. **Retrieve (`retrieve`)** — Fetches relevant chunks from the persisted Chroma vectorstore (`./.chroma`, collection `rag-chroma`).
3. **Grade Documents (`grade_documents`)** — Evaluates each retrieved chunk with `retrieval_grader`:
   - Relevant chunks are kept; if any chunk is irrelevant, `web_search` is flagged `True`.
4. **Conditional Branch (`decide_to_generate`)** — Sends the state to `websearch` (Tavily) if flagged, otherwise directly to `generate`.
5. **Web Search (`websearch`)** — Runs Tavily (`max_results=3`), wraps the results into a LangChain `Document`, appends it to `documents`, and proceeds to `generate`.
6. **Generate (`generate`)** — Answers the question concisely using `generation_chain` (`gemini-helium` with automatic fallback to `gemini-3.8-flash`).
7. **Self-Check (`grade_generation_grounded_in_documents_and_question`)**:
   - **Hallucination check** (`hallucination_grader`): if `not supported`, loops back to `generate`.
   - **Answer check** (`answer_grader`): if `not useful`, falls back to `websearch`; if `useful`, ends the graph (`__end__`).

## Project Structure

```text
agentic-rag/
├── graph.png                       # Rendered LangGraph workflow diagram
├── ingestion.py                    # Web loader, chunker, and resumable Chroma indexer
├── main.py                         # Entry point invoking the compiled graph
├── pyproject.toml                  # Project metadata and dependencies
├── uv.lock                         # Locked dependency versions
└── graph/
    ├── consts.py                   # Node name constants
    ├── graph.py                    # LangGraph workflow definition and diagram export
    ├── state.py                    # Shared GraphState TypedDict
    ├── chains/
    │   ├── answer_grader.py        # Checks if generation addresses the question
    │   ├── generation.py           # RAG generation chain (with fallback LLM)
    │   ├── hallucination_grader.py # Checks if generation is grounded in documents
    │   ├── retrieval_grader.py     # Binary relevance grader for retrieved chunks
    │   ├── router.py               # Routes queries to vectorstore vs. websearch
    │   └── tests/
    │       └── test_chains.py      # Pytest suite for chains
    └── nodes/
        ├── __init__.py
        ├── generation.py           # Generate node
        ├── grade_documents.py      # Document grading node
        ├── retrieve.py             # Vectorstore retrieval node
        └── web_search.py           # Tavily web search node
```

## Tech Stack

- **Python**: `>=3.13` (managed with [`uv`](https://docs.astral.sh/uv/))
- **Orchestration**: `langgraph`, `langchain`
- **LLM & Embeddings**: `langchain-google-genai`
  - Chat / Grading / Routing: `gemini-helium` (generation fallback: `gemini-3.8-flash`)
  - Embeddings: `gemini-embedding-2-preview`
- **Vector Store**: `langchain-chroma` (persisted locally in `./.chroma`)
- **Document Loading & Splitting**: `langchain-unstructured`, `unstructured`, `langchain-text-splitters`, `tiktoken`
- **Web Search**: `langchain-tavily`
- **Testing**: `pytest`

## Indexed Knowledge Base

[`ingestion.py`](ingestion.py) loads, chunks (`chunk_size=250`, `chunk_overlap=0`), and indexes three Lilian Weng blog posts into `./.chroma`:

- [LLM Powered Autonomous Agents](https://lilianweng.github.io/posts/2023-06-23-agent/)
- [Prompt Engineering](https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/)
- [Adversarial Attacks on LLMs](https://lilianweng.github.io/posts/2023-10-25-adv-attack-llm/)

Ingestion runs only when executed directly (`if __name__ == "__main__":`), uses deterministic IDs (`doc-0`, `doc-1`, ...) so re-runs skip already-indexed chunks, and batches embedding requests (`batch_size=80`, `sleep_seconds=65`, retry on `429`) to respect the Gemini API free-tier limit (100 embed requests/min).

## Setup

### 1. Install dependencies

```zsh
uv sync
```

### 2. Configure environment variables

Create a `.env` file in the project root:

```env
GOOGLE_API_KEY=your_google_api_key
TAVILY_API_KEY=your_tavily_api_key

# Optional (for LangSmith tracing)
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your_langsmith_api_key
LANGSMITH_PROJECT=agentic-rag
```

### 3. Ingest documents into Chroma

Run once to build the local `./.chroma` vectorstore (takes a few minutes due to free-tier rate-limit pauses):

```zsh
uv run ingestion.py
```

*(If you change the source URLs or `chunk_size`, delete `./.chroma` before re-running so deterministic IDs rebuild cleanly.)*

## Usage

Run the Agentic RAG graph:

```zsh
uv run main.py
```

`main.py` invokes `app.invoke(input={"question": "what is agent memory?"})`, prints the generated answer (`output["generation"]`), and updates `graph.png` on import.

## Running Tests

```zsh
uv run pytest . -s -v
```

Run a single test:

```zsh
uv run pytest graph/chains/tests/test_chains.py::test_generation_chain -s -v
```

> **Note:** Running `pytest` directly requires activating `.venv` first (`source .venv/bin/activate`). The tests call live Gemini APIs (and use the indexed `./.chroma` store).

## Notes & Troubleshooting

- **`429 RESOURCE_EXHAUSTED` during ingestion:** Handled automatically by batching (`batch_size=80`) with a `65s` pause and retries in `ingestion.py`.
- **`503 UNAVAILABLE` from Gemini:** `generation.py` sets `max_retries=2, timeout=30` and falls back to `gemini-3.8-flash`.
- **Debugging on Python 3.13:** If `debugpy` raises an `AssertionError` while importing spaCy's Cython modules (`multitask.pyx`), run scripts via `uv run ...` or set `PYDEVD_USE_SYS_MONITORING=0` in `.vscode/launch.json`.
- **Inspecting stored chunks:**
  ```zsh
  uv run python -c "
  from ingestion import vectorstore
  print('Total chunks:', vectorstore._collection.count())
  "
  ```
