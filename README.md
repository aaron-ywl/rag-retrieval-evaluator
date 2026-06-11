# RAG Retrieval Evaluator

An automated evaluation system for measuring RAG knowledge base retrieval accuracy in customer service scenarios.

## Features

- **Dual retrieval backends**: ChromaDB (vector + BM25 fusion + reranker) and HTTP-based remote retrieval
- **Hybrid hit judgment**: Semantic similarity + keypoint coverage + number consistency, adaptively weighted
- **Comprehensive metrics**: Top1 Exact Hit, Expected Hit@3, MRR, Avg Final Score, error breakdown
- **Pluggable architecture**: Retriever abstraction decouples evaluation logic from retrieval implementation
- **Hard negative testing**: Built-in adversarial documents to test retrieval discrimination
- **Dual evaluation modes**: No-LLM (embedding cosine, fast/cheap) and LLM (Qwen3.5-Plus, nuanced)
- **Web UI + CLI**: FastAPI-powered interactive evaluation interface and command-line runner

## Screenshots

### No-LLM Evaluation (fast, embedding-based)

![No-LLM evaluation screenshot](docs/screenshot_no_llm.png)

### LLM Evaluation (Qwen3.5-Plus semantic judgment)

![LLM evaluation screenshot](docs/screenshot_llm.png)

## Architecture

```
User Question → Retriever (Chroma/HTTP) → Retrieved Docs
                                                    ↓
Expected Answer → Judge (semantic + keypoint + number) → Hit/Miss → CSV + Markdown Reports
```

### Retrieval Pipeline (Chroma mode)

```
Query → Embedding (Qwen3-Embedding-8B, 1024d)
      → ChromaDB ANN recall (top-10 candidates)
      → Dual-path fusion (vector × α + BM25 × (1-α))
      → Reranker (Qwen3-Reranker-8B Cross-Encoder)
      → Top-K results
```

### Judgment Formula

```
Scenario                          | Semantic | Keypoint | Number
----------------------------------|----------|----------|-------
Has keypoints + numbers           | 0.30     | 0.55     | 0.15
Keypoints only                    | 0.30     | 0.70     | —
Numbers only                      | 0.70     | —        | 0.30
Neither                           | 1.00     | —        | —

hit = final_score >= 0.75 AND keypoint_coverage >= 0.6
```

Three judgment dimensions:

1. **Semantic Similarity** — Embedding cosine (no-LLM) or Qwen3.5-Plus (LLM) comparing retrieved content against the expected answer
2. **Keypoint Coverage** — Two-step verification: first confirms keypoints exist in the expected answer (strict phrase matching with aliases), then checks if those verified keypoints appear in retrieved content (fuzzy alias + substring matching)
3. **Number Consistency** — Regex extraction of days, amounts, ratios, months; cross-checks between expected answer and retrieved content

## Project Structure

```
├── app.py                          # FastAPI web service + interactive UI
├── data/
│   ├── golden_qa.json              # 15 annotated QA pairs with must_include keypoints
│   └── embedding_cache.json        # Persisted embedding cache (SHA256-based)
├── docs/
│   └── kb_docs_pretty.json         # 18 knowledge base documents (15 target + 3 hard negatives)
├── retrievers/                     # Pluggable retrieval layer
│   ├── base.py                     # Abstract interface
│   ├── chroma_retriever.py         # ChromaDB + BM25 fusion + Cross-Encoder reranker
│   ├── http_retriever.py           # External HTTP retrieval service client
│   ├── bm25.py                     # Pure-Python BM25 scorer with CJK 2-gram tokenizer
│   └── cache.py                    # Thread-safe file-backed LRU embedding cache
├── evaluator/                      # Judgment and metrics engine
│   ├── judge.py                    # Hybrid hit judgment engine
│   └── metrics.py                  # Metrics computation + 4 report formatters
├── scripts/
│   ├── build_index.py              # ChromaDB index builder with semantic chunking
│   └── run_eval.py                 # Main evaluation CLI runner
└── reports/                        # Generated evaluation reports
```

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure API keys

Edit `.env`:

```env
OPENAI_API_KEY=your_key
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_MODEL=Qwen3.5-Plus
EMBEDDING_MODEL=Qwen3-Embedding-8B
RERANK_MODEL=Qwen3-Reranker-8B
```

### 3. Build the ChromaDB index

```bash
python scripts/build_index.py
```

Override the knowledge base file or disable chunking:

```bash
python scripts/build_index.py --kb docs/kb_docs_pretty.json --no-chunk
```

### 4. Run evaluation

**Chroma mode** (local vector search + reranker):

```bash
# No-LLM: fast, embedding-based semantic scoring
python scripts/run_eval.py --retriever chroma --no-llm

# LLM: Qwen3.5-Plus semantic judgment
python scripts/run_eval.py --retriever chroma

# With fusion weight tuning and query rewriting
python scripts/run_eval.py --retriever chroma --fusion-alpha 0.7 --rewrite
```

**Web UI** (interactive evaluation):

```bash
python app.py --port 9001
```

Open http://localhost:9001 to access the evaluation dashboard.

**HTTP mode** (external retrieval service):

```bash
# Start the local retrieval API first
python app.py --port 9001 &

# Run evaluation against it
python scripts/run_eval.py --retriever http --endpoint http://localhost:9001/retrieve
```

### 5. Reports

After evaluation, reports are generated under `reports/`:

| File | Description |
|------|-------------|
| `eval_summary.md` | Overview with all metrics, per-sample details, improvement suggestions |
| `eval_result.csv` | Machine-readable detailed results |
| `error_analysis.md` | Breakdown by error type (rank_mismatch, content_mismatch, both_mismatch) |
| `hard_negative_analysis.md` | Interference document recall analysis |

## Retrieval API

Start the FastAPI service:

```bash
python app.py --port 9001
```

**Endpoint**:

```
POST /retrieve
Content-Type: application/json

Request:
{
  "query": "How do I request a refund?",
  "top_k": 3
}

Response:
{
  "results": [
    {
      "id": "refund_apply_process",
      "kb_id": "KB001",
      "title": "Refund Application Process",
      "category": "After-Sales Refund",
      "content": "Users requesting a refund should...",
      "score": 0.95
    }
  ]
}
```

Additional endpoints:

| Endpoint | Description |
|----------|-------------|
| `POST /evaluate/no-llm` | Single evaluation with embedding-based scoring |
| `POST /evaluate/llm` | Single evaluation with LLM semantic judgment |
| `POST /evaluate/http` | Single evaluation via external HTTP retriever |
| `GET /health` | Health check |

## Metrics

| Metric | Description |
|--------|-------------|
| **Top1 Exact Hit** | Percentage where expected_doc_id ranks #1 |
| **Expected Hit@3** | Percentage where expected_doc_id appears in top 3 |
| **Avg Rank of Expected** | Mean rank of expected document (lower is better) |
| **MRR** | Mean Reciprocal Rank of first hit |
| **Avg Final Score** | Mean composite score across all samples |
| **Avg Keypoint Coverage** | Mean proportion of must_include keypoints found |
| **Hard Negative Recall** | Count of interference documents incorrectly recalled |

## Extending

### Add a custom retrieval backend

Implement `BaseRetriever`:

```python
from retrievers.base import BaseRetriever

class ElasticRetriever(BaseRetriever):
    def retrieve(self, query: str, top_k: int = 3) -> list[dict]:
        # Your retrieval logic here
        ...
```

### Customize judgment

Adjust weights or add new dimensions in `evaluator/judge.py`. The adaptive weighting system handles scenarios where keypoints or numbers are absent from the expected answer.

## Tech Stack

- **LLM**: Qwen3.5-Plus (OpenAI-compatible API)
- **Embedding**: Qwen3-Embedding-8B (1024-dim)
- **Reranker**: Qwen3-Reranker-8B (Cross-Encoder)
- **Vector DB**: ChromaDB (persistent, cosine similarity)
- **Framework**: FastAPI + Pydantic
- **Logging**: structlog

## Design Rationale

1. **Pluggable retrieval**: The `BaseRetriever` abstraction decouples judgment from how documents are retrieved, allowing seamless switching between local vector search and remote services
2. **Multi-dimensional judgment**: Three independent dimensions (semantic, keypoint, number) weighted adaptively catch edge cases like "semantically similar text with different business facts"
3. **Hard negative testing**: 3 deliberately similar-but-different documents verify the retrieval system distinguishes related topics (e.g., "general returns" vs. "refund process")
4. **Production-ready**: CLI runner, FastAPI web service with interactive UI, CSV + Markdown reporting, embedding cache, structured logging
