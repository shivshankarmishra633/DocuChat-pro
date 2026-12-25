# RAGAS Evaluation Guide — DocuChat Pro

DocuChat Pro includes an automated RAG evaluation module (`evaluation/evaluate_ragas.py`) built on **RAGAS** to measure four core RAG metrics:

1. **Faithfulness**: Measures whether every claim in the generated answer is supported by the retrieved PDF chunks (detects hallucinations).
2. **Answer Relevancy**: Measures how directly and completely the generated answer addresses the user's question.
3. **Context Precision**: Measures whether relevant PDF chunks appear near the top of the reranked context list.
4. **Context Recall**: Measures whether all information required to produce the ground-truth answer was successfully retrieved.

---

## 1. Prerequisites & Configuration

1. Configure your OpenAI-compatible LLM judge credentials in `.env`:
   ```env
   OPENAI_API_KEY=your_api_key_here
   OPENAI_BASE_URL=https://api.openai.com/v1
   LLM_MODEL=gpt-4o-mini
   ```
   *(Note: RAGAS uses `ChatOpenAI` as the LLM judge and reuses DocuChat Pro's local `BAAI/bge-small-en-v1.5` embedder for Answer Relevancy so no separate embedding API is required.)*

2. Ingest the PDFs referenced by your evaluation dataset into DocuChat Pro (via the Streamlit UI or `DocuChatPipeline.ingest_pdf()`).

---

## 2. Dataset Format (`evaluation/sample_dataset.json`)

Each entry in the JSON array requires `question` and `ground_truth`:

```json
[
  {
    "question": "What are the core architectural stages of the DocuChat Pro retrieval pipeline?",
    "ground_truth": "The retrieval pipeline combines BM25 keyword search and dense semantic search using BAAI/bge-small-en-v1.5 embeddings in ChromaDB, merges results via Reciprocal Rank Fusion (RRF), and reranks top candidates using cross-encoder/ms-marco-MiniLM-L-6-v2.",
    "expected_source": "sample_architecture_guide.pdf",
    "expected_page": 1
  }
]
```

---

## 3. Running the Evaluation Script

```bash
python evaluation/evaluate_ragas.py \
  --dataset evaluation/sample_dataset.json \
  --output evaluation/ragas_results.json
```

---

## 4. Example Output Format

```json
{
  "faithfulness": 0.9667,
  "answer_relevancy": 0.9312,
  "context_precision": 0.9167,
  "context_recall": 0.9500
}
```
