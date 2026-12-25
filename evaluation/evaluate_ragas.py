"""RAGAS evaluation harness for DocuChat Pro (Faithfulness, Answer Relevancy, Context Precision, Context Recall)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

# Ensure project root is importable when executed directly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets import Dataset
from langchain_core.embeddings import Embeddings
from langchain_openai import ChatOpenAI
from ragas import evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    Faithfulness,
)

from backend.config import get_settings
from backend.embeddings import BGEEmbedder
from backend.rag_pipeline import DocuChatPipeline


class LocalBGELangChainEmbeddings(Embeddings):
    """Adapter exposing DocuChat Pro's BGEEmbedder to RAGAS via LangChain's Embeddings interface."""

    def __init__(self, embedder: BGEEmbedder) -> None:
        self.embedder = embedder

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self.embedder.embed_documents(texts)

    def embed_query(self, text: str) -> List[float]:
        return self.embedder.embed_query(text)


def load_eval_dataset(dataset_path: Path) -> List[Dict[str, Any]]:
    if not dataset_path.exists():
        raise FileNotFoundError(f"Evaluation dataset not found at: {dataset_path}")
    with dataset_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list) or not data:
        raise ValueError("Evaluation dataset must be a non-empty JSON list of QA objects.")
    return data


def run_ragas_evaluation(dataset_path: Path, output_path: Path) -> Dict[str, Any]:
    settings = get_settings()
    if not settings.is_llm_configured:
        raise RuntimeError(
            "OPENAI_API_KEY must be configured in `.env` before running RAGAS evaluation."
        )

    pipeline = DocuChatPipeline(settings=settings)
    if pipeline.vector_store.count() == 0:
        raise RuntimeError(
            "ChromaDB index is empty. Please ingest the corresponding PDF documents first "
            "via the Streamlit UI or pipeline.ingest_pdf()."
        )

    raw_items = load_eval_dataset(dataset_path)

    questions: List[str] = []
    answers: List[str] = []
    contexts: List[List[str]] = []
    ground_truths: List[str] = []

    for item in raw_items:
        q = item["question"]
        gt = item["ground_truth"]
        rag_resp = pipeline.answer_question(question=q)

        questions.append(q)
        answers.append(rag_resp.answer)
        retrieved_texts = [c.text for c in rag_resp.retrieved_chunks] or ["No context retrieved."]
        contexts.append(retrieved_texts)
        ground_truths.append(gt)

    hf_dataset = Dataset.from_dict(
        {
            "question": questions,
            "answer": answers,
            "contexts": contexts,
            "ground_truth": ground_truths,
        }
    )

    judge_llm = LangchainLLMWrapper(
        ChatOpenAI(
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
            model=settings.llm_model,
            temperature=0.0,
        )
    )
    judge_embeddings = LangchainEmbeddingsWrapper(
        LocalBGELangChainEmbeddings(pipeline.embedder)
    )

    metrics = [
        Faithfulness(llm=judge_llm),
        AnswerRelevancy(llm=judge_llm, embeddings=judge_embeddings),
        ContextPrecision(llm=judge_llm),
        ContextRecall(llm=judge_llm),
    ]

    result = evaluate(dataset=hf_dataset, metrics=metrics)
    scores_df = result.to_pandas()

    summary: Dict[str, Any] = {
        "aggregate_scores": {
            col: round(float(scores_df[col].mean()), 4)
            for col in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
            if col in scores_df.columns
        },
        "per_question": scores_df.to_dict(orient="records"),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RAGAS evaluation for DocuChat Pro.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("evaluation/sample_dataset.json"),
        help="Path to JSON evaluation dataset.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("evaluation/ragas_results.json"),
        help="Path to save JSON evaluation report.",
    )
    args = parser.parse_args()

    summary = run_ragas_evaluation(dataset_path=args.dataset, output_path=args.output)
    print(json.dumps(summary["aggregate_scores"], indent=2))
    print(f"\nDetailed report written to {args.output}")


if __name__ == "__main__":
    main()
