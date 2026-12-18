"""Reproducible evaluation pipeline comparing Traditional RAG vs Proposed Agentic RAG."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import pandas as pd

# Ensure project root is on sys.path when invoked as a script
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import get_config
from src.models.schemas import StudentProfile
from src.pipeline.agentic_rag import AgenticRAGPipeline
from src.pipeline.baseline_rag import BaselineRAGPipeline
from src.retrieval.vector_store import get_vector_store


def compute_redundancy_rate(answer_ids: List[str]) -> float:
    """Fraction of retrieved chunks sharing an already-seen answer_id."""
    if not answer_ids:
        return 0.0
    unique_count = len(set(answer_ids))
    return round(1.0 - (unique_count / len(answer_ids)), 4)


def run_offline_retrieval_benchmark(df: pd.DataFrame, results_dir: Path) -> pd.DataFrame:
    """Evaluate raw Top-K retrieval vs diversity-aware retrieval without LLM calls."""
    vs = get_vector_store()
    rows: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        q = str(row["question"])
        raw_hits = vs.search_raw(q, top_k=10)
        div_hits, scanned = vs.search_diverse([q], per_query_k=15, max_final=10)

        raw_ans = [p.answer_id for p in raw_hits if p.answer_id]
        div_ans = [p.answer_id for p in div_hits if p.answer_id]
        raw_urls = len({p.source_url for p in raw_hits if p.source_url})
        div_urls = len({p.source_url for p in div_hits if p.source_url})

        rows.append(
            {
                "question_id": row["question_id"],
                "category": row["category"],
                "raw_top10_count": len(raw_hits),
                "raw_unique_answers": len(set(raw_ans)),
                "raw_redundancy_rate": compute_redundancy_rate(raw_ans),
                "raw_unique_urls": raw_urls,
                "raw_mean_similarity": round(
                    sum(p.similarity_score for p in raw_hits) / max(len(raw_hits), 1), 4
                ),
                "diverse_count": len(div_hits),
                "diverse_unique_answers": len(set(div_ans)),
                "diverse_redundancy_rate": compute_redundancy_rate(div_ans),
                "diverse_unique_urls": div_urls,
                "diverse_mean_similarity": round(
                    sum(p.similarity_score for p in div_hits) / max(len(div_hits), 1), 4
                ),
            }
        )
    out_df = pd.DataFrame(rows)
    out_df.to_csv(results_dir / "retrieval_comparison.csv", index=False)
    return out_df


def generate_retrieval_charts(ret_df: pd.DataFrame, results_dir: Path) -> None:
    """Create publication-ready matplotlib charts for retrieval diversity."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = range(len(ret_df))
    width = 0.38
    ax.bar(
        [i - width / 2 for i in x],
        ret_df["raw_redundancy_rate"] * 100,
        width=width,
        label="Traditional Top-10 Retrieval",
        color="#64748b",
    )
    ax.bar(
        [i + width / 2 for i in x],
        ret_df["diverse_redundancy_rate"] * 100,
        width=width,
        label="Agentic Diversity-Aware Retrieval",
        color="#14b8a6",
    )
    ax.set_xticks(list(x))
    ax.set_xticklabels(ret_df["question_id"])
    ax.set_ylabel("Answer-Level Redundancy (%)")
    ax.set_title("Retrieval Redundancy: Traditional Top-K vs Diversity-Aware")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(results_dir / "retrieval_redundancy_chart.png", dpi=200)
    plt.close(fig)


def run_full_end_to_end_evaluation(
    df: pd.DataFrame, results_dir: Path, limit: int | None = None
) -> pd.DataFrame:
    """Run both Baseline RAG and Agentic RAG end-to-end (requires GEMINI_API_KEY)."""
    config = get_config()
    if not config.has_valid_api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not configured in .env. Run with --retrieval-only or configure .env."
        )

    agentic = AgenticRAGPipeline(config=config)
    baseline = BaselineRAGPipeline(config=config)

    subset = df.head(limit) if limit else df
    rows: List[Dict[str, Any]] = []
    detailed_records: List[Dict[str, Any]] = []

    for _, row in subset.iterrows():
        qid = str(row["question_id"])
        q = str(row["question"])
        profile_dict = json.loads(str(row["student_profile_json"]) or "{}")
        profile = StudentProfile(**profile_dict)

        base_res = baseline.run(q, student_profile=profile)
        ag_res = agentic.run(q, student_profile=profile)

        ver = ag_res.verification_output
        supported_n = len(ver.verified_claims) if ver else 0
        uncertain_n = len(ver.uncertain_claims) if ver else 0
        rejected_n = len(ver.rejected_claims) if ver else 0
        total_claims = supported_n + uncertain_n + rejected_n

        rows.append(
            {
                "question_id": qid,
                "category": row["category"],
                "answerability": row["answerability"],
                "baseline_latency_s": base_res.latency_seconds,
                "baseline_llm_calls": base_res.llm_calls,
                "baseline_tokens": base_res.input_tokens + base_res.output_tokens,
                "baseline_urls_count": len(base_res.cited_urls),
                "agentic_latency_s": ag_res.trace.total_latency_seconds,
                "agentic_llm_calls": ag_res.trace.total_llm_calls,
                "agentic_tokens": ag_res.trace.total_input_tokens + ag_res.trace.total_output_tokens,
                "agentic_retries": ag_res.trace.retry_count,
                "agentic_supported_claims": supported_n,
                "agentic_uncertain_claims": uncertain_n,
                "agentic_rejected_claims": rejected_n,
                "agentic_evidence_precision": round(supported_n / max(total_claims, 1), 4),
                "agentic_evidence_sufficient": ver.evidence_sufficient if ver else False,
                "agentic_cited_urls": len(ag_res.guidance_output.cited_urls) if ag_res.guidance_output else 0,
            }
        )
        detailed_records.append(
            {
                "question_id": qid,
                "question": q,
                "baseline": base_res.model_dump(),
                "agentic": ag_res.model_dump(),
            }
        )

    out_df = pd.DataFrame(rows)
    out_df.to_csv(results_dir / "end_to_end_comparison.csv", index=False)
    with open(results_dir / "end_to_end_detailed.json", "w", encoding="utf-8") as f:
        json.dump(detailed_records, f, indent=2, default=str)

    return out_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Traditional RAG vs Agentic RAG.")
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Run offline retrieval benchmark only (no Gemini API calls).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on number of test questions for end-to-end LLM evaluation.",
    )
    args = parser.parse_args()

    results_dir = ROOT_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ROOT_DIR / "evaluation" / "test_questions.csv")

    print(f"Loaded {len(df)} evaluation questions.")
    ret_df = run_offline_retrieval_benchmark(df, results_dir)
    generate_retrieval_charts(ret_df, results_dir)
    print(
        "Offline Retrieval Benchmark Summary:\n"
        f"  Mean Raw Top-10 Redundancy:     {ret_df['raw_redundancy_rate'].mean() * 100:.2f}%\n"
        f"  Mean Diverse Top-10 Redundancy: {ret_df['diverse_redundancy_rate'].mean() * 100:.2f}%\n"
        f"  Mean Raw Unique URLs:           {ret_df['raw_unique_urls'].mean():.2f}\n"
        f"  Mean Diverse Unique URLs:       {ret_df['diverse_unique_urls'].mean():.2f}"
    )

    if not args.retrieval_only:
        config = get_config()
        if not config.has_valid_api_key:
            print(
                "\n[SKIPPED] End-to-end LLM evaluation skipped because GEMINI_API_KEY is not set in .env."
            )
            return
        e2e_df = run_full_end_to_end_evaluation(df, results_dir, limit=args.limit)
        print("\nEnd-to-End Comparison Summary:")
        print(e2e_df.describe(include="all").to_string())


if __name__ == "__main__":
    main()
