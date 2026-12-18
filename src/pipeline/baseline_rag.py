"""Traditional RAG Baseline: Query Embedding -> Top-K ChromaDB -> LLM Generation."""

from __future__ import annotations

import json
import time
from typing import Optional

from src.config import AppConfig, get_config
from src.models.schemas import BaselineRAGResponse, StudentProfile
from src.retrieval.vector_store import VectorStoreService, get_vector_store
from src.utils.llm_client import GeminiClient

BASELINE_SYSTEM_PROMPT = """You are a graduate admission assistant answering questions about the University of Toronto using ONLY the retrieved context passages provided below.
Cite the source URLs for facts you use. If the passages do not contain enough information to answer, state clearly what is missing. Do not invent requirements."""


class BaselineRAGPipeline:
    """Single-shot Traditional RAG baseline (no agentic planning, verification, or re-retrieval)."""

    def __init__(
        self,
        config: Optional[AppConfig] = None,
        llm_client: Optional[GeminiClient] = None,
        vector_store: Optional[VectorStoreService] = None,
        top_k: int = 8,
    ) -> None:
        self.config = config or get_config()
        self.llm = llm_client or GeminiClient(self.config)
        self.vector_store = vector_store or get_vector_store()
        self.top_k = top_k

    def run(
        self,
        user_query: str,
        student_profile: Optional[StudentProfile] = None,
    ) -> BaselineRAGResponse:
        start = time.perf_counter()
        errors = []
        passages = self.vector_store.search_raw(user_query.strip(), top_k=self.top_k)
        cited_urls = list(dict.fromkeys(p.source_url for p in passages if p.source_url))

        context_blocks = [
            f"[{idx}] URL: {p.source_url} | Distance: {p.distance}\n{p.document_text}"
            for idx, p in enumerate(passages, start=1)
        ]
        profile_str = (
            json.dumps(student_profile.to_summary_dict(), indent=2)
            if student_profile and student_profile.to_summary_dict()
            else "None provided"
        )
        user_prompt = (
            f"Student Question:\n{user_query.strip()}\n\n"
            f"Student Profile:\n{profile_str}\n\n"
            f"Retrieved Context ({len(passages)} chunks):\n"
            + "\n\n".join(context_blocks)
        )

        answer_text = ""
        llm_calls = 0
        in_tok = 0
        out_tok = 0
        try:
            res = self.llm.generate_text(
                system_prompt=BASELINE_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                temperature=0.2,
            )
            answer_text = res.raw_text
            llm_calls = res.calls_made
            in_tok = res.input_tokens
            out_tok = res.output_tokens
        except Exception as exc:
            errors.append(str(exc))
            answer_text = f"Baseline RAG error: {exc}"

        latency = round(time.perf_counter() - start, 4)
        return BaselineRAGResponse(
            user_query=user_query.strip(),
            answer_text=answer_text,
            retrieved_passages=passages,
            cited_urls=cited_urls,
            latency_seconds=latency,
            llm_calls=llm_calls,
            input_tokens=in_tok,
            output_tokens=out_tok,
            errors=errors,
        )
