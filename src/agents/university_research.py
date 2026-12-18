"""Agent 2: University Research / Retrieval Agent."""

from __future__ import annotations

import json
import time
from typing import Dict, List, Optional, Sequence

from pydantic import BaseModel, Field

from src.models.schemas import (
    AgentTimingRecord,
    CandidateClaim,
    QueryPlan,
    ResearchOutput,
    RetrievedPassage,
)
from src.retrieval.vector_store import VectorStoreService, get_vector_store
from src.utils.llm_client import GeminiClient

UNIVERSITY_RESEARCH_SYSTEM_PROMPT = """You are Agent 2 (University Research / Retrieval Agent) in an Academic Admission Guidance system.

YOUR ROLE:
Given a student's QueryPlan and a set of retrieved passages from the University of Toronto knowledge base, extract structured CandidateClaim objects that may help answer the student's question.

STRICT PROVENANCE RULES:
1. Every candidate claim MUST be strictly grounded in one or more of the provided passages.
2. You MUST copy the exact `chunk_id`s and `source_url` from the passages you used. NEVER invent, modify, or guess URLs or chunk IDs.
3. Provide a short verbatim `supporting_excerpt` from the passage text.
4. Determine `target_program` from the passage text and URL context—do NOT blindly trust `program_types` or `page_types` metadata (which can be mislabeled).
5. Do NOT treat a passage as belonging to a specific graduate program merely because the URL contains the word "graduate".
6. Extract distinct, non-redundant candidate claims (ideally 4 to 10 claims covering the key facts found).
7. If a passage is vague (e.g., "visit our website for details"), you may still note what it says or skip it, but do NOT extrapolate specific requirements that are not written.

Return ONLY valid JSON matching the _ClaimExtractionResponse schema."""


class _ExtractedClaim(BaseModel):
    claim_text: str
    supporting_excerpt: str
    chunk_ids: List[str] = Field(default_factory=list)
    source_url: str
    target_program: str = "General / Unspecified"
    provenance_uncertainty: str = (
        "Derived from CPath dataset snapshot; not live-verified against current webpage."
    )


class _ClaimExtractionResponse(BaseModel):
    candidate_claims: List[_ExtractedClaim] = Field(default_factory=list)
    retrieval_notes: str = ""


class UniversityResearchAgent:
    """Searches ChromaDB with diversity-aware deduplication and extracts candidate claims."""

    def __init__(
        self,
        vector_store: Optional[VectorStoreService] = None,
        llm_client: Optional[GeminiClient] = None,
    ) -> None:
        self.vector_store = vector_store or get_vector_store()
        self.llm = llm_client or GeminiClient()

    def run(
        self,
        query_plan: QueryPlan,
        search_queries: Optional[Sequence[str]] = None,
        existing_passages: Optional[Sequence[RetrievedPassage]] = None,
        attempt: int = 1,
        per_query_k: int = 15,
        max_final_passages: int = 12,
    ) -> tuple[ResearchOutput, AgentTimingRecord]:
        start = time.perf_counter()
        queries = [q.strip() for q in (search_queries or query_plan.search_queries) if q.strip()]
        if not queries:
            queries = [query_plan.planning_reasoning_summary]

        new_passages, total_scanned = self.vector_store.search_diverse(
            queries=queries,
            per_query_k=per_query_k,
            max_final=max_final_passages,
            max_per_answer_id=2,
            max_per_source_url=3,
        )

        # Merge with prior passages on re-retrieval while preserving best distance & diversity
        merged_by_chunk: Dict[str, RetrievedPassage] = {}
        for p in existing_passages or []:
            merged_by_chunk[p.chunk_id] = p
        for p in new_passages:
            prev = merged_by_chunk.get(p.chunk_id)
            if prev is None or p.distance < prev.distance:
                merged_by_chunk[p.chunk_id] = p

        passages = sorted(merged_by_chunk.values(), key=lambda x: x.distance)[:16]
        unique_answers = len({p.answer_id for p in passages if p.answer_id})

        if not passages:
            duration = round(time.perf_counter() - start, 4)
            output = ResearchOutput(
                search_queries_used=queries,
                total_candidates_scanned=total_scanned,
                unique_answers_count=0,
                passages=[],
                candidate_claims=[],
                retrieval_notes="No passages were retrieved from ChromaDB for the given queries.",
            )
            timing = AgentTimingRecord(
                step_name="Agent 2: University Research",
                attempt=attempt,
                duration_seconds=duration,
                llm_calls=0,
                notes="0 passages retrieved",
            )
            return output, timing

        passage_map: Dict[str, RetrievedPassage] = {p.chunk_id: p for p in passages}
        passages_payload = [
            {
                "chunk_id": p.chunk_id,
                "answer_id": p.answer_id,
                "source_url": p.source_url,
                "distance": p.distance,
                "similarity_score": p.similarity_score,
                "text": p.document_text,
            }
            for p in passages
        ]

        user_prompt = (
            f"Query Plan Summary:\n"
            f"- Intent: {query_plan.user_intent}\n"
            f"- University: {query_plan.university}\n"
            f"- Program: {query_plan.program_name or 'Unspecified'}\n"
            f"- Degree Level: {query_plan.degree_level or 'Unspecified'}\n"
            f"- Information Needed: {json.dumps(query_plan.information_needed)}\n\n"
            f"Retrieved Passages ({len(passages)}):\n"
            f"{json.dumps(passages_payload, indent=2)}"
        )

        llm_result = self.llm.generate_structured(
            system_prompt=UNIVERSITY_RESEARCH_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_schema=_ClaimExtractionResponse,
            temperature=0.1,
        )
        extracted: _ClaimExtractionResponse = llm_result.parsed

        validated_claims: List[CandidateClaim] = []
        for idx, raw_claim in enumerate(extracted.candidate_claims, start=1):
            valid_chunks = [cid for cid in raw_claim.chunk_ids if cid in passage_map]
            if not valid_chunks:
                # Try matching by source_url if LLM omitted/mangled chunk_id
                valid_chunks = [
                    p.chunk_id for p in passages if p.source_url == raw_claim.source_url
                ][:1]
            if not valid_chunks:
                continue

            primary = passage_map[valid_chunks[0]]
            validated_claims.append(
                CandidateClaim(
                    claim_id=f"claim_{attempt}_{idx}",
                    claim_text=raw_claim.claim_text.strip(),
                    supporting_excerpt=raw_claim.supporting_excerpt.strip(),
                    chunk_ids=valid_chunks,
                    source_url=primary.source_url,
                    answer_id=primary.answer_id,
                    source_id=primary.source_id,
                    distance=primary.distance,
                    similarity_score=primary.similarity_score,
                    target_program=raw_claim.target_program,
                    provenance_uncertainty=raw_claim.provenance_uncertainty,
                )
            )

        duration = round(time.perf_counter() - start, 4)
        output = ResearchOutput(
            search_queries_used=queries,
            total_candidates_scanned=total_scanned,
            unique_answers_count=unique_answers,
            passages=passages,
            candidate_claims=validated_claims,
            retrieval_notes=extracted.retrieval_notes
            or f"Retrieved {len(passages)} diverse passages ({unique_answers} unique answers) from {total_scanned} raw candidates.",
        )
        timing = AgentTimingRecord(
            step_name="Agent 2: University Research",
            attempt=attempt,
            duration_seconds=duration,
            llm_calls=llm_result.calls_made,
            input_tokens=llm_result.input_tokens,
            output_tokens=llm_result.output_tokens,
            notes=f"Scanned={total_scanned}, kept={len(passages)}, claims={len(validated_claims)}",
        )
        return output, timing
