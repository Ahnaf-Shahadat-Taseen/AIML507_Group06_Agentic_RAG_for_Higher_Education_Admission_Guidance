"""Agent 3: Evidence Verification & Filtering Agent (MAIN-RAG-inspired)."""

from __future__ import annotations

import json
import time
from typing import Dict, List, Optional

from pydantic import BaseModel, Field

from src.models.schemas import (
    AgentTimingRecord,
    ClaimVerificationStatus,
    QueryPlan,
    ResearchOutput,
    VerificationOutput,
    VerifiedClaimItem,
)
from src.utils.llm_client import GeminiClient

EVIDENCE_VERIFICATION_SYSTEM_PROMPT = """You are Agent 3 (Evidence Verification & Filtering Agent) in an Academic Admission Guidance system.
Your verification methodology is inspired by MAIN-RAG-style relevance filtering and evidence sufficiency gating.

EVALUATE EACH CANDIDATE CLAIM USING THESE 7 CRITERIA:
1. Query Relevance: Does it address the student's actual question?
2. Program Alignment: Does it match the target university, program, and degree level?
   CRITICAL: If the student asks about Computer Science / AI, an admission requirement from Landscape Architecture, Education, Visual Studies, or another unrelated department MUST be marked UNSUPPORTED (program mismatch).
3. Claim Support: Does the passage explicitly support the claim?
   CRITICAL: A passage saying only "visit our website for more information" is NOT proof of a specific requirement -> mark UNSUPPORTED or UNCERTAIN.
4. Evidence Completeness: Is enough detail present, or is it partial/ambiguous?
5. Source Traceability: Is it tied to a valid chunk_id and source_url?
6. Uncertainty: If incomplete, outdated, or conflicting across passages, mark UNCERTAIN and report the conflict/ambiguity.
7. Redundancy: Flag or filter duplicate claims that add no new information.

SCORING RUBRIC (heuristic 0.0 to 1.0, NOT calibrated probabilities):
- 0.80 - 1.00: Explicitly stated, program-aligned, directly answers the query.
- 0.45 - 0.79: Partially relevant, general UofT policy, or ambiguous program scope -> UNCERTAIN.
- 0.00 - 0.44: Program mismatch, off-topic, or unsupported -> UNSUPPORTED.

EVIDENCE SUFFICIENCY DECISION:
- Set `evidence_sufficient` to true ONLY if the `SUPPORTED` claims adequately cover the `information_needed` in the QueryPlan.
- If `evidence_sufficient` is false:
  - List specific `missing_evidence`.
  - Generate 2 to 3 NEW `targeted_research_queries` that do NOT repeat the exact queries already tried.
  - Specify `program_constraints` and `clarification_fields` if needed.

CRITICAL SOURCE LIMITATION:
Always include in `source_limitations` that dataset URLs are provenance references from the CPath dataset and are NOT live-verified against current official University of Toronto webpages.

Return ONLY valid JSON matching the _VerificationLLMResponse schema."""


class _LLMVerifiedItem(BaseModel):
    claim_id: str
    status: ClaimVerificationStatus
    relevance_score: float = Field(ge=0.0, le=1.0)
    support_score: float = Field(ge=0.0, le=1.0)
    program_alignment_ok: bool = True
    justification: str


class _VerificationLLMResponse(BaseModel):
    evaluations: List[_LLMVerifiedItem] = Field(default_factory=list)
    evidence_sufficient: bool = False
    missing_evidence: List[str] = Field(default_factory=list)
    targeted_research_queries: List[str] = Field(default_factory=list)
    program_constraints: List[str] = Field(default_factory=list)
    clarification_fields: List[str] = Field(default_factory=list)
    source_limitations: List[str] = Field(default_factory=list)


class EvidenceVerificationAgent:
    """Independently verifies candidate claims and decides whether re-retrieval is needed."""

    def __init__(self, llm_client: Optional[GeminiClient] = None) -> None:
        self.llm = llm_client or GeminiClient()

    def run(
        self,
        user_query: str,
        query_plan: QueryPlan,
        research_output: ResearchOutput,
        queries_already_tried: Optional[List[str]] = None,
        attempt: int = 1,
    ) -> tuple[VerificationOutput, AgentTimingRecord]:
        start = time.perf_counter()

        if not research_output.candidate_claims:
            duration = round(time.perf_counter() - start, 4)
            output = VerificationOutput(
                evidence_sufficient=False,
                missing_evidence=query_plan.information_needed or ["Relevant admission passages"],
                targeted_research_queries=[
                    f"University of Toronto {query_plan.program_name or ''} graduate admission requirements".strip()
                ],
                source_limitations=[
                    "No candidate claims were extracted from retrieved passages.",
                    "Dataset URLs are provenance references and not live-verified against official webpages.",
                ],
            )
            timing = AgentTimingRecord(
                step_name="Agent 3: Evidence Verification",
                attempt=attempt,
                duration_seconds=duration,
                llm_calls=0,
                notes="No candidate claims to verify; evidence insufficient.",
            )
            return output, timing

        passage_by_chunk = {p.chunk_id: p for p in research_output.passages}
        claim_by_id = {c.claim_id: c for c in research_output.candidate_claims}

        claims_payload = [
            {
                "claim_id": c.claim_id,
                "claim_text": c.claim_text,
                "supporting_excerpt": c.supporting_excerpt,
                "target_program": c.target_program,
                "source_url": c.source_url,
                "chunk_ids": c.chunk_ids,
                "passage_texts": [
                    passage_by_chunk[cid].document_text
                    for cid in c.chunk_ids
                    if cid in passage_by_chunk
                ],
            }
            for c in research_output.candidate_claims
        ]

        user_prompt = (
            f"Original Student Question:\n{user_query}\n\n"
            f"Query Plan:\n"
            f"- Intent: {query_plan.user_intent}\n"
            f"- Target University: {query_plan.university}\n"
            f"- Target Program: {query_plan.program_name or 'Unspecified'}\n"
            f"- Degree Level: {query_plan.degree_level or 'Unspecified'}\n"
            f"- Information Needed: {json.dumps(query_plan.information_needed)}\n\n"
            f"Queries Already Tried (do NOT repeat identical queries):\n"
            f"{json.dumps(queries_already_tried or research_output.search_queries_used)}\n\n"
            f"Candidate Claims to Verify ({len(claims_payload)}):\n"
            f"{json.dumps(claims_payload, indent=2)}"
        )

        llm_result = self.llm.generate_structured(
            system_prompt=EVIDENCE_VERIFICATION_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_schema=_VerificationLLMResponse,
            temperature=0.1,
        )
        verdict: _VerificationLLMResponse = llm_result.parsed

        verified_claims: List[VerifiedClaimItem] = []
        rejected_claims: List[VerifiedClaimItem] = []
        uncertain_claims: List[VerifiedClaimItem] = []
        scores: Dict[str, float] = {}
        explanations: Dict[str, str] = {}
        supporting_chunk_ids: set[str] = set()

        for ev in verdict.evaluations:
            cand = claim_by_id.get(ev.claim_id)
            if cand is None:
                continue
            item = VerifiedClaimItem(
                claim_id=cand.claim_id,
                claim_text=cand.claim_text,
                status=ev.status,
                relevance_score=round(ev.relevance_score, 3),
                support_score=round(ev.support_score, 3),
                program_alignment_ok=ev.program_alignment_ok,
                justification=ev.justification.strip(),
                chunk_ids=cand.chunk_ids,
                source_url=cand.source_url,
                supporting_excerpt=cand.supporting_excerpt,
                target_program=cand.target_program,
            )
            scores[cand.claim_id] = item.support_score
            explanations[cand.claim_id] = item.justification

            if item.status == ClaimVerificationStatus.SUPPORTED and item.program_alignment_ok:
                verified_claims.append(item)
                supporting_chunk_ids.update(cand.chunk_ids)
            elif item.status == ClaimVerificationStatus.UNCERTAIN:
                uncertain_claims.append(item)
                supporting_chunk_ids.update(cand.chunk_ids)
            else:
                # Enforce: program mismatch cannot be SUPPORTED
                if not item.program_alignment_ok:
                    item.status = ClaimVerificationStatus.UNSUPPORTED
                rejected_claims.append(item)

        supporting_passages = [
            p for p in research_output.passages if p.chunk_id in supporting_chunk_ids
        ]

        limitations = list(verdict.source_limitations)
        default_limitation = (
            "Source URLs are provenance references from the CPath dataset and are not "
            "independently verified against live University of Toronto webpages."
        )
        if not any("live" in s.lower() or "cpath" in s.lower() for s in limitations):
            limitations.append(default_limitation)

        # Ensure targeted queries are genuinely new
        tried_lower = {q.strip().lower() for q in (queries_already_tried or [])}
        novel_queries = [
            q for q in verdict.targeted_research_queries if q.strip().lower() not in tried_lower
        ]

        output = VerificationOutput(
            verified_claims=verified_claims,
            rejected_claims=rejected_claims,
            uncertain_claims=uncertain_claims,
            supporting_evidence=supporting_passages,
            verification_scores=scores,
            verification_explanations=explanations,
            evidence_sufficient=verdict.evidence_sufficient and len(verified_claims) > 0,
            missing_evidence=verdict.missing_evidence,
            targeted_research_queries=novel_queries,
            program_constraints={"constraints": verdict.program_constraints},
            clarification_fields=verdict.clarification_fields,
            source_limitations=limitations,
        )

        duration = round(time.perf_counter() - start, 4)
        timing = AgentTimingRecord(
            step_name="Agent 3: Evidence Verification",
            attempt=attempt,
            duration_seconds=duration,
            llm_calls=llm_result.calls_made,
            input_tokens=llm_result.input_tokens,
            output_tokens=llm_result.output_tokens,
            notes=(
                f"Supported={len(verified_claims)}, Uncertain={len(uncertain_claims)}, "
                f"Rejected={len(rejected_claims)}, Sufficient={output.evidence_sufficient}"
            ),
        )
        return output, timing
