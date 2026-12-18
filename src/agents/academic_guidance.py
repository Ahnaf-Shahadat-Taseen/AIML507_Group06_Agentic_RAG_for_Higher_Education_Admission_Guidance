"""Agent 4: Personalized Academic Guidance Agent."""

from __future__ import annotations

import json
import time
from typing import List, Optional

from src.models.schemas import (
    AgentTimingRecord,
    GuidanceOutput,
    QueryPlan,
    StudentProfile,
    VerificationOutput,
)
from src.utils.llm_client import GeminiClient

ACADEMIC_GUIDANCE_SYSTEM_PROMPT = """You are Agent 4 (Personalized Academic Guidance Agent) in an Academic Admission Guidance system for prospective graduate students.

STRICT GROUNDING & HONESTY RULES:
1. Base your guidance ONLY on the `verified_claims` (and transparently note `uncertain_claims` or `missing_evidence` where relevant). NEVER use `rejected_claims` as facts.
2. Compare ONLY against the student's declared profile fields. NEVER invent missing student qualifications.
3. For CGPA/GPA comparisons:
   - Check the student's `gpa_scale` (e.g., 4.0, 5.0, 10.0, percentage) and institution country if known.
   - NEVER automatically equate an international or Bangladeshi CGPA to a Canadian/UofT grade standard unless an evidence-based equivalency is explicitly present in the verified claims. Otherwise mark status `ACTION_NEEDED` or `UNKNOWN` and explain that official credential/grade equivalency verification is required.
4. For the `checklist`:
   - Use status values: `MET`, `NOT_MET`, `ACTION_NEEDED`, `UNKNOWN`, `NOT_APPLICABLE`.
   - Include: requirement, student_qualification, supported_criterion, status, reasoning_summary, source_evidence (cite chunk/URL), recommended_next_action.
5. NEVER guarantee admission, invent deadlines, fabricate tuition fees, or claim live verification of official University of Toronto webpages.
6. Include ONLY source URLs that appear in the provided verified or uncertain claims.
7. If evidence is incomplete or insufficient, provide a helpful partial response and clearly state what remains unknown in `gaps_and_missing` and `missing_user_info`.

Return ONLY valid JSON matching the GuidanceOutput schema."""


class AcademicGuidanceAgent:
    """Synthesizes verified evidence and student profile into personalized guidance."""

    def __init__(self, llm_client: Optional[GeminiClient] = None) -> None:
        self.llm = llm_client or GeminiClient()

    def run(
        self,
        user_query: str,
        student_profile: StudentProfile,
        query_plan: QueryPlan,
        verification_output: VerificationOutput,
    ) -> tuple[GuidanceOutput, AgentTimingRecord]:
        start = time.perf_counter()

        supported_payload = [
            {
                "claim_id": c.claim_id,
                "claim_text": c.claim_text,
                "target_program": c.target_program,
                "supporting_excerpt": c.supporting_excerpt,
                "source_url": c.source_url,
                "justification": c.justification,
            }
            for c in verification_output.verified_claims
        ]
        uncertain_payload = [
            {
                "claim_id": c.claim_id,
                "claim_text": c.claim_text,
                "source_url": c.source_url,
                "justification": c.justification,
            }
            for c in verification_output.uncertain_claims
        ]

        allowed_urls: List[str] = sorted(
            {
                c.source_url
                for c in (
                    verification_output.verified_claims + verification_output.uncertain_claims
                )
                if c.source_url
            }
        )

        user_prompt = (
            f"Original Student Question:\n{user_query}\n\n"
            f"Student Profile (declared fields only):\n"
            f"{json.dumps(student_profile.to_summary_dict(), indent=2)}\n\n"
            f"Query Plan Context:\n"
            f"- Intent: {query_plan.user_intent}\n"
            f"- University: {query_plan.university}\n"
            f"- Program: {query_plan.program_name or 'Unspecified'}\n"
            f"- Degree Level: {query_plan.degree_level or 'Unspecified'}\n"
            f"- Missing User Info: {json.dumps(query_plan.missing_information)}\n\n"
            f"Evidence Sufficiency: {verification_output.evidence_sufficient}\n"
            f"Missing Evidence: {json.dumps(verification_output.missing_evidence)}\n\n"
            f"Verified Supporting Claims ({len(supported_payload)}):\n"
            f"{json.dumps(supported_payload, indent=2)}\n\n"
            f"Uncertain Claims ({len(uncertain_payload)}):\n"
            f"{json.dumps(uncertain_payload, indent=2)}\n\n"
            f"Source Limitations:\n{json.dumps(verification_output.source_limitations, indent=2)}"
        )

        llm_result = self.llm.generate_structured(
            system_prompt=ACADEMIC_GUIDANCE_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_schema=GuidanceOutput,
            temperature=0.2,
        )
        guidance: GuidanceOutput = llm_result.parsed

        # Enforce strict URL grounding: filter out any URL not in allowed_urls
        if allowed_urls:
            guidance.cited_urls = [u for u in guidance.cited_urls if u in allowed_urls]
            if not guidance.cited_urls:
                guidance.cited_urls = allowed_urls
        else:
            guidance.cited_urls = []

        # Ensure source limitations are always surfaced
        limitation_note = (
            "Evidence is derived from a static CPath dataset snapshot of University of Toronto "
            "pages and has not been live-verified against current official admissions policies."
        )
        if not any("live" in x.lower() or "cpath" in x.lower() for x in guidance.uncertainty_and_limitations):
            guidance.uncertainty_and_limitations.append(limitation_note)

        duration = round(time.perf_counter() - start, 4)
        timing = AgentTimingRecord(
            step_name="Agent 4: Personalized Academic Guidance",
            attempt=1,
            duration_seconds=duration,
            llm_calls=llm_result.calls_made,
            input_tokens=llm_result.input_tokens,
            output_tokens=llm_result.output_tokens,
            notes=f"Checklist items={len(guidance.checklist)}, cited_urls={len(guidance.cited_urls)}",
        )
        return guidance, timing
