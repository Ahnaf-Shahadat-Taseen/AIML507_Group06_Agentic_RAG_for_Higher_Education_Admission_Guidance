"""Unit & integration tests for the 4 agents and LangGraph orchestrator (mocked LLM)."""

from __future__ import annotations

from typing import Any, List, Type

from src.agents.academic_guidance import AcademicGuidanceAgent
from src.agents.evidence_verification import (
    EvidenceVerificationAgent,
    _LLMVerifiedItem,
    _VerificationLLMResponse,
)
from src.agents.query_planner import QueryPlannerAgent
from src.agents.university_research import (
    UniversityResearchAgent,
    _ClaimExtractionResponse,
    _ExtractedClaim,
)
from src.config import AppConfig
from src.models.schemas import (
    ChecklistItem,
    ChecklistStatus,
    ClaimVerificationStatus,
    GuidanceOutput,
    QueryPlan,
    RetrievedPassage,
    StudentProfile,
)
from src.orchestrator import AdmissionOrchestrator
from src.utils.llm_client import LLMCallResult


class MockVectorStore:
    """Deterministic in-memory vector store for fast unit/integration testing."""

    def __init__(self, passages: List[RetrievedPassage]) -> None:
        self._passages = passages

    def search_diverse(self, queries, per_query_k=15, max_final=12, **kwargs):
        return self._passages[:max_final], len(self._passages)

    def search_raw(self, query, top_k=10, where=None):
        return self._passages[:top_k]


class ScriptedMockLLM:
    """Mock GeminiClient returning pre-scripted structured Pydantic outputs."""

    def __init__(self) -> None:
        self.verification_calls = 0
        self.always_insufficient = False

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_schema: Type[Any],
        temperature: float = 0.1,
        max_attempts: int = 2,
    ) -> LLMCallResult:
        name = response_schema.__name__

        if name == "QueryPlan":
            plan = QueryPlan(
                user_intent="specific_program_requirements",
                university="University of Toronto",
                program_name="Computer Science (MSc)",
                degree_level="Master's",
                student_profile=StudentProfile(
                    previous_degree="BSc",
                    degree_discipline="CSE",
                    cgpa="3.4",
                ),
                information_needed=["Minimum CGPA", "English proficiency (IELTS/TOEFL)"],
                missing_information=["GPA scale (e.g., 4.0 vs 5.0)"],
                search_queries=["University of Toronto MSc Computer Science admission requirements"],
                clarification_needed=False,
                planning_reasoning_summary="Planned research for UofT MSc Computer Science.",
            )
            return LLMCallResult(parsed=plan, raw_text="{}", input_tokens=50, output_tokens=40)

        if name == "_ClaimExtractionResponse":
            claims = _ClaimExtractionResponse(
                candidate_claims=[
                    _ExtractedClaim(
                        claim_text="MSc Computer Science requires a B+ or equivalent standing in the final year.",
                        supporting_excerpt="Applicants must hold an appropriate bachelor's degree with B+ standing.",
                        chunk_ids=["chunk_cs_1"],
                        source_url="https://web.cs.toronto.edu/graduate/admissions",
                        target_program="Computer Science (MSc)",
                    ),
                    _ExtractedClaim(
                        claim_text="Master of Landscape Architecture requires a design portfolio.",
                        supporting_excerpt="Applicants to Landscape Architecture must submit a design portfolio.",
                        chunk_ids=["chunk_la_1"],
                        source_url="https://www.daniels.utoronto.ca/landscape",
                        target_program="Master of Landscape Architecture",
                    ),
                ],
                retrieval_notes="Extracted 2 candidate claims.",
            )
            return LLMCallResult(parsed=claims, raw_text="{}", input_tokens=80, output_tokens=60)

        if name == "_VerificationLLMResponse":
            self.verification_calls += 1
            if self.always_insufficient or self.verification_calls == 1:
                # First attempt: reject Landscape Architecture (program mismatch), mark insufficient
                ver = _VerificationLLMResponse(
                    evaluations=[
                        _LLMVerifiedItem(
                            claim_id="claim_1_1",
                            status=ClaimVerificationStatus.SUPPORTED,
                            relevance_score=0.92,
                            support_score=0.90,
                            program_alignment_ok=True,
                            justification="Explicitly states MSc Computer Science degree and B+ standing.",
                        ),
                        _LLMVerifiedItem(
                            claim_id="claim_1_2",
                            status=ClaimVerificationStatus.UNSUPPORTED,
                            relevance_score=0.15,
                            support_score=0.10,
                            program_alignment_ok=False,
                            justification="Program mismatch: Landscape Architecture is unrelated to MSc Computer Science.",
                        ),
                    ],
                    evidence_sufficient=False,
                    missing_evidence=["IELTS/TOEFL minimum scores for Computer Science"],
                    targeted_research_queries=[
                        "University of Toronto graduate English language proficiency IELTS TOEFL"
                    ],
                )
            else:
                ver = _VerificationLLMResponse(
                    evaluations=[
                        _LLMVerifiedItem(
                            claim_id="claim_2_1",
                            status=ClaimVerificationStatus.SUPPORTED,
                            relevance_score=0.92,
                            support_score=0.90,
                            program_alignment_ok=True,
                            justification="Explicitly states MSc Computer Science degree and B+ standing.",
                        ),
                    ],
                    evidence_sufficient=True,
                    missing_evidence=[],
                    targeted_research_queries=[],
                )
            return LLMCallResult(parsed=ver, raw_text="{}", input_tokens=90, output_tokens=70)

        if name == "GuidanceOutput":
            guidance = GuidanceOutput(
                guidance_summary="You have a BSc in CSE with a 3.4 CGPA, but your GPA scale is unspecified.",
                program_context="University of Toronto — MSc Computer Science",
                checklist=[
                    ChecklistItem(
                        requirement="Undergraduate Degree & Standing",
                        student_qualification="BSc in CSE, 3.4 CGPA (scale unspecified)",
                        supported_criterion="Appropriate bachelor's degree with B+ standing",
                        status=ChecklistStatus.ACTION_NEEDED,
                        reasoning_summary="GPA scale not provided; cannot equate external CGPA to Canadian B+ without official equivalency.",
                        source_evidence="https://web.cs.toronto.edu/graduate/admissions",
                        recommended_next_action="Confirm your institution's grading scale and UofT equivalency.",
                    )
                ],
                strengths=["Relevant undergraduate discipline (CSE)."],
                gaps_and_missing=["GPA scale not specified."],
                recommended_next_steps=["Verify official UofT Computer Science graduate admissions page."],
                missing_user_info=["GPA scale", "IELTS/TOEFL score"],
                cited_urls=[
                    "https://web.cs.toronto.edu/graduate/admissions",
                    "https://fabricated-url-should-be-filtered.example.com",
                ],
                uncertainty_and_limitations=[],
            )
            return LLMCallResult(parsed=guidance, raw_text="{}", input_tokens=100, output_tokens=90)

        raise ValueError(f"Unexpected schema {name}")


def _sample_passages() -> List[RetrievedPassage]:
    return [
        RetrievedPassage(
            chunk_id="chunk_cs_1",
            source_id="src_1",
            answer_id="ans_1",
            source_url="https://web.cs.toronto.edu/graduate/admissions",
            university="University of Toronto",
            document_text="Applicants must hold an appropriate bachelor's degree with B+ standing.",
            distance=0.21,
            similarity_score=0.79,
        ),
        RetrievedPassage(
            chunk_id="chunk_la_1",
            source_id="src_2",
            answer_id="ans_2",
            source_url="https://www.daniels.utoronto.ca/landscape",
            university="University of Toronto",
            document_text="Applicants to Landscape Architecture must submit a design portfolio.",
            distance=0.35,
            similarity_score=0.65,
        ),
    ]


def test_orchestrator_verifies_rejects_mismatch_retries_and_filters_urls():
    mock_llm = ScriptedMockLLM()
    mock_vs = MockVectorStore(_sample_passages())
    orch = AdmissionOrchestrator(
        config=AppConfig(max_retrieval_retries=2),
        llm_client=mock_llm,  # type: ignore[arg-type]
        vector_store=mock_vs,  # type: ignore[arg-type]
    )

    res = orch.run(
        user_query="I completed a BSc in CSE with a 3.4 CGPA. Can I apply for MSc CS at UofT?",
        student_profile=StudentProfile(previous_degree="BSc", degree_discipline="CSE", cgpa="3.4"),
    )

    assert res.trace.retry_count == 1
    assert res.trace.retrieval_attempts == 2
    assert res.trace.execution_status == "completed"
    assert res.guidance_output is not None
    # Fabricated URL must be stripped by Agent 4's grounding guard
    assert "https://fabricated-url-should-be-filtered.example.com" not in res.guidance_output.cited_urls
    assert "https://web.cs.toronto.edu/graduate/admissions" in res.guidance_output.cited_urls
    assert res.guidance_output.checklist[0].status == ChecklistStatus.ACTION_NEEDED


def test_orchestrator_stops_at_max_retries():
    mock_llm = ScriptedMockLLM()
    mock_llm.always_insufficient = True
    mock_vs = MockVectorStore(_sample_passages())
    orch = AdmissionOrchestrator(
        config=AppConfig(max_retrieval_retries=2),
        llm_client=mock_llm,  # type: ignore[arg-type]
        vector_store=mock_vs,  # type: ignore[arg-type]
    )

    res = orch.run("What are the IELTS requirements for UofT Robotics?")
    assert res.trace.retry_count == 2
    assert res.trace.retrieval_attempts == 3
    assert res.guidance_output is not None
    assert len(res.guidance_output.uncertainty_and_limitations) >= 1


def test_research_agent_drops_hallucinated_chunk_ids():
    class HallucinatingLLM(ScriptedMockLLM):
        def generate_structured(self, *, system_prompt, user_prompt, response_schema, **kwargs):
            if response_schema.__name__ == "_ClaimExtractionResponse":
                claims = _ClaimExtractionResponse(
                    candidate_claims=[
                        _ExtractedClaim(
                            claim_text="Hallucinated claim",
                            supporting_excerpt="Fake text",
                            chunk_ids=["non_existent_chunk_999"],
                            source_url="https://fake.utoronto.ca/nowhere",
                        )
                    ]
                )
                return LLMCallResult(parsed=claims, raw_text="{}")
            return super().generate_structured(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                response_schema=response_schema,
                **kwargs,
            )

    agent = UniversityResearchAgent(
        vector_store=MockVectorStore(_sample_passages()),  # type: ignore[arg-type]
        llm_client=HallucinatingLLM(),  # type: ignore[arg-type]
    )
    plan = QueryPlan(
        user_intent="general_admissions",
        search_queries=["UofT admissions"],
        planning_reasoning_summary="Test plan",
    )
    out, _ = agent.run(plan)
    assert out.candidate_claims == []
