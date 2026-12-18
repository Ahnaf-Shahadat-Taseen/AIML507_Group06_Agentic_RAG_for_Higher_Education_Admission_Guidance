"""Typed Pydantic schemas and LangGraph shared state for the four-agent system."""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional, TypedDict
from pydantic import BaseModel, Field


class StudentProfile(BaseModel):
    """Optional structured academic profile supplied by the prospective student."""

    target_university: str = Field(
        default="University of Toronto",
        description="Target university (currently only University of Toronto is covered).",
    )
    previous_degree: Optional[str] = Field(
        default=None, description="Completed or in-progress degree, e.g. BSc, BA, BEng."
    )
    degree_discipline: Optional[str] = Field(
        default=None, description="Major or discipline, e.g. Computer Science and Engineering."
    )
    cgpa: Optional[str] = Field(
        default=None, description="Student's CGPA or GPA value as reported."
    )
    gpa_scale: Optional[str] = Field(
        default=None, description="Scale of the CGPA/GPA, e.g. 4.0, 5.0, 10.0, percentage."
    )
    institution: Optional[str] = Field(
        default=None, description="Current or completed academic institution."
    )
    ielts_score: Optional[str] = Field(
        default=None, description="IELTS overall and/or band scores if available."
    )
    toefl_score: Optional[str] = Field(
        default=None, description="TOEFL score if available."
    )
    research_interests: Optional[str] = Field(
        default=None, description="Areas of research interest."
    )
    preferred_degree_level: Optional[str] = Field(
        default=None, description="Intended graduate degree level, e.g. Master's, MSc, PhD."
    )
    target_program: Optional[str] = Field(
        default=None, description="Intended academic program, e.g. Computer Science, MScAC."
    )
    relevant_experience: Optional[str] = Field(
        default=None, description="Relevant work, research, or publication experience."
    )

    def to_summary_dict(self) -> Dict[str, str]:
        """Return only non-empty profile fields for concise prompt injection."""
        return {
            k: str(v)
            for k, v in self.model_dump().items()
            if v is not None and str(v).strip() != ""
        }


# ---------------------------------------------------------------------------
# Agent 1: Query Planner Agent
# ---------------------------------------------------------------------------
class RetrievalConstraints(BaseModel):
    """Structured retrieval constraints for Agent 2."""

    university_scope: str = "University of Toronto"
    program_keywords: List[str] = Field(default_factory=list)
    degree_level: Optional[str] = None


class QueryPlan(BaseModel):
    """Structured research and guidance plan produced by Agent 1."""

    user_intent: str = Field(
        ...,
        description="Primary intent category, e.g. specific_program_requirements, "
        "english_proficiency, general_admissions, academic_eligibility, "
        "program_comparison, required_documents, tuition_funding, deadline, personalized_preparation.",
    )
    university: str = Field(
        default="University of Toronto",
        description="Target university identified in the query or profile.",
    )
    program_name: Optional[str] = Field(
        default=None,
        description="Specific graduate program name if stated, or None if unspecified.",
    )
    degree_level: Optional[str] = Field(
        default=None,
        description="Intended degree level (e.g., Master's, MSc, MEng, PhD) if stated.",
    )
    student_profile: StudentProfile = Field(
        default_factory=StudentProfile,
        description="Merged student profile without inventing missing values.",
    )
    information_needed: List[str] = Field(
        default_factory=list,
        description="Specific admission facts required to answer the user's question.",
    )
    missing_information: List[str] = Field(
        default_factory=list,
        description="Important student profile or query details not yet provided.",
    )
    search_queries: List[str] = Field(
        default_factory=list,
        description="2 to 4 targeted semantic search queries for ChromaDB retrieval.",
    )
    retrieval_constraints: RetrievalConstraints = Field(
        default_factory=RetrievalConstraints,
        description="Structured constraints such as university_scope, program_keywords, degree_level.",
    )
    clarification_needed: bool = Field(
        default=False,
        description="True if the query is underspecified (e.g. missing program name).",
    )
    planning_reasoning_summary: str = Field(
        ...,
        description="Concise, user-readable summary of how the query was interpreted.",
    )


# ---------------------------------------------------------------------------
# Agent 2: University Research / Retrieval Agent
# ---------------------------------------------------------------------------
class RetrievedPassage(BaseModel):
    """A single retrieved chunk from ChromaDB with full provenance preserved."""

    chunk_id: str
    source_id: str
    answer_id: str
    source_url: str
    university: str
    document_text: str
    distance: float
    similarity_score: float = Field(
        default=0.0,
        description="Heuristic cosine-derived similarity (1.0 - distance) clamped to [0, 1].",
    )
    scope_categories: List[str] = Field(default_factory=list)
    program_types: List[str] = Field(default_factory=list)
    page_types: List[str] = Field(default_factory=list)


class CandidateClaim(BaseModel):
    """A candidate admission claim extracted from retrieved passages."""

    claim_id: str
    claim_text: str
    supporting_excerpt: str
    chunk_ids: List[str] = Field(default_factory=list)
    source_url: str
    answer_id: str = ""
    source_id: str = ""
    distance: float = 0.0
    similarity_score: float = 0.0
    target_program: str = "General / Unspecified"
    provenance_uncertainty: str = Field(
        default="Derived from CPath dataset snapshot; not live-verified against current webpage."
    )


class ResearchOutput(BaseModel):
    """Structured output from Agent 2 (University Research / Retrieval Agent)."""

    search_queries_used: List[str] = Field(default_factory=list)
    total_candidates_scanned: int = 0
    unique_answers_count: int = 0
    passages: List[RetrievedPassage] = Field(default_factory=list)
    candidate_claims: List[CandidateClaim] = Field(default_factory=list)
    retrieval_notes: str = ""


# ---------------------------------------------------------------------------
# Agent 3: Evidence Verification & Filtering Agent
# ---------------------------------------------------------------------------
class ClaimVerificationStatus(str, Enum):
    SUPPORTED = "SUPPORTED"
    UNSUPPORTED = "UNSUPPORTED"
    UNCERTAIN = "UNCERTAIN"


class VerifiedClaimItem(BaseModel):
    """Verification verdict for a single candidate claim."""

    claim_id: str
    claim_text: str
    status: ClaimVerificationStatus
    relevance_score: float = Field(
        ge=0.0,
        le=1.0,
        description="Heuristic rubric score (0.0-1.0), NOT a calibrated probability.",
    )
    support_score: float = Field(
        ge=0.0,
        le=1.0,
        description="Heuristic rubric score (0.0-1.0) for explicit passage support.",
    )
    program_alignment_ok: bool = True
    justification: str
    chunk_ids: List[str] = Field(default_factory=list)
    source_url: str = ""
    supporting_excerpt: str = ""
    target_program: str = "General / Unspecified"
    source_limitation: str = (
        "Dataset provenance reference only; not independently verified against live official webpage."
    )


class VerificationOutput(BaseModel):
    """Structured output from Agent 3 (Evidence Verification & Filtering Agent)."""

    verified_claims: List[VerifiedClaimItem] = Field(default_factory=list)
    rejected_claims: List[VerifiedClaimItem] = Field(default_factory=list)
    uncertain_claims: List[VerifiedClaimItem] = Field(default_factory=list)
    supporting_evidence: List[RetrievedPassage] = Field(default_factory=list)
    verification_scores: Dict[str, float] = Field(default_factory=dict)
    verification_explanations: Dict[str, str] = Field(default_factory=dict)
    evidence_sufficient: bool = False
    missing_evidence: List[str] = Field(default_factory=list)
    targeted_research_queries: List[str] = Field(default_factory=list)
    program_constraints: Dict[str, Any] = Field(default_factory=dict)
    clarification_fields: List[str] = Field(default_factory=list)
    source_limitations: List[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Agent 4: Personalized Academic Guidance Agent
# ---------------------------------------------------------------------------
class ChecklistStatus(str, Enum):
    MET = "MET"
    NOT_MET = "NOT_MET"
    ACTION_NEEDED = "ACTION_NEEDED"
    UNKNOWN = "UNKNOWN"
    NOT_APPLICABLE = "NOT_APPLICABLE"


class ChecklistItem(BaseModel):
    """A single personalized requirement comparison item."""

    requirement: str
    student_qualification: str
    supported_criterion: str
    status: ChecklistStatus
    reasoning_summary: str
    source_evidence: str
    recommended_next_action: str


class GuidanceOutput(BaseModel):
    """Structured final output from Agent 4 (Personalized Academic Guidance Agent)."""

    guidance_summary: str
    program_context: str
    checklist: List[ChecklistItem] = Field(default_factory=list)
    strengths: List[str] = Field(default_factory=list)
    gaps_and_missing: List[str] = Field(default_factory=list)
    recommended_next_steps: List[str] = Field(default_factory=list)
    missing_user_info: List[str] = Field(default_factory=list)
    cited_urls: List[str] = Field(default_factory=list)
    uncertainty_and_limitations: List[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Orchestrator Tracing, Monitoring, and API Responses
# ---------------------------------------------------------------------------
class AgentTimingRecord(BaseModel):
    """Execution timing and API usage metrics for a single agent step."""

    step_name: str
    attempt: int = 1
    duration_seconds: float
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    notes: str = ""


class WorkflowTrace(BaseModel):
    """Full execution trace exposed to UI and evaluation scripts."""

    agent_sequence: List[str] = Field(default_factory=list)
    retrieval_attempts: int = 0
    retry_count: int = 0
    retry_triggers: List[str] = Field(default_factory=list)
    candidate_counts_per_attempt: List[int] = Field(default_factory=list)
    verification_decisions: List[Dict[str, Any]] = Field(default_factory=list)
    timings: List[AgentTimingRecord] = Field(default_factory=list)
    total_latency_seconds: float = 0.0
    total_llm_calls: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    execution_status: str = "completed"
    errors: List[str] = Field(default_factory=list)


class AgenticRAGResponse(BaseModel):
    """End-to-end response from the Agentic RAG pipeline."""

    user_query: str
    student_profile: StudentProfile
    query_plan: Optional[QueryPlan] = None
    research_output: Optional[ResearchOutput] = None
    verification_output: Optional[VerificationOutput] = None
    guidance_output: Optional[GuidanceOutput] = None
    trace: WorkflowTrace = Field(default_factory=WorkflowTrace)


class BaselineRAGResponse(BaseModel):
    """End-to-end response from the Traditional RAG baseline pipeline."""

    user_query: str
    answer_text: str
    retrieved_passages: List[RetrievedPassage] = Field(default_factory=list)
    cited_urls: List[str] = Field(default_factory=list)
    latency_seconds: float = 0.0
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    errors: List[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# LangGraph Shared State
# ---------------------------------------------------------------------------
class AgentState(TypedDict, total=False):
    """Typed shared state managed by the LangGraph Central Orchestrator."""

    user_query: str
    student_profile: StudentProfile
    conversation_context: str
    query_plan: Optional[QueryPlan]
    active_search_queries: List[str]
    retrieved_evidence: List[RetrievedPassage]
    candidate_claims: List[CandidateClaim]
    research_output: Optional[ResearchOutput]
    verification_output: Optional[VerificationOutput]
    verified_claims: List[VerifiedClaimItem]
    unsupported_claims: List[VerifiedClaimItem]
    uncertain_claims: List[VerifiedClaimItem]
    missing_evidence: List[str]
    verification_feedback: str
    retry_count: int
    max_retries: int
    execution_status: str
    agent_timings: List[AgentTimingRecord]
    agent_sequence: List[str]
    retry_triggers: List[str]
    candidate_counts_per_attempt: List[int]
    verification_decisions: List[Dict[str, Any]]
    errors: List[str]
    final_guidance: Optional[GuidanceOutput]
