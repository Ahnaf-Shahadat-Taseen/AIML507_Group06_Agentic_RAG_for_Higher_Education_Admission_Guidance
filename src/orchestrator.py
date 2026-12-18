"""Central Orchestrator built with LangGraph StateGraph."""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Literal, Optional

from langgraph.graph import END, START, StateGraph

from src.agents.academic_guidance import AcademicGuidanceAgent
from src.agents.evidence_verification import EvidenceVerificationAgent
from src.agents.query_planner import QueryPlannerAgent
from src.agents.university_research import UniversityResearchAgent
from src.config import AppConfig, get_config
from src.models.schemas import (
    AgentState,
    AgentTimingRecord,
    AgenticRAGResponse,
    GuidanceOutput,
    QueryPlan,
    StudentProfile,
    VerificationOutput,
    WorkflowTrace,
)
from src.retrieval.vector_store import VectorStoreService, get_vector_store
from src.utils.llm_client import GeminiClient

logger = logging.getLogger(__name__)


class AdmissionOrchestrator:
    """Central LangGraph orchestrator coordinating the four AI agents."""

    def __init__(
        self,
        config: Optional[AppConfig] = None,
        llm_client: Optional[GeminiClient] = None,
        vector_store: Optional[VectorStoreService] = None,
    ) -> None:
        self.config = config or get_config()
        self.llm_client = llm_client or GeminiClient(self.config)
        self.vector_store = vector_store or get_vector_store()

        self.query_planner = QueryPlannerAgent(self.llm_client)
        self.university_research = UniversityResearchAgent(
            vector_store=self.vector_store, llm_client=self.llm_client
        )
        self.evidence_verification = EvidenceVerificationAgent(self.llm_client)
        self.academic_guidance = AcademicGuidanceAgent(self.llm_client)

        self.graph = self._build_graph()

    def _build_graph(self):
        builder = StateGraph(AgentState)

        builder.add_node("query_planner", self._node_query_planner)
        builder.add_node("university_research", self._node_university_research)
        builder.add_node("evidence_verification", self._node_evidence_verification)
        builder.add_node("revise_retrieval_plan", self._node_revise_retrieval_plan)
        builder.add_node("academic_guidance", self._node_academic_guidance)

        builder.add_edge(START, "query_planner")
        builder.add_edge("query_planner", "university_research")
        builder.add_edge("university_research", "evidence_verification")
        builder.add_conditional_edges(
            "evidence_verification",
            self._route_after_verification,
            {
                "revise_retrieval_plan": "revise_retrieval_plan",
                "academic_guidance": "academic_guidance",
            },
        )
        builder.add_edge("revise_retrieval_plan", "university_research")
        builder.add_edge("academic_guidance", END)

        return builder.compile()

    def _node_query_planner(self, state: AgentState) -> Dict[str, Any]:
        timings = list(state.get("agent_timings", []))
        sequence = list(state.get("agent_sequence", []))
        errors = list(state.get("errors", []))
        sequence.append("Agent 1: Query Planner")

        try:
            plan, timing = self.query_planner.run(
                user_query=state["user_query"],
                student_profile=state.get("student_profile"),
                conversation_context=state.get("conversation_context", ""),
            )
            timings.append(timing)
            return {
                "query_plan": plan,
                "student_profile": plan.student_profile,
                "active_search_queries": list(plan.search_queries),
                "agent_timings": timings,
                "agent_sequence": sequence,
                "execution_status": "planning_complete",
            }
        except Exception as exc:
            logger.exception("Agent 1 failed")
            errors.append(f"Agent 1 (Query Planner) error: {exc}")
            fallback_plan = QueryPlan(
                user_intent="general_admissions",
                university="University of Toronto",
                student_profile=state.get("student_profile") or StudentProfile(),
                search_queries=[state["user_query"]],
                planning_reasoning_summary=f"Fallback plan due to error: {exc}",
            )
            return {
                "query_plan": fallback_plan,
                "active_search_queries": [state["user_query"]],
                "agent_timings": timings,
                "agent_sequence": sequence,
                "errors": errors,
                "execution_status": "error",
            }

    def _node_university_research(self, state: AgentState) -> Dict[str, Any]:
        timings = list(state.get("agent_timings", []))
        sequence = list(state.get("agent_sequence", []))
        errors = list(state.get("errors", []))
        candidate_counts = list(state.get("candidate_counts_per_attempt", []))

        attempt = state.get("retry_count", 0) + 1
        sequence.append(f"Agent 2: University Research (Attempt {attempt})")

        plan = state.get("query_plan")
        if plan is None:
            plan = QueryPlan(
                user_intent="general_admissions",
                planning_reasoning_summary="Fallback query plan",
                search_queries=[state["user_query"]],
            )

        try:
            research_out, timing = self.university_research.run(
                query_plan=plan,
                search_queries=state.get("active_search_queries") or plan.search_queries,
                existing_passages=state.get("retrieved_evidence") or [],
                attempt=attempt,
            )
            timings.append(timing)
            candidate_counts.append(research_out.total_candidates_scanned)
            return {
                "research_output": research_out,
                "retrieved_evidence": research_out.passages,
                "candidate_claims": research_out.candidate_claims,
                "candidate_counts_per_attempt": candidate_counts,
                "agent_timings": timings,
                "agent_sequence": sequence,
                "execution_status": f"research_attempt_{attempt}_complete",
            }
        except Exception as exc:
            logger.exception("Agent 2 failed")
            errors.append(f"Agent 2 (University Research) error: {exc}")
            candidate_counts.append(0)
            return {
                "candidate_counts_per_attempt": candidate_counts,
                "agent_timings": timings,
                "agent_sequence": sequence,
                "errors": errors,
                "execution_status": "error",
            }

    def _node_evidence_verification(self, state: AgentState) -> Dict[str, Any]:
        timings = list(state.get("agent_timings", []))
        sequence = list(state.get("agent_sequence", []))
        decisions = list(state.get("verification_decisions", []))
        errors = list(state.get("errors", []))

        attempt = state.get("retry_count", 0) + 1
        sequence.append(f"Agent 3: Evidence Verification (Attempt {attempt})")

        plan = state.get("query_plan")
        research_out = state.get("research_output")
        if plan is None or research_out is None:
            empty_ver = VerificationOutput(
                evidence_sufficient=False,
                missing_evidence=["Research output unavailable due to earlier error."],
            )
            return {
                "verification_output": empty_ver,
                "verified_claims": [],
                "unsupported_claims": [],
                "uncertain_claims": [],
                "missing_evidence": empty_ver.missing_evidence,
                "agent_timings": timings,
                "agent_sequence": sequence,
            }

        tried_queries = list(
            dict.fromkeys(
                (plan.search_queries or []) + (state.get("active_search_queries") or [])
            )
        )
        try:
            ver_out, timing = self.evidence_verification.run(
                user_query=state["user_query"],
                query_plan=plan,
                research_output=research_out,
                queries_already_tried=tried_queries,
                attempt=attempt,
            )
            timings.append(timing)
            decisions.append(
                {
                    "attempt": attempt,
                    "supported": len(ver_out.verified_claims),
                    "uncertain": len(ver_out.uncertain_claims),
                    "rejected": len(ver_out.rejected_claims),
                    "sufficient": ver_out.evidence_sufficient,
                    "missing": ver_out.missing_evidence,
                }
            )
            return {
                "verification_output": ver_out,
                "verified_claims": ver_out.verified_claims,
                "unsupported_claims": ver_out.rejected_claims,
                "uncertain_claims": ver_out.uncertain_claims,
                "missing_evidence": ver_out.missing_evidence,
                "verification_feedback": "; ".join(ver_out.missing_evidence),
                "verification_decisions": decisions,
                "agent_timings": timings,
                "agent_sequence": sequence,
                "execution_status": f"verification_attempt_{attempt}_complete",
            }
        except Exception as exc:
            logger.exception("Agent 3 failed")
            errors.append(f"Agent 3 (Evidence Verification) error: {exc}")
            fallback_ver = VerificationOutput(
                evidence_sufficient=False,
                missing_evidence=[f"Verification error: {exc}"],
            )
            return {
                "verification_output": fallback_ver,
                "verified_claims": [],
                "unsupported_claims": [],
                "uncertain_claims": [],
                "missing_evidence": fallback_ver.missing_evidence,
                "verification_decisions": decisions,
                "agent_timings": timings,
                "agent_sequence": sequence,
                "errors": errors,
            }

    @staticmethod
    def _route_after_verification(
        state: AgentState,
    ) -> Literal["revise_retrieval_plan", "academic_guidance"]:
        """Conditional edge: retry targeted retrieval up to max_retries if insufficient."""
        if state.get("errors"):
            return "academic_guidance"

        ver_out = state.get("verification_output")
        retry_count = int(state.get("retry_count", 0))
        max_retries = int(state.get("max_retries", 2))

        if ver_out is None:
            return "academic_guidance"
        if ver_out.evidence_sufficient:
            return "academic_guidance"
        if retry_count >= max_retries:
            return "academic_guidance"
        if not ver_out.targeted_research_queries and not ver_out.missing_evidence:
            return "academic_guidance"
        return "revise_retrieval_plan"

    def _node_revise_retrieval_plan(self, state: AgentState) -> Dict[str, Any]:
        """Prepare targeted follow-up search queries without repeating prior ones."""
        new_retry = int(state.get("retry_count", 0)) + 1
        triggers = list(state.get("retry_triggers", []))
        sequence = list(state.get("agent_sequence", []))
        sequence.append(f"Orchestrator: Revise Retrieval Plan (Retry {new_retry})")

        ver_out = state.get("verification_output")
        plan = state.get("query_plan")
        prev_queries = {q.strip().lower() for q in (state.get("active_search_queries") or [])}

        next_queries: List[str] = []
        if ver_out and ver_out.targeted_research_queries:
            next_queries = [
                q.strip()
                for q in ver_out.targeted_research_queries
                if q.strip() and q.strip().lower() not in prev_queries
            ]

        if not next_queries and ver_out and ver_out.missing_evidence:
            prog = (plan.program_name if plan and plan.program_name else "graduate")
            for item in ver_out.missing_evidence[:2]:
                candidate_q = f"University of Toronto {prog} {item}".strip()
                if candidate_q.lower() not in prev_queries:
                    next_queries.append(candidate_q)

        reason = (
            f"Retry {new_retry}: insufficient evidence; missing={ver_out.missing_evidence if ver_out else []}"
        )
        triggers.append(reason)
        return {
            "retry_count": new_retry,
            "active_search_queries": next_queries or state.get("active_search_queries", []),
            "retry_triggers": triggers,
            "agent_sequence": sequence,
            "execution_status": f"retrying_retrieval_{new_retry}",
        }

    def _node_academic_guidance(self, state: AgentState) -> Dict[str, Any]:
        timings = list(state.get("agent_timings", []))
        sequence = list(state.get("agent_sequence", []))
        errors = list(state.get("errors", []))
        sequence.append("Agent 4: Personalized Academic Guidance")

        if errors and state.get("verification_output") is None:
            fallback = GuidanceOutput(
                guidance_summary=(
                    "Unable to complete full multi-agent guidance due to a configuration or runtime error."
                ),
                program_context=state["user_query"],
                gaps_and_missing=errors,
                uncertainty_and_limitations=[
                    "Execution terminated early due to an error; see trace for details."
                ],
            )
            return {
                "final_guidance": fallback,
                "agent_timings": timings,
                "agent_sequence": sequence,
                "execution_status": "failed",
            }

        plan = state.get("query_plan") or QueryPlan(
            user_intent="general_admissions",
            planning_reasoning_summary="Fallback plan",
        )
        ver_out = state.get("verification_output") or VerificationOutput()
        profile = state.get("student_profile") or StudentProfile()

        try:
            guidance, timing = self.academic_guidance.run(
                user_query=state["user_query"],
                student_profile=profile,
                query_plan=plan,
                verification_output=ver_out,
            )
            timings.append(timing)
            return {
                "final_guidance": guidance,
                "agent_timings": timings,
                "agent_sequence": sequence,
                "execution_status": "completed",
            }
        except Exception as exc:
            logger.exception("Agent 4 failed")
            errors.append(f"Agent 4 (Academic Guidance) error: {exc}")
            fallback = GuidanceOutput(
                guidance_summary=(
                    "Evidence was retrieved and verified, but generating the final personalized "
                    "guidance encountered an error."
                ),
                program_context=plan.program_name or "University of Toronto Graduate Admissions",
                gaps_and_missing=ver_out.missing_evidence + errors,
                cited_urls=[c.source_url for c in ver_out.verified_claims if c.source_url],
                uncertainty_and_limitations=ver_out.source_limitations,
            )
            return {
                "final_guidance": fallback,
                "agent_timings": timings,
                "agent_sequence": sequence,
                "errors": errors,
                "execution_status": "completed_with_errors",
            }

    def run(
        self,
        user_query: str,
        student_profile: Optional[StudentProfile] = None,
        conversation_context: str = "",
        max_retries: Optional[int] = None,
    ) -> AgenticRAGResponse:
        """Execute the full four-agent LangGraph workflow."""
        start = time.perf_counter()
        profile = student_profile or StudentProfile()
        effective_max_retries = (
            self.config.max_retrieval_retries if max_retries is None else max_retries
        )

        initial_state: AgentState = {
            "user_query": user_query.strip(),
            "student_profile": profile,
            "conversation_context": conversation_context,
            "active_search_queries": [],
            "retrieved_evidence": [],
            "candidate_claims": [],
            "verified_claims": [],
            "unsupported_claims": [],
            "uncertain_claims": [],
            "missing_evidence": [],
            "verification_feedback": "",
            "retry_count": 0,
            "max_retries": effective_max_retries,
            "execution_status": "started",
            "agent_timings": [],
            "agent_sequence": [],
            "retry_triggers": [],
            "candidate_counts_per_attempt": [],
            "verification_decisions": [],
            "errors": [],
        }

        final_state = self.graph.invoke(initial_state)
        total_latency = round(time.perf_counter() - start, 4)

        timings: List[AgentTimingRecord] = final_state.get("agent_timings", [])
        trace = WorkflowTrace(
            agent_sequence=final_state.get("agent_sequence", []),
            retrieval_attempts=int(final_state.get("retry_count", 0)) + 1,
            retry_count=int(final_state.get("retry_count", 0)),
            retry_triggers=final_state.get("retry_triggers", []),
            candidate_counts_per_attempt=final_state.get("candidate_counts_per_attempt", []),
            verification_decisions=final_state.get("verification_decisions", []),
            timings=timings,
            total_latency_seconds=total_latency,
            total_llm_calls=sum(t.llm_calls for t in timings),
            total_input_tokens=sum(t.input_tokens for t in timings),
            total_output_tokens=sum(t.output_tokens for t in timings),
            execution_status=final_state.get("execution_status", "completed"),
            errors=final_state.get("errors", []),
        )

        return AgenticRAGResponse(
            user_query=user_query.strip(),
            student_profile=final_state.get("student_profile", profile),
            query_plan=final_state.get("query_plan"),
            research_output=final_state.get("research_output"),
            verification_output=final_state.get("verification_output"),
            guidance_output=final_state.get("final_guidance"),
            trace=trace,
        )
