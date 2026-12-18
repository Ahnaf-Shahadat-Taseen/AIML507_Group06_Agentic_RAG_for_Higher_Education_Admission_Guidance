"""Agent 1: Query Planner Agent."""

from __future__ import annotations

import json
import time
from typing import Optional

from src.models.schemas import AgentTimingRecord, QueryPlan, StudentProfile
from src.utils.llm_client import GeminiClient

QUERY_PLANNER_SYSTEM_PROMPT = """You are Agent 1 (Query Planner Agent) in a four-agent Academic Admission Guidance system for Canadian graduate admissions.

IMPORTANT KNOWLEDGE BASE SCOPE:
- The current knowledge base ONLY covers the University of Toronto (Canada).
- If the student asks about another university, still record that university in `university`, note the scope limitation in `planning_reasoning_summary` and `missing_information`, and do NOT pretend the knowledge base covers other universities.

YOUR RESPONSIBILITIES:
1. Identify the student's primary `user_intent` (e.g., general_admissions, specific_program_requirements, english_proficiency, academic_eligibility, program_comparison, tuition_funding, deadline, required_documents, personalized_preparation).
2. Extract structured entities from the question and merge with the provided `student_profile` WITHOUT inventing or guessing missing student information.
3. Determine whether the question is sufficiently specific (`clarification_needed`). For example, if a user asks "What are the admission requirements for a master's program?" without naming a program, set `program_name` to null and `clarification_needed` to true because requirements vary by department/program.
4. List `information_needed` (specific admission facts to retrieve) and `missing_information` (profile or query details not provided).
5. Generate 2 to 4 concise, high-signal `search_queries` tailored for semantic vector search over University of Toronto admission passages. Include program/degree keywords when known.
6. Set `retrieval_constraints` (e.g., `university_scope`, `program_keywords`, `degree_level`).
7. Provide a concise, user-readable `planning_reasoning_summary` (no hidden chain-of-thought).

Return ONLY valid JSON matching the QueryPlan schema."""


class QueryPlannerAgent:
    """Understands the student's question and produces a structured research plan."""

    def __init__(self, llm_client: Optional[GeminiClient] = None) -> None:
        self.llm = llm_client or GeminiClient()

    def run(
        self,
        user_query: str,
        student_profile: Optional[StudentProfile] = None,
        conversation_context: str = "",
    ) -> tuple[QueryPlan, AgentTimingRecord]:
        start = time.perf_counter()
        profile = student_profile or StudentProfile()
        profile_summary = profile.to_summary_dict()

        user_prompt = (
            f"Student Question:\n{user_query.strip()}\n\n"
            f"Provided Student Profile (do NOT invent missing fields):\n"
            f"{json.dumps(profile_summary, indent=2)}\n\n"
            f"Prior Conversation Context:\n{conversation_context.strip() or 'None'}"
        )

        result = self.llm.generate_structured(
            system_prompt=QUERY_PLANNER_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_schema=QueryPlan,
            temperature=0.1,
        )
        plan: QueryPlan = result.parsed

        # Preserve explicit user-provided profile fields so LLM cannot accidentally drop them
        merged_profile = profile.model_copy()
        llm_profile = plan.student_profile
        for field_name in StudentProfile.model_fields:
            user_val = getattr(merged_profile, field_name)
            llm_val = getattr(llm_profile, field_name)
            if (user_val is None or str(user_val).strip() == "") and llm_val:
                setattr(merged_profile, field_name, llm_val)
        plan.student_profile = merged_profile

        if not plan.search_queries:
            plan.search_queries = [user_query.strip()]

        duration = round(time.perf_counter() - start, 4)
        timing = AgentTimingRecord(
            step_name="Agent 1: Query Planner",
            attempt=1,
            duration_seconds=duration,
            llm_calls=result.calls_made,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            notes=f"Intent={plan.user_intent}, queries={len(plan.search_queries)}",
        )
        return plan, timing
