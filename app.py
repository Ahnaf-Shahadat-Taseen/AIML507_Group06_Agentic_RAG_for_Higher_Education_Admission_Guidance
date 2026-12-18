"""Modern Streamlit UI for Agentic RAG Graduate Admission Guidance."""

from __future__ import annotations

import html
import pandas as pd
import streamlit as st

from src.config import get_config
from src.models.schemas import (
    AgenticRAGResponse,
    BaselineRAGResponse,
    ChecklistStatus,
    StudentProfile,
)
from src.pipeline.agentic_rag import AgenticRAGPipeline
from src.pipeline.baseline_rag import BaselineRAGPipeline
from src.retrieval.vector_store import get_vector_store
from src.ui_theme import get_theme_css

st.set_page_config(
    page_title="AI-Powered Graduate Admission Guidance",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(get_theme_css(), unsafe_allow_html=True)


EXAMPLE_QUESTIONS = [
    ("Admission Requirements", "What are the graduate admission requirements at the University of Toronto?"),
    ("Application Documents", "What documents are needed for a master's application?"),
    ("CS Graduate Programs", "What graduate programs relate to Computer Science?"),
    ("AI Master's Eligibility", "I completed a BSc in CSE with a 3.4 CGPA. Can I apply for a master's program in AI at the University of Toronto?"),
    ("English Proficiency", "What English language requirements are available in the knowledge base?"),
]


def _init_session_state() -> None:
    defaults = {
        "question_input": "",
        "agentic_result": None,
        "baseline_result": None,
        "last_mode": "Agentic RAG (4-Agent System)",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


@st.cache_resource(show_spinner=False)
def _cached_vector_store_status() -> tuple[bool, int, str]:
    try:
        vs = get_vector_store()
        count = vs.get_collection_count()
        return True, count, ""
    except Exception as exc:
        return False, 0, str(exc)


def _render_checklist(checklist) -> None:
    if not checklist:
        st.info("No specific checklist items could be derived from the available verified evidence.")
        return

    rows_html = []
    for item in checklist:
        status_val = item.status.value if isinstance(item.status, ChecklistStatus) else str(item.status)
        pill = f'<span class="status-pill status-{html.escape(status_val)}">{html.escape(status_val)}</span>'
        rows_html.append(
            "<tr>"
            f"<td><strong>{html.escape(item.requirement)}</strong></td>"
            f"<td>{html.escape(item.student_qualification)}</td>"
            f"<td>{html.escape(item.supported_criterion)}</td>"
            f"<td>{pill}</td>"
            f"<td>{html.escape(item.reasoning_summary)}"
            f"<span class='checklist-next'>Next: {html.escape(item.recommended_next_action)}</span></td>"
            "</tr>"
        )
    table_html = (
        "<table class='checklist-table'>"
        "<thead><tr>"
        "<th>Requirement</th>"
        "<th>Student Profile</th>"
        "<th>Supported Criterion</th>"
        "<th>Status</th>"
        "<th>Reasoning &amp; Next Action</th>"
        "</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody>"
        "</table>"
    )
    st.markdown(table_html, unsafe_allow_html=True)


def _render_agentic_results(res: AgenticRAGResponse) -> None:
    guidance = res.guidance_output
    ver = res.verification_output
    plan = res.query_plan
    research = res.research_output
    trace = res.trace

    if trace.errors and not guidance:
        st.error("Execution encountered errors:\n- " + "\n- ".join(trace.errors))
        return

    if guidance is None:
        st.warning("No guidance output was produced.")
        return

    # A. Admission Guidance Summary
    st.markdown("<div class='section-card'>", unsafe_allow_html=True)
    st.markdown("<div class='section-heading'>A. Admission Guidance Summary</div>", unsafe_allow_html=True)
    st.caption(f"Program Context: {guidance.program_context}")
    st.write(guidance.guidance_summary)
    if guidance.strengths:
        st.markdown("**Profile Strengths Supported by Evidence:**")
        for s in guidance.strengths:
            st.markdown(f"- {s}")
    st.markdown("</div>", unsafe_allow_html=True)

    # B. Personalized Eligibility Checklist
    st.markdown("<div class='section-card'>", unsafe_allow_html=True)
    st.markdown("<div class='section-heading'>B. Personalized Eligibility Checklist</div>", unsafe_allow_html=True)
    _render_checklist(guidance.checklist)
    st.markdown("</div>", unsafe_allow_html=True)

    # C. Supporting Evidence
    st.markdown("<div class='section-card'>", unsafe_allow_html=True)
    st.markdown("<div class='section-heading'>C. Supporting Evidence</div>", unsafe_allow_html=True)
    if ver and ver.verified_claims:
        for idx, claim in enumerate(ver.verified_claims, start=1):
            label = f"✅ [{idx}] {claim.claim_text[:110]}{'...' if len(claim.claim_text) > 110 else ''}"
            with st.expander(label, expanded=(idx <= 2)):
                st.markdown(f"**Claim:** {claim.claim_text}")
                st.markdown(
                    f"**Status:** `{claim.status.value}` | "
                    f"**Program Context:** {claim.target_program} | "
                    f"**Heuristic Relevance:** `{claim.relevance_score:.2f}` | "
                    f"**Support Score:** `{claim.support_score:.2f}`"
                )
                st.markdown(f"**Verification Justification:** {claim.justification}")
                st.markdown("**Passage Excerpt:**")
                st.info(claim.supporting_excerpt)
                if claim.source_url:
                    st.markdown(f"**Provenance Source URL:** [{claim.source_url}]({claim.source_url})")
                st.caption(f"Chunk IDs: {', '.join(claim.chunk_ids)} | {claim.source_limitation}")
    else:
        st.warning("No claims met the strict verification threshold for direct support.")

    if ver and ver.uncertain_claims:
        with st.expander(f"⚠️ Uncertain / Partial Claims ({len(ver.uncertain_claims)})", expanded=False):
            for uc in ver.uncertain_claims:
                st.markdown(f"- **{uc.claim_text}** (`{uc.target_program}`) — {uc.justification}")
                if uc.source_url:
                    st.caption(f"Source: {uc.source_url}")

    if ver and ver.rejected_claims:
        with st.expander(f"🚫 Filtered / Unsupported Claims ({len(ver.rejected_claims)})", expanded=False):
            for rc in ver.rejected_claims:
                st.markdown(f"- **{rc.claim_text}** (`{rc.target_program}`) — {rc.justification}")
    st.markdown("</div>", unsafe_allow_html=True)

    # D. Missing Information & Limitations
    col_d, col_e = st.columns(2)
    with col_d:
        st.markdown("<div class='section-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-heading'>D. Missing Information &amp; Limitations</div>", unsafe_allow_html=True)
        if guidance.gaps_and_missing:
            st.markdown("**Knowledge Base / Evidence Gaps:**")
            for g in guidance.gaps_and_missing:
                st.markdown(f"- {g}")
        if guidance.missing_user_info:
            st.markdown("**Profile Details Needed from You:**")
            for m in guidance.missing_user_info:
                st.markdown(f"- {m}")
        if guidance.uncertainty_and_limitations:
            st.markdown("**Verification &amp; Source Limitations:**")
            for lim in guidance.uncertainty_and_limitations:
                st.markdown(f"- {lim}")
        st.markdown("</div>", unsafe_allow_html=True)

    # E. Recommended Next Steps
    with col_e:
        st.markdown("<div class='section-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-heading'>E. Recommended Next Steps</div>", unsafe_allow_html=True)
        if guidance.recommended_next_steps:
            for step in guidance.recommended_next_steps:
                st.markdown(f"- {step}")
        else:
            st.write("Clarify your target program and verify requirements on the official UofT departmental page.")
        if guidance.cited_urls:
            st.markdown("**Referenced Source URLs (Dataset Provenance):**")
            for url in guidance.cited_urls:
                st.markdown(f"- [{url}]({url})")
        st.markdown("</div>", unsafe_allow_html=True)

    # F. Agent Workflow Trace
    with st.expander("F. Agent Workflow Trace (LangGraph Execution & Telemetry)", expanded=False):
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("End-to-End Latency", f"{trace.total_latency_seconds:.2f}s")
        m2.metric("Retrieval Attempts", str(trace.retrieval_attempts))
        m3.metric("Re-Retrieval Retries", str(trace.retry_count))
        m4.metric("LLM Calls / Tokens", f"{trace.total_llm_calls} / {trace.total_input_tokens + trace.total_output_tokens}")

        st.markdown("**Execution Sequence:** " + " → ".join(trace.agent_sequence))
        if trace.retry_triggers:
            st.markdown("**Retry Triggers:**")
            for rt in trace.retry_triggers:
                st.markdown(f"- {rt}")

        if trace.timings:
            timing_df = pd.DataFrame([t.model_dump() for t in trace.timings])
            st.dataframe(timing_df, use_container_width=True, hide_index=True)

        if plan:
            st.markdown("**Agent 1 — Query Planner Output:**")
            st.json(plan.model_dump())
        if research:
            st.markdown(
                f"**Agent 2 — Research Summary:** Scanned `{research.total_candidates_scanned}` candidates, "
                f"retained `{len(research.passages)}` diverse passages across `{research.unique_answers_count}` unique answers, "
                f"extracted `{len(research.candidate_claims)}` candidate claims."
            )
        if trace.verification_decisions:
            st.markdown("**Agent 3 — Verification Decisions:**")
            st.json(trace.verification_decisions)


def _render_baseline_results(base: BaselineRAGResponse) -> None:
    st.markdown("<div class='section-card'>", unsafe_allow_html=True)
    st.markdown("<div class='section-heading'>Traditional RAG Baseline (Single-Shot Top-K)</div>", unsafe_allow_html=True)
    st.caption(
        f"Latency: {base.latency_seconds:.2f}s | LLM Calls: {base.llm_calls} | "
        f"Tokens: {base.input_tokens + base.output_tokens} | Retrieved Chunks: {len(base.retrieved_passages)}"
    )
    if base.errors:
        st.error("; ".join(base.errors))
    st.write(base.answer_text)
    if base.cited_urls:
        with st.expander(f"Retrieved Source URLs ({len(base.cited_urls)})"):
            for u in base.cited_urls:
                st.markdown(f"- [{u}]({u})")
    st.markdown("</div>", unsafe_allow_html=True)


def main() -> None:
    _init_session_state()
    config = get_config()
    vs_ok, vs_count, vs_err = _cached_vector_store_status()

    # -----------------------------------------------------------------------
    # Sidebar: Identity, Student Profile, Mode, Reliability Notice
    # -----------------------------------------------------------------------
    with st.sidebar:
        st.markdown("### 🎓 Admission Assistant")
        st.caption("Group 06 | CSE506 / AIML507")
        st.info("**Target University:** University of Toronto, Canada\n\n*(Only UofT is covered in the current knowledge base.)*")

        mode = st.radio(
            "System Mode",
            options=[
                "Agentic RAG (4-Agent System)",
                "Compare: Agentic vs Traditional RAG",
            ],
            index=0,
        )

        st.markdown("---")
        st.markdown("### 👤 Student Profile (Optional)")
        prev_degree = st.text_input("Previous / Current Degree", placeholder="e.g., BSc")
        discipline = st.text_input("Subject / Discipline", placeholder="e.g., Computer Science and Engineering")
        col_g1, col_g2 = st.columns(2)
        cgpa = col_g1.text_input("CGPA / GPA", placeholder="e.g., 3.4")
        gpa_scale = col_g2.text_input("Scale", placeholder="e.g., 4.0")
        institution = st.text_input("Institution", placeholder="e.g., East West University")
        col_e1, col_e2 = st.columns(2)
        ielts = col_e1.text_input("IELTS", placeholder="e.g., 7.0")
        toefl = col_e2.text_input("TOEFL", placeholder="e.g., 100")
        pref_level = st.selectbox(
            "Preferred Degree Level",
            options=["", "Master's (MSc / MEng / MASc)", "PhD", "Diploma / Certificate"],
        )
        target_program = st.text_input("Preferred Program", placeholder="e.g., Computer Science / AI")
        research_interests = st.text_input("Research Interests", placeholder="e.g., Machine Learning, NLP")
        experience = st.text_input("Relevant Experience", placeholder="e.g., 1 year research assistant")

        st.markdown("---")
        st.markdown(
            "<div class='notice-box'>"
            "<strong>Data Reliability Notice:</strong><br/>"
            "This academic prototype uses a static CPath-derived snapshot of University of Toronto pages "
            "(3,735 indexed chunks). It is <strong>not</strong> an official University of Toronto admissions service, "
            "and retrieved URLs are provenance references—not live-verified policies."
            "</div>",
            unsafe_allow_html=True,
        )

    # -----------------------------------------------------------------------
    # Main Header & Status
    # -----------------------------------------------------------------------
    st.markdown(
        "<div class='hero-card'>"
        "<div class='hero-title'>AI-Powered Graduate Admission Guidance</div>"
        "<div class='hero-subtitle'>Evidence-Aware Multi-Agent Academic Assistant</div>"
        "<span class='kb-badge'>Current Knowledge Base: University of Toronto (3,735 Chunks)</span>"
        "</div>",
        unsafe_allow_html=True,
    )

    if not vs_ok:
        st.error(f"ChromaDB failed to load: {vs_err}")
    elif vs_count != config.expected_document_count:
        st.warning(
            f"ChromaDB loaded {vs_count} documents (expected {config.expected_document_count})."
        )

    if not config.has_valid_api_key:
        st.warning(
            "⚠️ `GEMINI_API_KEY` is not configured in `.env`. Add your key to `.env` and refresh to run live LLM reasoning."
        )

    # -----------------------------------------------------------------------
    # Landing & Question Input
    # -----------------------------------------------------------------------
    st.markdown(
        "Ask about graduate admission requirements, English proficiency, required documents, or "
        "personalized eligibility at the **University of Toronto**. Four cooperating AI agents plan "
        "your query, retrieve diverse passages, verify claim support, and tailor guidance to your profile."
    )

    st.markdown("**Example Questions:**")
    ex_cols = st.columns(len(EXAMPLE_QUESTIONS))
    for i, (label, ex_q) in enumerate(EXAMPLE_QUESTIONS):
        if ex_cols[i].button(label, help=ex_q, use_container_width=True, type="secondary"):
            st.session_state["question_input"] = ex_q

    question = st.text_area(
        "Your Graduate Admission Question",
        key="question_input",
        height=95,
        placeholder="e.g., I completed a BSc in CSE with a 3.4 CGPA. Can I apply for a master's program in AI at the University of Toronto?",
    )

    submit_clicked = st.button("Analyze & Generate Guidance", type="primary", use_container_width=False)

    if submit_clicked:
        if not question.strip():
            st.warning("Please enter a graduate admission question before submitting.")
        elif not config.has_valid_api_key:
            st.error("Cannot run live agents without a valid `GEMINI_API_KEY` in `.env`.")
        elif not vs_ok:
            st.error("Cannot run retrieval because ChromaDB is unavailable.")
        else:
            profile = StudentProfile(
                target_university="University of Toronto",
                previous_degree=prev_degree or None,
                degree_discipline=discipline or None,
                cgpa=cgpa or None,
                gpa_scale=gpa_scale or None,
                institution=institution or None,
                ielts_score=ielts or None,
                toefl_score=toefl or None,
                preferred_degree_level=pref_level or None,
                target_program=target_program or None,
                research_interests=research_interests or None,
                relevant_experience=experience or None,
            )
            st.session_state["last_mode"] = mode

            with st.spinner("Running 4-Agent LangGraph Orchestrator (Plan → Research → Verify → Guide)..."):
                agentic_pipeline = AgenticRAGPipeline(config=config)
                st.session_state["agentic_result"] = agentic_pipeline.run(
                    user_query=question.strip(),
                    student_profile=profile,
                )

            if mode == "Compare: Agentic vs Traditional RAG":
                with st.spinner("Running Traditional RAG Baseline for comparison..."):
                    baseline_pipeline = BaselineRAGPipeline(config=config)
                    st.session_state["baseline_result"] = baseline_pipeline.run(
                        user_query=question.strip(),
                        student_profile=profile,
                    )
            else:
                st.session_state["baseline_result"] = None

    # -----------------------------------------------------------------------
    # Render Results from Session State (no API calls on widget rerenders)
    # -----------------------------------------------------------------------
    agentic_res = st.session_state.get("agentic_result")
    baseline_res = st.session_state.get("baseline_result")

    if agentic_res is not None:
        st.markdown("---")
        if baseline_res is not None:
            tab1, tab2 = st.tabs(["Proposed Agentic RAG (4-Agent)", "Traditional RAG Baseline"])
            with tab1:
                _render_agentic_results(agentic_res)
            with tab2:
                _render_baseline_results(baseline_res)
        else:
            _render_agentic_results(agentic_res)


if __name__ == "__main__":
    main()
