"""High-level entrypoint for the proposed four-agent Agentic RAG system."""

from __future__ import annotations

from typing import Optional

from src.config import AppConfig, get_config
from src.models.schemas import AgenticRAGResponse, StudentProfile
from src.orchestrator import AdmissionOrchestrator
from src.retrieval.vector_store import VectorStoreService
from src.utils.llm_client import GeminiClient


class AgenticRAGPipeline:
    """Facade around AdmissionOrchestrator for UI and evaluation scripts."""

    def __init__(
        self,
        config: Optional[AppConfig] = None,
        llm_client: Optional[GeminiClient] = None,
        vector_store: Optional[VectorStoreService] = None,
    ) -> None:
        self.orchestrator = AdmissionOrchestrator(
            config=config or get_config(),
            llm_client=llm_client,
            vector_store=vector_store,
        )

    def run(
        self,
        user_query: str,
        student_profile: Optional[StudentProfile] = None,
        conversation_context: str = "",
        max_retries: Optional[int] = None,
    ) -> AgenticRAGResponse:
        return self.orchestrator.run(
            user_query=user_query,
            student_profile=student_profile,
            conversation_context=conversation_context,
            max_retries=max_retries,
        )
