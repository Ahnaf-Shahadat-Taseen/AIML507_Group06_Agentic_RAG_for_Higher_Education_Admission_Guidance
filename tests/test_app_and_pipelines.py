"""Tests for configuration, missing API key handling, baseline RAG, and Streamlit app."""

from __future__ import annotations

import importlib

from src.config import AppConfig
from src.pipeline.baseline_rag import BaselineRAGPipeline
from src.utils.llm_client import GeminiClient, LLMConfigurationError


def test_missing_api_key_detected_safely():
    cfg = AppConfig(gemini_api_key="your_gemini_api_key_here")
    assert cfg.has_valid_api_key is False
    client = GeminiClient(cfg)
    assert client.is_configured is False
    try:
        client.generate_text(system_prompt="s", user_prompt="u")
        assert False, "Expected LLMConfigurationError"
    except LLMConfigurationError:
        pass


def test_baseline_rag_handles_missing_api_key_gracefully():
    cfg = AppConfig(gemini_api_key="")
    baseline = BaselineRAGPipeline(config=cfg)
    res = baseline.run("What documents are needed for a master's application at UofT?")
    assert len(res.retrieved_passages) > 0
    assert len(res.errors) == 1
    assert "GEMINI_API_KEY" in res.errors[0]


def test_streamlit_app_imports_cleanly():
    mod = importlib.import_module("app")
    assert hasattr(mod, "main")
    assert len(mod.EXAMPLE_QUESTIONS) == 5
