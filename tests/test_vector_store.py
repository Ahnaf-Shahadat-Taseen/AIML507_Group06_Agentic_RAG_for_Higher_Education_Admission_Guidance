"""Unit & integration tests for the existing ChromaDB vector store and embeddings."""

from __future__ import annotations

from src.retrieval.vector_store import VectorStoreService, _parse_list_metadata


def test_parse_list_metadata_variants():
    assert _parse_list_metadata(["a", "b"]) == ["a", "b"]
    assert _parse_list_metadata('["graduate", "undergraduate"]') == ["graduate", "undergraduate"]
    assert _parse_list_metadata("graduate, admission") == ["graduate", "admission"]
    assert _parse_list_metadata(None) == []


def test_chromadb_loads_exact_3735_documents():
    vs = VectorStoreService()
    count = vs.get_collection_count()
    assert count == 3735, f"Expected 3735 documents in toronto_admission_rag, got {count}"


def test_query_embedding_dimension_is_384():
    vs = VectorStoreService()
    vec = vs.embed_query("University of Toronto Master of Science in Computer Science")
    assert len(vec) == 384


def test_semantic_retrieval_and_provenance_preservation():
    vs = VectorStoreService()
    hits = vs.search_raw("University of Toronto Master of Visual Studies admission requirements", top_k=5)
    assert len(hits) == 5
    for p in hits:
        assert p.chunk_id
        assert p.source_url.startswith("http")
        assert p.university == "University of Toronto"
        assert p.document_text.strip()
        assert 0.0 <= p.similarity_score <= 1.0


def test_diversity_aware_retrieval_limits_answer_redundancy():
    vs = VectorStoreService()
    diverse, total_scanned = vs.search_diverse(
        queries=[
            "University of Toronto graduate admission requirements",
            "University of Toronto English language proficiency IELTS TOEFL",
        ],
        per_query_k=15,
        max_final=10,
        max_per_answer_id=2,
        max_per_source_url=3,
    )
    assert total_scanned > 0
    assert len(diverse) <= 10
    answer_counts = {}
    for p in diverse:
        key = p.answer_id or p.chunk_id
        answer_counts[key] = answer_counts.get(key, 0) + 1
    assert all(c <= 2 for c in answer_counts.values())
