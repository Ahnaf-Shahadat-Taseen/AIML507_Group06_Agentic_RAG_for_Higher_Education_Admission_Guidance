"""ChromaDB persistent vector store and SentenceTransformer query encoder."""

from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import chromadb
from sentence_transformers import SentenceTransformer

from src.config import AppConfig, get_config
from src.models.schemas import RetrievedPassage

logger = logging.getLogger(__name__)


def _parse_list_metadata(value: Any) -> List[str]:
    """Safely parse metadata fields that may be stored as list, JSON string, or CSV."""
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v) for v in value]
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return []
        if stripped.startswith("["):
            try:
                loaded = json.loads(stripped)
                if isinstance(loaded, list):
                    return [str(v) for v in loaded]
            except json.JSONDecodeError:
                pass
        return [part.strip() for part in stripped.split(",") if part.strip()]
    return [str(value)]


@lru_cache(maxsize=2)
def _load_embedding_model(model_name: str) -> SentenceTransformer:
    """Cache the SentenceTransformer model on CPU."""
    logger.info("Loading embedding model: %s", model_name)
    return SentenceTransformer(model_name, device="cpu")


@lru_cache(maxsize=2)
def _load_chroma_collection(chroma_dir: str, collection_name: str):
    """Cache the ChromaDB PersistentClient and collection."""
    logger.info("Connecting to ChromaDB at %s (collection=%s)", chroma_dir, collection_name)
    client = chromadb.PersistentClient(path=chroma_dir)
    return client.get_collection(name=collection_name)


class VectorStoreService:
    """Read-only wrapper around the pre-indexed ChromaDB admission collection."""

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        self.config = config or get_config()
        self._chroma_path = str(Path(self.config.chroma_db_dir).resolve())

    @property
    def embedding_model(self) -> SentenceTransformer:
        return _load_embedding_model(self.config.embedding_model_name)

    @property
    def collection(self):
        return _load_chroma_collection(
            self._chroma_path, self.config.chroma_collection_name
        )

    def get_collection_count(self) -> int:
        """Return the number of indexed chunks in the ChromaDB collection."""
        return int(self.collection.count())

    def embed_query(self, query: str) -> List[float]:
        """Embed a single query using normalized 384-d all-MiniLM-L6-v2 vectors."""
        vec = self.embedding_model.encode(
            query, normalize_embeddings=True, convert_to_numpy=True
        )
        return vec.tolist()

    def search_raw(
        self,
        query: str,
        top_k: int = 10,
        where: Optional[Dict[str, Any]] = None,
    ) -> List[RetrievedPassage]:
        """Perform a single semantic similarity search against ChromaDB."""
        if not query.strip():
            return []
        query_embedding = self.embed_query(query)
        kwargs: Dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": top_k,
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where

        results = self.collection.query(**kwargs)
        ids = (results.get("ids") or [[]])[0]
        docs = (results.get("documents") or [[]])[0]
        metas = (results.get("metadatas") or [[]])[0]
        dists = (results.get("distances") or [[]])[0]

        passages: List[RetrievedPassage] = []
        for idx, doc_text in enumerate(docs):
            meta = metas[idx] if idx < len(metas) and metas[idx] else {}
            dist = float(dists[idx]) if idx < len(dists) else 1.0
            chunk_id = str(meta.get("chunk_id") or (ids[idx] if idx < len(ids) else f"idx_{idx}"))
            sim = max(0.0, min(1.0, 1.0 - dist))
            passages.append(
                RetrievedPassage(
                    chunk_id=chunk_id,
                    source_id=str(meta.get("source_id", "")),
                    answer_id=str(meta.get("answer_id", "")),
                    source_url=str(meta.get("source_url", "")),
                    university=str(meta.get("university", "University of Toronto")),
                    document_text=str(doc_text or ""),
                    distance=round(dist, 4),
                    similarity_score=round(sim, 4),
                    scope_categories=_parse_list_metadata(meta.get("scope_categories")),
                    program_types=_parse_list_metadata(meta.get("program_types")),
                    page_types=_parse_list_metadata(meta.get("page_types")),
                )
            )
        return passages

    def search_diverse(
        self,
        queries: Sequence[str],
        per_query_k: int = 15,
        max_final: int = 12,
        max_per_answer_id: int = 2,
        max_per_source_url: int = 3,
    ) -> tuple[List[RetrievedPassage], int]:
        """Run multi-query retrieval with diversity-aware deduplication.

        Returns (deduplicated_passages, total_raw_candidates_scanned).
        """
        by_chunk_id: Dict[str, RetrievedPassage] = {}
        total_scanned = 0

        for q in queries:
            q_clean = q.strip()
            if not q_clean:
                continue
            hits = self.search_raw(q_clean, top_k=per_query_k)
            total_scanned += len(hits)
            for p in hits:
                existing = by_chunk_id.get(p.chunk_id)
                if existing is None or p.distance < existing.distance:
                    by_chunk_id[p.chunk_id] = p

        # Sort by best (lowest) semantic distance
        sorted_candidates = sorted(by_chunk_id.values(), key=lambda x: x.distance)

        selected: List[RetrievedPassage] = []
        answer_counts: Dict[str, int] = {}
        url_counts: Dict[str, int] = {}

        for p in sorted_candidates:
            ans_key = p.answer_id or p.chunk_id
            url_key = p.source_url or p.chunk_id
            if answer_counts.get(ans_key, 0) >= max_per_answer_id:
                continue
            if url_counts.get(url_key, 0) >= max_per_source_url:
                continue
            selected.append(p)
            answer_counts[ans_key] = answer_counts.get(ans_key, 0) + 1
            url_counts[url_key] = url_counts.get(url_key, 0) + 1
            if len(selected) >= max_final:
                break

        return selected, total_scanned


@lru_cache(maxsize=1)
def get_vector_store() -> VectorStoreService:
    """Return a cached VectorStoreService instance."""
    return VectorStoreService()
