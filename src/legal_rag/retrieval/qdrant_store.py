from dataclasses import dataclass
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

from legal_rag.ingestion.chunker import LegalChunk


@dataclass
class RetrievedChunk:
    """A retrieved chunk with similarity score, citation, and metadata."""

    score: float
    chunk_id: str
    text: str
    citation: str
    metadata: dict


class QdrantVectorStore:
    """Qdrant vector database wrapper supporting local disk storage or remote server."""

    def __init__(
        self,
        collection_name: str,
        mode: str = "local",
        path: str | Path = "qdrant_storage",
        url: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self.collection_name = collection_name
        if mode == "local":
            storage_path = Path(path)
            storage_path.mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=str(storage_path))
        elif mode == "remote":
            if not url:
                raise ValueError("Cần cấu hình `qdrant.url` khi `qdrant.mode = 'remote'`.")
            self.client = QdrantClient(url=url, api_key=api_key)
        else:
            raise ValueError(f"Unsupported qdrant.mode: {mode}")

    def ensure_collection(self, vector_size: int, recreate: bool = False) -> None:
        """Create the Qdrant collection if missing, or recreate it when requested."""
        exists = self.client.collection_exists(self.collection_name)
        if exists and recreate:
            self.client.delete_collection(self.collection_name)
            exists = False

        if not exists:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
            )

    def upsert_chunks(
        self,
        chunks: list[LegalChunk],
        embeddings: np.ndarray,
        batch_size: int = 128,
    ) -> None:
        """Upsert chunk vectors and metadata payloads into Qdrant in batches."""
        if len(chunks) != len(embeddings):
            raise ValueError("Số lượng chunks và embeddings phải bằng nhau.")

        for start in range(0, len(chunks), batch_size):
            batch_chunks = chunks[start : start + batch_size]
            batch_vecs = embeddings[start : start + batch_size]
            points = [
                PointStruct(
                    id=chunk.chunk_id,
                    vector=vec.tolist(),
                    payload=chunk.to_payload(),
                )
                for chunk, vec in zip(batch_chunks, batch_vecs)
            ]
            self.client.upsert(collection_name=self.collection_name, points=points)

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
        legal_type: str | None = None,
        year: str | None = None,
        score_threshold: float | None = None,
    ) -> list[RetrievedChunk]:
        """Query top-k similar chunks with optional metadata filters."""
        if not self.client.collection_exists(self.collection_name):
            raise RuntimeError(
                f"Collection '{self.collection_name}' chưa tồn tại. Hãy chạy `python ingest.py` trước."
            )

        conditions: list[FieldCondition] = []
        if legal_type:
            conditions.append(FieldCondition(key="legal_type", match=MatchValue(value=legal_type)))
        if year:
            conditions.append(FieldCondition(key="year", match=MatchValue(value=str(year))))

        query_filter = Filter(must=conditions) if conditions else None
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector.tolist(),
            limit=top_k,
            query_filter=query_filter,
            score_threshold=score_threshold,
            with_payload=True,
        )

        results: list[RetrievedChunk] = []
        for point in response.points:
            payload = dict(point.payload or {})
            text = str(payload.get("text_with_context") or "")
            citation = str(payload.get("citation") or payload.get("document_number") or "Nguồn")
            results.append(
                RetrievedChunk(
                    score=float(point.score),
                    chunk_id=str(point.id),
                    text=text,
                    citation=citation,
                    metadata=payload,
                )
            )
        return results

    def count(self) -> int:
        if not self.client.collection_exists(self.collection_name):
            return 0
        return int(self.client.count(collection_name=self.collection_name).count)

    def close(self) -> None:
        self.client.close()
