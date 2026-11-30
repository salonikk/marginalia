import psycopg
from pydantic import BaseModel, ConfigDict

from marginalia.embed import Embedder
from marginalia.models import Chunk
from marginalia.retrieval.bm25 import BM25Index
from marginalia.retrieval.chunks import load_chunks
from marginalia.retrieval.filters import SearchFilters
from marginalia.retrieval.fusion import rrf
from marginalia.retrieval.vector import vector_search

# Results each retriever contributes to the fusion, or k if larger.
CANDIDATES = 20


class SearchHit(BaseModel):
    model_config = ConfigDict(frozen=True)
    chunk: Chunk
    score: float
    bm25_rank: int | None
    vector_rank: int | None


def hybrid_search(
    conn: psycopg.Connection, embedder: Embedder, query: str, filters: SearchFilters, k: int = 5
) -> list[SearchHit]:
    """The top k chunks from BM25 and vector search merged by RRF, with each one's ranks."""
    candidates = max(CANDIDATES, k)
    bm25 = BM25Index(load_chunks(conn, filters)).search(query, candidates)
    vector = vector_search(conn, embedder.embed_query(query), filters, candidates)
    bm25_ranks = {chunk.id: rank for rank, (chunk, _) in enumerate(bm25, start=1)}
    vector_ranks = {chunk.id: rank for rank, (chunk, _) in enumerate(vector, start=1)}
    chunks = {chunk.id: chunk for chunk, _ in bm25 + vector}
    return [
        SearchHit(
            chunk=chunks[id],
            score=score,
            bm25_rank=bm25_ranks.get(id),
            vector_rank=vector_ranks.get(id),
        )
        for id, score in rrf([list(bm25_ranks), list(vector_ranks)])[:k]
    ]
