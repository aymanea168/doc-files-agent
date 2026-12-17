"""Steps 3 & 4 - Embeddings, ChromaDB indexing and semantic retrieval.

Two collections:
- "documents":  chunks of every document's text (to find similar documents)
- "categories": every folder/category known so far (to reuse categories instead of inventing new ones)
"""
import logging
from functools import lru_cache
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import settings

log = logging.getLogger(__name__)


@lru_cache
def get_embeddings():
    # Imported lazily: sentence-transformers/torch is heavy and not needed for e.g. unit tests.
    from langchain_huggingface import HuggingFaceEmbeddings
    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        encode_kwargs={"normalize_embeddings": True},
    )


def _store(name: str):
    from langchain_chroma import Chroma
    return Chroma(
        collection_name=name,
        embedding_function=get_embeddings(),
        persist_directory=str(settings.chroma_dir),
        collection_metadata={"hnsw:space": "cosine"},
    )


@lru_cache
def get_doc_store():
    return _store("documents")


@lru_cache
def get_category_store():
    return _store("categories")


def _clean_metadata(meta: dict) -> dict:
    """Chroma metadata values must be str/int/float/bool (no None, no lists)."""
    clean = {}
    for key, value in meta.items():
        if value is None:
            continue
        if isinstance(value, (list, tuple, set)):
            value = ", ".join(map(str, value))
        if not isinstance(value, (str, int, float, bool)):
            value = str(value)
        clean[key] = value
    return clean


def index_document(doc_id: str, text: str, metadata: dict) -> int:
    """Chunk, embed and store a document. Re-indexing the same doc_id replaces its old chunks."""
    store = get_doc_store()
    try:
        store.delete(where={"doc_id": doc_id})
    except Exception:
        pass
    splitter = RecursiveCharacterTextSplitter(chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap)
    chunks = splitter.split_text(text) or [metadata.get("name", doc_id)]
    meta = _clean_metadata({**metadata, "doc_id": doc_id})
    docs = [Document(page_content=c, metadata={**meta, "chunk": i}) for i, c in enumerate(chunks)]
    store.add_documents(docs, ids=[f"{doc_id}:{i}" for i in range(len(chunks))])
    return len(chunks)


def similar_documents(query: str, k: int | None = None, exclude_doc_id: str | None = None) -> list[dict]:
    """Top-k documents (not chunks) most similar to the query, best chunk score per document."""
    k = k or settings.similar_docs_k
    try:
        results = get_doc_store().similarity_search_with_score(query, k=k * 4)
    except Exception as exc:
        log.warning("Similarity search failed: %s", exc)
        return []
    best: dict[str, dict] = {}
    for doc, distance in results:
        score = 1.0 - float(distance)  # cosine distance -> cosine similarity
        did = doc.metadata.get("doc_id")
        if not did or did == exclude_doc_id:
            continue
        if did not in best or score > best[did]["score"]:
            best[did] = {
                "doc_id": did,
                "name": doc.metadata.get("name"),
                "score": round(float(score), 3),
                "excerpt": doc.page_content[:200],
            }
    return sorted(best.values(), key=lambda d: -d["score"])[:k]


def upsert_category(path: str, description: str = "") -> None:
    store = get_category_store()
    if store.get(ids=[path])["ids"]:
        return  # keep the first description; categories are stable
    store.add_texts([f"{path} - {description}".strip(" -")], metadatas=[{"path": path}], ids=[path])


def search_categories(query: str, k: int | None = None) -> list[dict]:
    k = k or settings.category_k
    try:
        results = get_category_store().similarity_search_with_score(query, k=k)
    except Exception:
        return []
    return [{"path": d.metadata["path"], "score": round(1.0 - float(dist), 3)} for d, dist in results]


def seed_categories_from_target(max_depth: int = 2) -> int:
    """Existing folders in the target tree are categories the agent should reuse."""
    root = Path(settings.target_dir)
    if not root.exists():
        return 0
    count = 0
    for folder in root.rglob("*"):
        if folder.is_dir():
            rel = folder.relative_to(root)
            if len(rel.parts) <= max_depth and not rel.parts[0].startswith("_"):
                upsert_category(rel.as_posix(), "existing folder")
                count += 1
    return count


def reset_index() -> None:
    for getter in (get_doc_store, get_category_store):
        try:
            getter().delete_collection()
        except Exception:
            pass
        getter.cache_clear()
