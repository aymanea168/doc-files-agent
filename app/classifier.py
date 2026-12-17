"""Step 5 - Decide the classification and destination of a document.

The LLM decides, but with retrieved evidence (RAG): similar documents and their categories,
plus the closest existing categories. Its output is then sanitised and its confidence is
cross-checked against the neighbours' categories.
"""
import re
import unicodedata
from pathlib import Path

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from .analyzer import DocumentAnalysis
from .llm import get_llm


class ClassificationDecision(BaseModel):
    category: str = Field(description="Destination folder, 1-2 levels, Title Case, '/' separator")
    new_filename: str = Field(description="lowercase snake_case file name WITHOUT extension")
    confidence: float = Field(description="Honest confidence between 0.0 and 1.0")
    reasoning: str = Field(description="1-3 sentences citing the evidence used")


SYSTEM = """You are the decision step of a document-organisation agent. Choose the single best destination folder.
Rules:
1. Prefer an EXISTING category when it fits reasonably well. Create a new one only if none fits.
   Consistency across the whole collection matters more than precision for one file.
2. Similar documents are strong evidence: if most close neighbours share a category, follow it
   unless the content clearly contradicts it.
3. category: 1-2 levels, Title Case, '/' separator. Never absolute paths, never '..'.
4. new_filename: lowercase snake_case, descriptive, no extension.
5. confidence: 0.0-1.0. Lower it when the document is ambiguous or empty, or when the evidence conflicts.
6. reasoning: 1-3 sentences citing the evidence you used (content, neighbours, existing categories)."""

HUMAN = """Document: {name} (currently in folder '{folder}')
Analysis:
- type: {document_type}
- summary: {summary}
- topics: {topics}
- suggested category: {suggested_category}
- suggested filename: {suggested_filename}

Most similar documents (similarity -> category):
{neighbors}

Closest existing categories (similarity):
{categories}"""

PROMPT = ChatPromptTemplate.from_messages([("system", SYSTEM), ("human", HUMAN)])


# ---------- sanitisation (never trust LLM output with file paths) ----------

def _ascii(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()


def sanitize_category(category: str, max_depth: int = 3) -> str:
    parts = []
    for part in re.split(r"[\\/]+", _ascii(category or "")):
        part = re.sub(r"[^A-Za-z0-9 _&\-]", "", part).strip(" .")
        if part and part not in {".", ".."}:
            parts.append(part[:60])
    return "/".join(parts[:max_depth]) or "Unsorted"


def sanitize_filename(name: str, extension: str) -> str:
    stem = _ascii(name or "")
    if extension and stem.lower().endswith(extension.lower()):
        stem = stem[: -len(extension)]
    stem = re.sub(r"[^a-z0-9_\-]+", "_", stem.lower()).strip("_-")[:100] or "document"
    return f"{stem}{extension.lower()}"


def combine_confidence(llm_confidence: float, category: str, neighbors: list[dict],
                       neighbor_categories: dict[str, str], min_similarity: float = 0.5) -> float:
    """70% LLM self-assessment + 30% agreement with the categories of genuinely similar documents."""
    llm_confidence = min(max(float(llm_confidence), 0.0), 1.0)
    voters = [n for n in neighbors if n["score"] >= min_similarity and neighbor_categories.get(n["doc_id"])]
    if not voters:
        return round(llm_confidence, 3)
    agreement = sum(neighbor_categories[n["doc_id"]].lower() == category.lower() for n in voters) / len(voters)
    return round(0.7 * llm_confidence + 0.3 * agreement, 3)


# ---------- decision ----------

def classify_document(name: str, folder: str, extension: str, analysis: DocumentAnalysis,
                      neighbors: list[dict], neighbor_categories: dict[str, str],
                      categories: list[dict]) -> ClassificationDecision:
    neighbor_lines = "\n".join(
        f"- {n['name']} ({n['score']}) -> {neighbor_categories.get(n['doc_id'], 'not classified yet')}"
        for n in neighbors
    ) or "- none"
    category_lines = "\n".join(f"- {c['path']} ({c['score']})" for c in categories) or "- none yet"

    chain = PROMPT | get_llm().with_structured_output(ClassificationDecision)
    try:
        decision = chain.invoke({
            "name": name, "folder": folder,
            "document_type": analysis.document_type, "summary": analysis.summary,
            "topics": ", ".join(analysis.topics), "suggested_category": analysis.suggested_category,
            "suggested_filename": analysis.suggested_filename,
            "neighbors": neighbor_lines, "categories": category_lines,
        })
    except Exception as exc:  # fall back to the analysis step's own suggestion, flagged as low confidence
        decision = ClassificationDecision(
            category=analysis.suggested_category, new_filename=analysis.suggested_filename,
            confidence=0.3, reasoning=f"Decision step failed ({exc.__class__.__name__}); used the analysis suggestion.",
        )

    decision.category = sanitize_category(decision.category)
    decision.new_filename = sanitize_filename(decision.new_filename or Path(name).stem, extension)
    decision.confidence = combine_confidence(decision.confidence, decision.category, neighbors, neighbor_categories)
    return decision
