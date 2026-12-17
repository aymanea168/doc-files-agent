"""Step 2 - Read and analyse document content with the LLM (structured output)."""
import logging

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from .llm import get_llm

log = logging.getLogger(__name__)


class DocumentAnalysis(BaseModel):
    summary: str = Field(description="2-3 sentence factual summary of the document")
    document_type: str = Field(description="e.g. invoice, contract, resume, report, meeting notes, presentation")
    topics: list[str] = Field(default_factory=list, description="3-6 key topics or entities")
    suggested_category: str = Field(description="Folder path of 1-2 levels in Title Case, e.g. 'Finance/Invoices'")
    suggested_filename: str = Field(description="lowercase snake_case descriptive name, no extension")
    language: str = Field(default="unknown", description="Main language of the document")
    document_date: str | None = Field(default=None, description="Main date of the document (YYYY-MM-DD) if clear")


SYSTEM = """You are a meticulous records manager. You analyse ONE document and describe it so it can be filed.
Rules:
- Use only the provided file name and content. Do not invent facts.
- suggested_category: 1-2 levels in Title Case separated by '/', e.g. 'Finance/Invoices', 'HR/Resumes',
  'Legal/Contracts', 'Projects/<Project Name>'. Use generic, reusable categories.
- suggested_filename: lowercase snake_case, max 8 words, no extension; prefix with the document date
  (YYYY-MM-DD or YYYY-MM) when one is clearly the document's date.
- If the content is empty or unreadable, infer from the file name and say so in the summary."""

HUMAN = """File name: {name}
Current folder: {folder}

Content (may be truncated):
<<<
{content}
>>>"""

PROMPT = ChatPromptTemplate.from_messages([("system", SYSTEM), ("human", HUMAN)])


def analyze_document(name: str, folder: str, content: str, retries: int = 1) -> DocumentAnalysis:
    chain = PROMPT | get_llm().with_structured_output(DocumentAnalysis)
    payload = {"name": name, "folder": folder, "content": content or "(no extractable text)"}
    for attempt in range(retries + 1):
        try:
            return chain.invoke(payload)
        except Exception as exc:  # small local models occasionally return malformed JSON
            log.warning("Analysis attempt %d failed for %s: %s", attempt + 1, name, exc)

    # Last-resort fallback: never crash the run, but make the uncertainty visible downstream.
    return DocumentAnalysis(
        summary=f"Automatic analysis failed; classified from file name only ({name}).",
        document_type="unknown",
        topics=[],
        suggested_category="Unsorted",
        suggested_filename=name.rsplit(".", 1)[0],
    )
