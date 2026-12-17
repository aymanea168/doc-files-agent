"""Text extraction for the supported file types."""
import logging
import re
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)


def extract_text(path: Path | str, max_chars: int | None = None) -> str:
    path = Path(path)
    ext = path.suffix.lower()
    try:
        if ext in {".txt", ".md", ".json", ".html", ".htm"}:
            text = path.read_text(encoding="utf-8", errors="ignore")
            if ext in {".html", ".htm"}:
                text = re.sub(r"<[^>]+>", " ", text)
        elif ext == ".pdf":
            from pypdf import PdfReader
            reader = PdfReader(str(path))
            text = "\n".join((page.extract_text() or "") for page in reader.pages)
        elif ext == ".docx":
            import docx
            document = docx.Document(str(path))
            parts = [p.text for p in document.paragraphs]
            for table in document.tables:
                for row in table.rows:
                    parts.append(" | ".join(cell.text for cell in row.cells))
            text = "\n".join(parts)
        elif ext == ".csv":
            text = pd.read_csv(path, nrows=50).to_string()
        elif ext in {".xlsx", ".xls"}:
            sheets = pd.read_excel(path, sheet_name=None, nrows=30)
            text = "\n\n".join(f"[Sheet {name}]\n{df.to_string()}" for name, df in sheets.items())
        else:
            text = ""
    except Exception as exc:  # corrupted or encrypted files must not stop the run
        log.warning("Could not extract text from %s: %s", path, exc)
        text = ""

    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text[:max_chars] if max_chars else text
