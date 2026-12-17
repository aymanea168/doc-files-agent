"""Step 7 - Audit trail (append-only JSONL) and human-readable audit report."""
import json
import threading
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import pandas as pd

from .config import settings
from .state import Action, now


class AuditLog:
    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()

    def log(self, event: str, **data) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps({"ts": now(), "event": event, **data}, ensure_ascii=False, default=str)
        with self._lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def read(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [json.loads(l) for l in self.path.read_text(encoding="utf-8").splitlines() if l.strip()]


@lru_cache
def get_audit() -> AuditLog:
    return AuditLog(settings.audit_path)


def build_report(actions: list[Action], write: bool = True) -> str:
    """Markdown report explaining every decision; also writes a CSV for spreadsheet review."""
    if not actions:
        return "# Audit report\n\nNo actions in the plan yet.\n"

    df = pd.DataFrame([{
        "action_id": a.action_id,
        "file": Path(a.source_path).name,
        "source": a.source_path,
        "destination": a.destination_path or f"{a.category}/{a.new_filename}",
        "category": a.category,
        "type": a.action_type,
        "confidence": a.confidence,
        "status": a.status,
        "decided_by": a.decided_by or "",
        "reasoning": a.reasoning,
        "error": a.error or "",
    } for a in actions]).sort_values(["category", "file"])

    low = df[df["confidence"] < settings.low_confidence_threshold]
    lines = [
        "# Document organisation - audit report",
        f"_Generated {datetime.now():%Y-%m-%d %H:%M}, file operation mode: `{settings.file_operation}`_",
        "",
        "## Summary",
        f"- Actions: **{len(df)}**, average confidence: **{df['confidence'].mean():.2f}**",
        f"- Low confidence (< {settings.low_confidence_threshold}): **{len(low)}**",
        "",
        df["status"].value_counts().rename_axis("status").reset_index(name="count").to_markdown(index=False),
        "",
        "## Categories",
        df["category"].value_counts().rename_axis("category").reset_index(name="files").to_markdown(index=False),
        "",
    ]
    if len(low):
        lines += ["## Needs attention (low confidence)",
                  low[["file", "category", "confidence", "reasoning"]].to_markdown(index=False), ""]
    lines += ["## Decision details"]
    for _, r in df.iterrows():
        lines += [
            f"### {r.file}  ->  `{r.destination}`",
            f"- status: **{r.status}**{' by ' + r.decided_by if r.decided_by else ''} | "
            f"confidence: {r.confidence:.2f} | type: {r.type} | id: `{r.action_id}`",
            f"- reasoning: {r.reasoning}",
        ]
        if r.error:
            lines.append(f"- error: {r.error}")
        lines.append("")
    report = "\n".join(lines)

    if write:
        settings.reports_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        (settings.reports_dir / f"report_{stamp}.md").write_text(report, encoding="utf-8")
        df.to_csv(settings.reports_dir / f"report_{stamp}.csv", index=False)
    return report
