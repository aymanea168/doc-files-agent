"""Persistent state: the action plan (what the agent wants to do) and the analysis cache.

Both are small JSON files written atomically, so a crash never leaves a half-written plan.
"""
import json
import threading
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

from .config import settings

PENDING = ("proposed", "approved", "rejected")


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _atomic_write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    tmp.replace(path)


@dataclass
class Action:
    """One file operation proposed by the agent. Nothing touches the disk until status == 'executed'."""
    doc_id: str
    source_path: str
    category: str
    new_filename: str
    confidence: float
    reasoning: str
    action_type: str = "organize"          # organize | quarantine_duplicate
    status: str = "proposed"               # proposed | approved | rejected | executed | failed | undone
    requires_approval: bool = True
    decided_by: str | None = None          # auto-policy | <reviewer name>
    destination_path: str | None = None
    operation: str | None = None           # copy | move (recorded at execution, needed for undo)
    error: str | None = None
    action_id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])
    created_at: str = field(default_factory=now)
    updated_at: str = field(default_factory=now)


class PlanStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.RLock()

    def _read(self) -> dict[str, Action]:
        if not self.path.exists():
            return {}
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        return {a["action_id"]: Action(**a) for a in raw}

    def _write(self, actions: dict[str, Action]) -> None:
        _atomic_write(self.path, [asdict(a) for a in actions.values()])

    def all(self, status: str | None = None) -> list[Action]:
        with self._lock:
            actions = list(self._read().values())
        return [a for a in actions if status is None or a.status == status]

    def get(self, action_id: str) -> Action | None:
        with self._lock:
            return self._read().get(action_id)

    def executed_doc_ids(self) -> set[str]:
        return {a.doc_id for a in self.all("executed")}

    def propose(self, action: Action) -> Action:
        """Add an action, replacing any not-yet-executed action for the same document (idempotent re-runs)."""
        with self._lock:
            actions = self._read()
            for key, existing in list(actions.items()):
                if existing.doc_id == action.doc_id and existing.status in PENDING:
                    del actions[key]
            actions[action.action_id] = action
            self._write(actions)
        return action

    def update(self, action_id: str, **changes) -> Action:
        with self._lock:
            actions = self._read()
            if action_id not in actions:
                raise KeyError(f"Unknown action {action_id}")
            action = actions[action_id]
            for key, value in changes.items():
                setattr(action, key, value)
            action.updated_at = now()
            self._write(actions)
            return action

    def clear(self) -> None:
        with self._lock:
            self._write({})


class AnalysisCache:
    """doc_id (content hash) -> file info + LLM analysis. Avoids paying the LLM again for unchanged files."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.RLock()

    def all(self) -> dict[str, dict]:
        with self._lock:
            if not self.path.exists():
                return {}
            return json.loads(self.path.read_text(encoding="utf-8"))

    def get(self, doc_id: str) -> dict | None:
        return self.all().get(doc_id)

    def set(self, doc_id: str, entry: dict) -> None:
        with self._lock:
            data = self.all()
            data[doc_id] = entry
            _atomic_write(self.path, data)

    def clear(self) -> None:
        with self._lock:
            _atomic_write(self.path, {})


@lru_cache
def get_plan() -> PlanStore:
    return PlanStore(settings.plan_path)


@lru_cache
def get_cache() -> AnalysisCache:
    return AnalysisCache(settings.cache_path)
