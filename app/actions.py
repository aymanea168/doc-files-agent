"""Step 6 - Safe execution of file actions, with human validation and undo.

Safety rules:
- The agent only PROPOSES actions; files are touched only for actions with status 'approved'.
- Destinations are resolved and must stay inside target_dir (no path traversal).
- Nothing is ever deleted from the source; duplicates are quarantined for human review.
- Name collisions get a numeric suffix instead of overwriting.
- Every execution records what it did, so it can be undone.
"""
import shutil
from pathlib import Path

from .audit import AuditLog, get_audit
from .classifier import ClassificationDecision, sanitize_category, sanitize_filename
from .config import settings
from .state import Action, PlanStore, get_plan


def needs_approval(confidence: float, action_type: str = "organize") -> bool:
    if action_type != "organize" or settings.require_approval_for_all:
        return True
    return confidence < settings.auto_approve_min_confidence


def build_action(doc_id: str, source_path: str, decision: ClassificationDecision,
                 action_type: str = "organize") -> Action:
    requires = needs_approval(decision.confidence, action_type)
    return Action(
        doc_id=doc_id, source_path=source_path, category=decision.category,
        new_filename=decision.new_filename, confidence=decision.confidence, reasoning=decision.reasoning,
        action_type=action_type, requires_approval=requires,
        status="proposed" if requires else "approved",
        decided_by=None if requires else "auto-policy",
    )


def resolve_destination(category: str, filename: str) -> Path:
    base = Path(settings.target_dir).resolve()
    dest = (base / category / filename).resolve()
    if base not in dest.parents:
        raise ValueError(f"Destination escapes the target directory: {dest}")
    return dest


def unique_path(path: Path) -> Path:
    if not path.exists():
        return path
    for i in range(1, 10_000):
        candidate = path.with_name(f"{path.stem}_{i}{path.suffix}")
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"Could not find a free name for {path}")


# ---------- human validation ----------

def approve(action_id: str, reviewer: str = "human", category: str | None = None,
            new_filename: str | None = None, plan: PlanStore | None = None, audit: AuditLog | None = None) -> Action:
    plan, audit = plan or get_plan(), audit or get_audit()
    action = plan.get(action_id)
    if action is None:
        raise KeyError(action_id)
    if action.status not in ("proposed", "rejected"):
        raise ValueError(f"Action {action_id} is '{action.status}' and cannot be approved")
    changes = {"status": "approved", "decided_by": reviewer}
    if category:
        changes["category"] = sanitize_category(category)
        changes["reasoning"] = action.reasoning + f" [Category overridden by {reviewer}]"
    if new_filename:
        changes["new_filename"] = sanitize_filename(new_filename, Path(action.source_path).suffix)
    action = plan.update(action_id, **changes)
    audit.log("approved", action_id=action_id, reviewer=reviewer, category=action.category,
              new_filename=action.new_filename, overridden=bool(category or new_filename))
    return action


def reject(action_id: str, reviewer: str = "human", plan: PlanStore | None = None,
           audit: AuditLog | None = None) -> Action:
    plan, audit = plan or get_plan(), audit or get_audit()
    action = plan.update(action_id, status="rejected", decided_by=reviewer)
    audit.log("rejected", action_id=action_id, reviewer=reviewer)
    return action


# ---------- execution ----------

def execute_action(action: Action, plan: PlanStore | None = None, audit: AuditLog | None = None) -> Action:
    plan, audit = plan or get_plan(), audit or get_audit()
    if action.status != "approved":
        raise ValueError(f"Action {action.action_id} is not approved (status={action.status})")
    try:
        src = Path(action.source_path)
        if not src.exists():
            raise FileNotFoundError(f"Source file no longer exists: {src}")
        dest = unique_path(resolve_destination(action.category, action.new_filename))
        if not dest.parent.exists():
            dest.parent.mkdir(parents=True)
            audit.log("folder_created", path=str(dest.parent), action_id=action.action_id)
        operation = settings.file_operation
        if operation == "move":
            shutil.move(str(src), str(dest))
        else:
            shutil.copy2(src, dest)
        audit.log("file_" + ("moved" if operation == "move" else "copied"),
                  action_id=action.action_id, source=str(src), destination=str(dest))
        return plan.update(action.action_id, status="executed", destination_path=str(dest),
                           operation=operation, error=None)
    except Exception as exc:
        audit.log("execution_failed", action_id=action.action_id, error=str(exc))
        return plan.update(action.action_id, status="failed", error=str(exc))


def execute_approved(plan: PlanStore | None = None, audit: AuditLog | None = None) -> list[Action]:
    plan = plan or get_plan()
    return [execute_action(a, plan, audit) for a in plan.all("approved")]


def undo_executed(plan: PlanStore | None = None, audit: AuditLog | None = None) -> list[Action]:
    """Revert executed actions: moves go back to their source, copies are removed."""
    plan, audit = plan or get_plan(), audit or get_audit()
    undone = []
    for action in plan.all("executed"):
        dest, src = Path(action.destination_path), Path(action.source_path)
        try:
            if action.operation == "move":
                src.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(dest), str(unique_path(src)))
            elif dest.exists():
                dest.unlink()  # only ever our own copy inside target_dir
            undone.append(plan.update(action.action_id, status="undone"))
            audit.log("undone", action_id=action.action_id)
        except Exception as exc:
            audit.log("undo_failed", action_id=action.action_id, error=str(exc))
    _remove_empty_dirs(Path(settings.target_dir))
    return undone


def _remove_empty_dirs(root: Path) -> None:
    if not root.exists():
        return
    for folder in sorted((p for p in root.rglob("*") if p.is_dir()), key=lambda p: len(p.parts), reverse=True):
        if not any(folder.iterdir()):
            folder.rmdir()
