"""Safety-critical tests: they run without an LLM or an embedding model."""
import pytest

from app import actions as act
from app.audit import AuditLog
from app.classifier import ClassificationDecision, combine_confidence, sanitize_category, sanitize_filename
from app.config import settings
from app.scanner import scan_directory
from app.state import Action, PlanStore


@pytest.fixture
def env(tmp_path, monkeypatch):
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    monkeypatch.setattr(settings, "source_dir", src)
    monkeypatch.setattr(settings, "target_dir", out)
    monkeypatch.setattr(settings, "file_operation", "copy")
    return src, out, PlanStore(tmp_path / "plan.json"), AuditLog(tmp_path / "audit.jsonl")


def test_sanitize_category_blocks_traversal():
    assert sanitize_category("../../etc/passwd") == "etc/passwd"
    assert sanitize_category("/abs/Finance\\Invoices") == "abs/Finance/Invoices"
    assert sanitize_category("Ressources Humaines/CVs") == "Ressources Humaines/CVs"
    assert sanitize_category("") == "Unsorted"


def test_sanitize_filename():
    assert sanitize_filename("Facture Mai 2024.pdf", ".pdf") == "facture_mai_2024.pdf"
    assert sanitize_filename("", ".txt") == "document.txt"


def test_destination_cannot_escape_target(env):
    with pytest.raises(ValueError):
        act.resolve_destination("..", "x.txt")


def test_combine_confidence():
    neighbors = [{"doc_id": "a", "score": 0.9}, {"doc_id": "b", "score": 0.8}]
    cats = {"a": "Finance/Invoices", "b": "Finance/Invoices"}
    assert combine_confidence(0.6, "Finance/Invoices", neighbors, cats) == pytest.approx(0.72)
    assert combine_confidence(0.6, "HR", neighbors, cats) == pytest.approx(0.42)


def test_approval_gate_and_copy_execution(env):
    src, out, plan, audit = env
    f = src / "a.txt"
    f.write_text("hello")
    decision = ClassificationDecision(category="Misc", new_filename="a.txt", confidence=0.95, reasoning="test")
    action = plan.propose(act.build_action("id1", str(f), decision))
    assert action.status == "proposed"          # require_approval_for_all=True by default

    with pytest.raises(ValueError):
        act.execute_action(action, plan, audit)  # not approved -> refused

    act.approve(action.action_id, "tester", plan=plan, audit=audit)
    done = act.execute_approved(plan, audit)
    assert done[0].status == "executed"
    assert (out / "Misc" / "a.txt").read_text() == "hello"
    assert f.exists()                            # copy mode keeps the original


def test_collision_gets_suffix_and_undo(env):
    src, out, plan, audit = env
    (out / "Misc").mkdir(parents=True)
    (out / "Misc" / "a.txt").write_text("existing")
    f = src / "a.txt"
    f.write_text("new")
    d = ClassificationDecision(category="Misc", new_filename="a.txt", confidence=0.9, reasoning="t")
    a = plan.propose(act.build_action("id2", str(f), d))
    act.approve(a.action_id, plan=plan, audit=audit)
    executed = act.execute_approved(plan, audit)[0]
    assert executed.destination_path.endswith("a_1.txt")
    assert (out / "Misc" / "a.txt").read_text() == "existing"   # never overwritten

    act.undo_executed(plan, audit)
    assert not (out / "Misc" / "a_1.txt").exists()
    assert (out / "Misc" / "a.txt").exists()


def test_scanner_detects_duplicates(env):
    src, *_ = env
    (src / "x.txt").write_text("same")
    (src / "sub").mkdir()
    (src / "sub" / "y.txt").write_text("same")
    df = scan_directory(src)
    assert len(df) == 2 and df["is_duplicate"].sum() == 1


def test_reproposal_replaces_pending_action(env):
    *_, plan, _ = env
    d = ClassificationDecision(category="A", new_filename="f.txt", confidence=0.5, reasoning="r")
    plan.propose(Action(doc_id="d", source_path="/x", category="A", new_filename="f.txt", confidence=0.5, reasoning="r"))
    plan.propose(Action(doc_id="d", source_path="/x", category="B", new_filename="f.txt", confidence=0.5, reasoning="r"))
    assert [a.category for a in plan.all()] == ["B"]
