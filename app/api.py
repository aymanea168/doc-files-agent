"""FastAPI exposure: run the pipeline or the agent, review proposals, execute, undo, get the report.

Run with:  uvicorn app.api:app --reload      Docs: http://localhost:8000/docs
"""
import uuid
from dataclasses import asdict

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

from . import actions as act
from .agent import run_agent
from .audit import build_report, get_audit
from .config import ensure_dirs, settings
from .pipeline import run_pipeline
from .scanner import inventory_summary, scan_directory
from .state import get_plan

app = FastAPI(title="Document Organisation Agent", version="1.0.0")
RUNS: dict[str, dict] = {}


class RunRequest(BaseModel):
    source_dir: str | None = None
    limit: int | None = None
    force: bool = False


class AgentRequest(BaseModel):
    task: str = "Organise all documents in the source folder."


class ReviewRequest(BaseModel):
    reviewer: str = "api-user"
    category: str | None = None        # optional human override
    new_filename: str | None = None


@app.on_event("startup")
def _startup() -> None:
    ensure_dirs()


@app.get("/health")
def health():
    return {"status": "ok", "model": settings.llm_model, "file_operation": settings.file_operation}


@app.post("/scan")
def scan(source_dir: str | None = None):
    try:
        return inventory_summary(scan_directory(source_dir))
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc))


def _job(run_id: str, req: RunRequest) -> None:
    RUNS[run_id]["status"] = "running"
    try:
        RUNS[run_id].update(status="done", result=run_pipeline(req.source_dir, req.limit, req.force, log_fn=lambda m: None))
    except Exception as exc:
        RUNS[run_id].update(status="failed", error=str(exc))


@app.post("/runs", status_code=202)
def start_run(req: RunRequest, background: BackgroundTasks):
    run_id = uuid.uuid4().hex[:8]
    RUNS[run_id] = {"status": "queued"}
    background.add_task(_job, run_id, req)
    return {"run_id": run_id, "status_url": f"/runs/{run_id}"}


@app.get("/runs/{run_id}")
def run_status(run_id: str):
    if run_id not in RUNS:
        raise HTTPException(404, "Unknown run")
    return RUNS[run_id]


@app.post("/agent")
def agent(req: AgentRequest):
    # Plain `def` endpoint: FastAPI runs it in a thread pool, so it doesn't block the event loop.
    return run_agent(req.task, verbose=False)


@app.get("/actions")
def list_actions(status: str | None = None):
    return [asdict(a) for a in get_plan().all(status)]


@app.post("/actions/{action_id}/approve")
def approve(action_id: str, req: ReviewRequest | None = None):
    req = req or ReviewRequest()
    try:
        return asdict(act.approve(action_id, req.reviewer, req.category, req.new_filename))
    except KeyError:
        raise HTTPException(404, "Unknown action")
    except ValueError as exc:
        raise HTTPException(409, str(exc))


@app.post("/actions/{action_id}/reject")
def reject(action_id: str, req: ReviewRequest | None = None):
    try:
        return asdict(act.reject(action_id, (req or ReviewRequest()).reviewer))
    except KeyError:
        raise HTTPException(404, "Unknown action")


@app.post("/actions/approve-all")
def approve_all(min_confidence: float = 0.0, reviewer: str = "api-user"):
    approved = [act.approve(a.action_id, reviewer).action_id
                for a in get_plan().all("proposed")
                if a.confidence >= min_confidence and a.action_type == "organize"]
    return {"approved": approved}


@app.post("/actions/execute")
def execute():
    done = act.execute_approved()
    return {"executed": sum(a.status == "executed" for a in done),
            "failed": [{"id": a.action_id, "error": a.error} for a in done if a.status == "failed"]}


@app.post("/actions/undo")
def undo():
    return {"undone": [a.action_id for a in act.undo_executed()]}


@app.get("/report", response_class=PlainTextResponse)
def report():
    return build_report(get_plan().all(), write=False)


@app.get("/audit")
def audit(limit: int = 200):
    return get_audit().read()[-limit:]
