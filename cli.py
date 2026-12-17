"""Command-line interface.

  python cli.py scan                 # step 1 only: inventory
  python cli.py run [--limit N]      # pipeline mode: steps 1-5 + proposals + report
  python cli.py agent "task"         # autonomous agent mode
  python cli.py review               # human validation, interactive
  python cli.py execute              # step 6: apply approved actions
  python cli.py report               # step 7: audit report
  python cli.py undo                 # revert executed actions
  python cli.py reset                # clear plan, cache and vector index
  python cli.py serve                # start the FastAPI server
"""
import argparse
import json
import logging
import shutil
from pathlib import Path

from app import actions as act
from app.config import ensure_dirs, settings


def cmd_scan(args):
    from app.scanner import inventory_summary, scan_directory
    print(json.dumps(inventory_summary(scan_directory(args.source)), indent=2))


def cmd_run(args):
    from app.pipeline import run_pipeline
    result = run_pipeline(args.source, args.limit, args.force)
    print(json.dumps({k: v for k, v in result.items() if k != "report_preview"}, indent=2))


def cmd_agent(args):
    from app.agent import run_agent
    print("\n" + run_agent(args.task)["answer"])


def cmd_review(args):
    from app.state import get_plan
    pending = sorted(get_plan().all("proposed"), key=lambda a: a.confidence)  # least sure first
    if not pending:
        print("Nothing to review.")
        return
    print(f"{len(pending)} proposals to review (lowest confidence first).\n")
    for i, a in enumerate(pending, 1):
        print(f"[{i}/{len(pending)}] {Path(a.source_path).name}")
        print(f"   -> {a.category}/{a.new_filename}   confidence {a.confidence:.2f}   ({a.action_type})")
        print(f"   why: {a.reasoning}")
        choice = input("   [a]pprove  [r]eject  [e]dit  [s]kip  [q]uit > ").strip().lower()
        if choice == "a":
            act.approve(a.action_id, args.reviewer)
        elif choice == "r":
            act.reject(a.action_id, args.reviewer)
        elif choice == "e":
            cat = input(f"   category [{a.category}]: ").strip() or None
            name = input(f"   filename [{a.new_filename}]: ").strip() or None
            act.approve(a.action_id, args.reviewer, cat, name)
        elif choice == "q":
            break
        print()


def cmd_execute(args):
    done = act.execute_approved()
    ok = [a for a in done if a.status == "executed"]
    print(f"Executed {len(ok)} actions ({settings.file_operation} mode).")
    for a in done:
        if a.status == "failed":
            print(f"  FAILED {a.action_id}: {a.error}")


def cmd_report(args):
    from app.audit import build_report
    from app.state import get_plan
    print(build_report(get_plan().all()))


def cmd_undo(args):
    print(f"Undid {len(act.undo_executed())} actions.")


def cmd_reset(args):
    from app.state import get_cache, get_plan
    from app.vectorstore import reset_index
    get_plan().clear()
    get_cache().clear()
    reset_index()
    shutil.rmtree(settings.chroma_dir, ignore_errors=True)
    print("Plan, cache and vector index cleared (audit log kept).")


def cmd_serve(args):
    import uvicorn
    uvicorn.run("app.api:app", host=args.host, port=args.port, reload=False)


def main():
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    ensure_dirs()
    parser = argparse.ArgumentParser(description="AI document organisation agent")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("scan"); p.add_argument("--source"); p.set_defaults(func=cmd_scan)
    p = sub.add_parser("run"); p.add_argument("--source"); p.add_argument("--limit", type=int)
    p.add_argument("--force", action="store_true", help="re-analyse cached files"); p.set_defaults(func=cmd_run)
    p = sub.add_parser("agent"); p.add_argument("task", nargs="?", default="Organise all documents in the source folder.")
    p.set_defaults(func=cmd_agent)
    p = sub.add_parser("review"); p.add_argument("--reviewer", default="cli-user"); p.set_defaults(func=cmd_review)
    sub.add_parser("execute").set_defaults(func=cmd_execute)
    sub.add_parser("report").set_defaults(func=cmd_report)
    sub.add_parser("undo").set_defaults(func=cmd_undo)
    sub.add_parser("reset").set_defaults(func=cmd_reset)
    p = sub.add_parser("serve"); p.add_argument("--host", default="127.0.0.1"); p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=cmd_serve)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
