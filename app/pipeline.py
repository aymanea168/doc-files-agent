"""Deterministic multi-step pipeline (steps 1 -> 7). Best mode for large volumes.

Two passes on purpose:
  Pass 1 (ingest): analyse + index EVERY document first,
  Pass 2 (plan):   classify each document using retrieval over the WHOLE collection.
If you classified while indexing, the first files would have no neighbours to learn from.
"""
import hashlib
import logging
from pathlib import Path
from typing import Callable

import pandas as pd

from .analyzer import DocumentAnalysis, analyze_document
from .audit import build_report, get_audit
from .actions import build_action
from .classifier import ClassificationDecision, classify_document
from .config import ensure_dirs, settings
from .extractor import extract_text
from .scanner import inventory_summary, scan_directory
from .state import Action, get_cache, get_plan
from .vectorstore import index_document, search_categories, seed_categories_from_target, similar_documents, upsert_category

log = logging.getLogger(__name__)
Logger = Callable[[str], None]


def ingest_file(record: dict, force: bool = False) -> dict:
    """Steps 2-3 for one file: extract text, analyse with the LLM, embed and index. Cached by content hash."""
    cache = get_cache()
    cached = cache.get(record["doc_id"])
    if cached and not force:
        if cached["path"] != record["path"]:  # same content, new location
            cached.update({k: record[k] for k in ("path", "name", "parent_folder", "extension")})
            cache.set(record["doc_id"], cached)
        return cached

    text = extract_text(record["path"])
    analysis = analyze_document(record["name"], record["parent_folder"], text[: settings.max_chars_for_llm])
    index_document(
        record["doc_id"],
        text or analysis.summary,
        {"name": record["name"], "path": record["path"], "extension": record["extension"],
         "document_type": analysis.document_type, "topics": analysis.topics},
    )
    entry = {k: record[k] for k in ("doc_id", "path", "name", "parent_folder", "extension")}
    entry.update({"chars": len(text), "analysis": analysis.model_dump()})
    cache.set(record["doc_id"], entry)
    get_audit().log("analysed", doc_id=record["doc_id"], file=record["name"],
                    document_type=analysis.document_type, suggested_category=analysis.suggested_category)
    return entry


def retrieval_query(analysis: DocumentAnalysis) -> str:
    return f"{analysis.document_type}. {analysis.summary} Topics: {', '.join(analysis.topics)}"


def known_categories() -> dict[str, str]:
    """doc_id -> category: decided categories win over provisional (analysis-step) suggestions."""
    cats = {doc_id: e["analysis"]["suggested_category"] for doc_id, e in get_cache().all().items()}
    for a in get_plan().all():
        if a.status in ("proposed", "approved", "executed"):
            cats[a.doc_id] = a.category
    return cats


def decide(entry: dict, neighbor_categories: dict[str, str]) -> tuple[ClassificationDecision, list[dict]]:
    """Steps 4-5 for one document: semantic retrieval, then LLM decision grounded in that evidence."""
    analysis = DocumentAnalysis(**entry["analysis"])
    query = retrieval_query(analysis)
    neighbors = similar_documents(query, exclude_doc_id=entry["doc_id"])
    categories = search_categories(query)
    decision = classify_document(entry["name"], entry["parent_folder"], entry["extension"],
                                 analysis, neighbors, neighbor_categories, categories)
    return decision, neighbors


def run_pipeline(source_dir: str | Path | None = None, limit: int | None = None,
                 force: bool = False, log_fn: Logger = print) -> dict:
    ensure_dirs()
    audit, plan = get_audit(), get_plan()
    source = Path(source_dir or settings.source_dir)

    # Step 1 - scan
    df = scan_directory(source)
    df.to_csv(settings.work_dir / "inventory.csv", index=False)
    summary = inventory_summary(df)
    audit.log("scan_completed", source=str(source), **{k: v for k, v in summary.items() if k != "by_extension"})
    log_fn(f"[1/7] Scanned {summary['files']} files ({summary['supported']} supported, {summary['duplicates']} duplicates)")

    already_done = plan.executed_doc_ids()
    todo = df[df["supported"] & ~df["is_duplicate"] & ~df["doc_id"].isin(already_done)]
    if limit:
        todo = todo.head(limit)

    # Pass 1 - steps 2 & 3
    entries, errors = {}, 0
    for i, record in enumerate(todo.to_dict("records"), 1):
        try:
            entries[record["doc_id"]] = ingest_file(record, force=force)
            log_fn(f"[2-3/7] ({i}/{len(todo)}) analysed & indexed {record['name']}")
        except Exception as exc:
            errors += 1
            audit.log("ingest_failed", file=record["path"], error=str(exc))
            log_fn(f"  ! failed on {record['name']}: {exc}")

    # Pass 2 - steps 4, 5 and proposal of step 6 actions
    seeded = seed_categories_from_target()
    log_fn(f"[4/7] {seeded} existing folders loaded as categories")
    neighbor_categories = known_categories()
    proposed = auto_approved = 0
    for i, (doc_id, entry) in enumerate(entries.items(), 1):
        try:
            decision, neighbors = decide(entry, neighbor_categories)
            neighbor_categories[doc_id] = decision.category       # later docs learn from this decision
            upsert_category(decision.category, entry["analysis"]["document_type"])
            action = plan.propose(build_action(doc_id, entry["path"], decision))
            audit.log("proposed", action_id=action.action_id, doc_id=doc_id, file=entry["name"],
                      category=decision.category, confidence=decision.confidence, reasoning=decision.reasoning,
                      neighbors=[n["name"] for n in neighbors])
            proposed += 1
            auto_approved += action.status == "approved"
            log_fn(f"[5/7] ({i}/{len(entries)}) {entry['name']} -> {decision.category}/{decision.new_filename} "
                   f"(conf {decision.confidence:.2f})")
        except Exception as exc:
            errors += 1
            audit.log("decision_failed", doc_id=doc_id, error=str(exc))
            log_fn(f"  ! decision failed for {entry['name']}: {exc}")

    # Exact duplicates are never deleted: quarantined for a human to decide
    for record in df[df["is_duplicate"]].to_dict("records"):
        plan.propose(Action(
            doc_id=record["doc_id"] + "-dup-" + hashlib.md5(record["path"].encode()).hexdigest()[:6],
            source_path=record["path"], category="_Duplicates", new_filename=record["name"],
            confidence=1.0, reasoning=f"Identical content (SHA-256) to {record['duplicate_of']}",
            action_type="quarantine_duplicate", requires_approval=True,
        ))

    # Step 7 - report (execution of step 6 happens after human validation)
    report = build_report(plan.all())
    log_fn(f"[6/7] {proposed} actions proposed ({auto_approved} auto-approved by policy). "
           f"Review them, then execute.")
    log_fn(f"[7/7] Audit report written to {settings.reports_dir}")
    return {**summary, "analysed": len(entries), "proposed": proposed,
            "auto_approved": auto_approved, "errors": errors, "report_preview": report[:1500]}
