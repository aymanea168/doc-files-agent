"""Step 1 - Scan directories and extract file metadata into a pandas DataFrame."""
import hashlib
import mimetypes
from datetime import datetime
from pathlib import Path

import pandas as pd

from .config import settings

COLUMNS = [
    "doc_id", "path", "name", "stem", "extension", "parent_folder", "relative_path",
    "size_bytes", "modified", "mime_type", "sha256", "supported", "is_duplicate", "duplicate_of",
]


def file_hash(path: Path, block_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(block_size), b""):
            h.update(block)
    return h.hexdigest()


def file_record(path: Path, root: Path) -> dict:
    """Metadata for one file. doc_id is derived from the content hash, so it survives renames/moves."""
    path = path.resolve()
    stat = path.stat()
    digest = file_hash(path)
    try:
        relative = str(path.relative_to(root.resolve()))
    except ValueError:
        relative = path.name
    return {
        "doc_id": digest[:16],
        "path": str(path),
        "name": path.name,
        "stem": path.stem,
        "extension": path.suffix.lower(),
        "parent_folder": path.parent.name,
        "relative_path": relative,
        "size_bytes": stat.st_size,
        "modified": datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"),
        "mime_type": mimetypes.guess_type(path.name)[0],
        "sha256": digest,
        "supported": path.suffix.lower() in settings.allowed_extensions,
    }


def scan_directory(root: Path | str | None = None) -> pd.DataFrame:
    root = Path(root or settings.source_dir)
    if not root.exists():
        raise FileNotFoundError(f"Source directory not found: {root}")

    rows = [
        file_record(p, root)
        for p in sorted(root.rglob("*"))
        if p.is_file() and not any(part.startswith(".") for part in p.relative_to(root).parts)
    ]
    df = pd.DataFrame(rows, columns=[c for c in COLUMNS if c not in ("is_duplicate", "duplicate_of")])

    # Exact duplicates: same content hash. The first occurrence is kept as the "original".
    df["is_duplicate"] = df.duplicated("sha256", keep="first")
    first_path = df.drop_duplicates("sha256").set_index("sha256")["path"]
    df["duplicate_of"] = df.apply(lambda r: first_path[r.sha256] if r.is_duplicate else None, axis=1) if len(df) else None
    return df[COLUMNS] if len(df) else pd.DataFrame(columns=COLUMNS)


def inventory_summary(df: pd.DataFrame) -> dict:
    return {
        "files": int(len(df)),
        "supported": int(df["supported"].sum()) if len(df) else 0,
        "duplicates": int(df["is_duplicate"].sum()) if len(df) else 0,
        "total_size_mb": round(float(df["size_bytes"].sum()) / 1e6, 2) if len(df) else 0.0,
        "by_extension": df["extension"].value_counts().to_dict() if len(df) else {},
    }
