"""File helpers for registered runs and offline summaries."""
from datetime import datetime, timezone
import hashlib
import json


def sha256(path):
    with path.open("rb") as handle:
        checksum = hashlib.sha256()
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def atomic_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def now():
    return datetime.now(timezone.utc).isoformat()


def file_manifest(root, *, include_merges=False):
    return {str(path.relative_to(root)): sha256(path) for path in sorted(root.iterdir())
            if path.is_file() and (path.suffix in {".json", ".safetensors", ".model"}
                                   or (include_merges and path.name == "merges.txt"))}
