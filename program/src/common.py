"""Shared repository paths, SHA-256 receipts, and progress logging."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import os
import sys

ROOT = Path(os.environ.get("SIC_ROOT", Path(__file__).resolve().parents[2]))
SOURCE = Path(os.environ.get("SIC_EXTERNAL_ROOT", ROOT / "third_party"))
RPG_REPO = Path(os.environ.get("SIC_RPG_REPO", SOURCE / "RPG"))
TIGER_REPO = Path(os.environ.get("SIC_TIGER_REPO", SOURCE / "TIGER"))
PYTHON = Path(os.environ.get("SIC_PYTHON", sys.executable))
SEEDS = (2024, 2025, 2026)
CATEGORIES = {
    "Beauty": dict(digits=32, beams=20, edges=200, steps=3, batch=32),
    "Toys_and_Games": dict(digits=16, beams=200, edges=20, steps=3, batch=16),
    "Sports_and_Outdoors": dict(digits=16, beams=100, edges=30, steps=5, batch=32),
    "CDs_and_Vinyl": dict(digits=64, beams=20, edges=500, steps=5, batch=16),
}


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def progress(experiment, phase, done, total, **extra):
    write_json(
        ROOT / "results" / experiment / "progress.json",
        {
            "experiment": experiment,
            "phase": phase,
            "completed_units": int(done),
            "total_units": int(total),
            "percent": round(100 * done / max(total, 1), 3),
            "updated_utc": utc(),
            "pid": os.getpid(),
            **extra,
        },
    )


def receipt(paths, **extra):
    return {
        "created_utc": utc(),
        "files": [
            {"path": str(p), "sha256": sha256(p), "bytes": Path(p).stat().st_size}
            for p in paths
        ],
        **extra,
    }
