#!/usr/bin/env python3
"""Unified execution entry point for Semantic Identity Clouds (KDD '27)."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "program" / "src"

STAGES = {
    "prepare_assets": ("prepare_assets.py", "Download & preprocess MovieLens-1M / HetRec Last.fm splits (Section 4.5, Table 13)"),
    "e01_export": ("e01_identified_export.py", "Export user-identified three-seed RPG predictions (Section 4.2, Table 2, Table 12)"),
    "e01_bootstrap": ("e01_identified_cluster.py", "100,000-draw user-clustered paired bootstrap across 56 primary contrasts (Table 2)"),
    "e02_matrix": ("e02_matrix.py", "Strict collision-free cloud-size (M in {1,2,4,8}) & mask-aware pooling matrix (Table 4)"),
    "e02_summarize": ("e02_summarize.py", "Paired user-bootstrap summary for the 260-cell strict E02 matrix"),
    "e03_tiger": ("e03_tiger.py", "Constrained autoregressive prefix-trie audit on TIGER (Section 4.5)"),
    "e03_tiger_positions": ("e03_tiger_positions.py", "All-position learned RQ-codebook intervention on TIGER (Section 4.5)"),
    "e03_letter": ("e03_letter_backend.py", "End-to-end LETTER RQ-VAE & constrained transformer audit across 4 categories (Section 4.5)"),
    "e04_known_signal": ("e04_known_signal.py", "Self-contained known-signal positive & negative synthetic DGP audit (Section 4.2, Table 3)"),
    "e05_geometry": ("e05_geometry.py", "Single-digit edit-geometry & static-indegree matched controls (Section 4.2, Figure 2)"),
    "e06_constructions": ("e06_constructions.py", "Comparison of four train-only coordinate constructions & matched nulls (Table 6)"),
    "e07_positions": ("e07_positions.py", "All-128 single-digit OPQ/PQ position & random-digit sweep (Section 4.3, Table 5)"),
    "e08_paths": ("e08_paths.py", "156-run Score/Graph/Full path decomposition across 0.5x/1x/2x beam budgets (Figure 3)"),
    "e09_factorial": ("e09_construction_factors.py", "2x2 diversity-by-provenance construction factorial (Section 4.3)"),
    "e10_learned_pool": ("e10_learned_pool.py", "16-unit learned softmax coordinate gating network audit (Section 4.3)"),
    "e11_external_domains": ("e11_external_domains.py", "MovieLens-1M & HetRec Last.fm LOO/chronological/catalog-scale RPG runs (Table 13)"),
    "e12_tail_coverage": ("e12_identified.py", "3x3 popularity-by-incoming-support stratification & fixed-denominator coverage (Table 7)"),
    "e13_joint_training": ("e13_joint_training.py", "End-to-end differentiable straight-through PQ + RPG + gate joint learning (Table 8)"),
    "e13_rank_change": ("e13_rank_change.py", "Within-checkpoint alternate-coordinate scoring toggle on joint checkpoints (Table 8)"),
    "e15_serving": ("e15_systems.py", "Compact serialized index memory & single-request GPU latency benchmark (Table 9, Table 14)"),
    "e16_donor_caps": ("e16_design_prototypes.py", "Donor-reuse cap (2, 10) and 4-code diversity prototypes (Section 4.4, Appendix C)"),
}


def sha256_prefix(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()[:8]


def check_hashes(rpg_root: Path) -> int:
    manifest = json.loads((ROOT / "configs" / "sha256_manifest.json").read_text(encoding="utf-8"))
    print("Checking local RPG semantic-ID caches and checkpoints against Appendix Table 11 prefixes...")
    found_any = False
    mismatches = 0
    op_lengths = {"Beauty": 32, "Toys_and_Games": 16, "Sports_and_Outdoors": 16, "CDs_and_Vinyl": 64}
    for cat, spec in manifest["categories"].items():
        L = op_lengths[cat]
        cache_dir = rpg_root / "cache" / "AmazonReviews2014" / cat / "processed"
        sid_candidates = list(cache_dir.glob(f"*OPQ{L}*")) if cache_dir.exists() else []
        expected_sid = spec["sid_cache_sha256_prefix"]
        if sid_candidates and sid_candidates[0].is_file():
            found_any = True
            actual = sha256_prefix(sid_candidates[0])
            ok = actual == expected_sid
            mismatches += int(not ok)
            print(f"  [{cat}] SID cache: expected={expected_sid} actual={actual} ({'OK' if ok else 'MISMATCH'})")
        else:
            print(f"  [{cat}] SID cache: not present locally at {cache_dir} (expected prefix {expected_sid})")
        ckpt_dir = rpg_root / "ckpt"
        for seed_key, expected_ckpt in spec["checkpoints_sha256_prefix"].items():
            seed_num = seed_key.split("_")[1]
            matches = sorted(ckpt_dir.glob(f"rpg_original_{cat.lower()}_seed{seed_num}*.pth")) if ckpt_dir.exists() else []
            if matches:
                found_any = True
                actual = sha256_prefix(matches[0])
                ok = actual == expected_ckpt
                mismatches += int(not ok)
                print(f"  [{cat} seed {seed_num}] checkpoint: expected={expected_ckpt} actual={actual} ({'OK' if ok else 'MISMATCH'})")
            else:
                print(f"  [{cat} seed {seed_num}] checkpoint: not present locally (expected prefix {expected_ckpt})")
    if not found_any:
        print("Note: No local binary caches/checkpoints detected yet. Place prepared RPG assets under third_party/RPG/{cache,ckpt}/ to verify.")
    return 1 if mismatches else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Semantic Identity Clouds (KDD '27) Reproducibility Runner")
    parser.add_argument("--list", action="store_true", help="List all audit experiment stages and paper mappings")
    parser.add_argument("--check-hashes", action="store_true", help="Verify local SID caches & RPG checkpoints against Appendix Table 11")
    parser.add_argument("--plot-figures", action="store_true", help="Regenerate Paper Figures 1-3 from aggregated CSV tables")
    parser.add_argument("--rpg-root", type=Path, default=ROOT / "third_party" / "RPG", help="Path to RPG directory containing cache/ and ckpt/")
    parser.add_argument("--run", choices=sorted(STAGES), help="Run a specific audit experiment stage")
    parser.add_argument("stage_args", nargs=argparse.REMAINDER, help="Arguments forwarded to the selected stage script")
    args = parser.parse_args()

    if args.list:
        print("Available Audit Stages (Semantic Identity Clouds, KDD '27):")
        for key, (script, desc) in STAGES.items():
            print(f"  {key:22s} -> program/src/{script:28s} | {desc}")
        return 0

    if args.check_hashes:
        return check_hashes(args.rpg_root)

    if args.plot_figures:
        script = ROOT / "tables_and_figures" / "generate_paper_figures.py"
        return subprocess.call([sys.executable, str(script)])

    if args.run:
        script_name, _ = STAGES[args.run]
        forwarded = list(args.stage_args)
        if forwarded and forwarded[0] == "--":
            forwarded = forwarded[1:]
        cmd = [sys.executable, str(SRC / script_name), *forwarded]
        return subprocess.call(cmd)

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
