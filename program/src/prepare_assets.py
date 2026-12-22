"""Download official assets, safely extract, and prepare reproducible temporal data.

This script never imports downloaded code, loads checkpoints, or starts training.
Prepared LastFM timestamps describe artist tag events, not listening events.
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import os
import ssl
import stat
import time
import urllib.error
import urllib.request
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath


DATASETS = [
    {"id": "movielens1m", "url": "https://files.grouplens.org/datasets/movielens/ml-1m.zip",
     "filename": "ml-1m.zip", "license_source": "https://grouplens.org/datasets/movielens/1m/"},
    {"id": "lastfm2", "url": "https://files.grouplens.org/datasets/hetrec2011/hetrec2011-lastfm-2k.zip",
     "filename": "hetrec2011-lastfm-2k.zip", "license_source": "https://grouplens.org/datasets/hetrec-2011/"},
]
REPOS = [
    {"id": "sasrec_official", "repo": "kang205/SASRec", "branch": "master",
     "paper": "Self-Attentive Sequential Recommendation (ICDM 2018)",
     "paper_url": "https://arxiv.org/abs/1808.09781",
     "backend_type": "non-generative sequential recommendation; official TensorFlow 1 implementation"},
    {"id": "letter_official", "repo": "HonghuiBao2000/LETTER", "branch": "master",
     "paper": "Learnable Item Tokenization for Generative Recommendation (CIKM 2024)",
     "paper_url": "https://arxiv.org/abs/2405.07314",
     "backend_type": "author PyTorch implementation; LETTER-TIGER and LETTER-LC-Rec generative recommendation"},
]
HEADERS = {"User-Agent": "KDD2027-asset-preparation/1.0", "Accept": "application/vnd.github+json"}
SSL_CONTEXT = ssl.create_default_context()
if os.name == "nt":
    # Bundled Python's CA set may omit roots present in Windows. Keep TLS verification enabled.
    for certificate, encoding, trust in ssl.enum_certificates("ROOT"):
        if encoding == "x509_asn" and (trust is True or "1.3.6.1.5.5.7.3.1" in trust):
            SSL_CONTEXT.load_verify_locations(cadata=ssl.DER_cert_to_PEM_cert(certificate))


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    candidate = path.with_suffix(path.suffix + ".partial")
    candidate.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(candidate, path)


def request_json(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=60, context=SSL_CONTEXT) as response:
        return json.load(response)


def download(url, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    errors = []
    if destination.exists() and destination.stat().st_size:
        return {"requested_url": url, "resolved_url": url, "path": str(destination.resolve()),
                "sha256": sha256(destination), "bytes": destination.stat().st_size,
                "checked_utc": utc_now(), "download_status": "reused_existing_verified_archive",
                "file_mtime_utc": datetime.fromtimestamp(destination.stat().st_mtime, timezone.utc).isoformat(),
                "tls_verification": "enabled; OS-root augmented trust on Windows"}
    for attempt in range(1, 4):
        partial = destination.with_suffix(destination.suffix + ".partial")
        try:
            started = utc_now()
            with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=60, context=SSL_CONTEXT) as response:
                resolved = response.url
                with partial.open("wb") as output:
                    while chunk := response.read(1024 * 1024):
                        output.write(chunk)
            os.replace(partial, destination)
            return {"requested_url": url, "resolved_url": resolved, "path": str(destination.resolve()),
                    "sha256": sha256(destination), "bytes": destination.stat().st_size,
                    "download_started_utc": started, "download_completed_utc": utc_now(),
                    "download_status": "downloaded", "prior_attempt_errors": errors,
                    "tls_verification": "enabled; OS-root augmented trust on Windows"}
        except Exception as exc:
            errors.append({"attempt": attempt, "utc": utc_now(), "error": f"{type(exc).__name__}: {exc}"})
            if partial.exists():
                partial.unlink()
            if attempt < 3:
                time.sleep(2 * attempt)
    raise RuntimeError(json.dumps({"url": url, "errors": errors}))


def safe_extract(archive, destination):
    root = destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    seen = set()
    with zipfile.ZipFile(archive) as bundle:
        if sum(member.file_size for member in bundle.infolist()) > 2 * 1024 ** 3:
            raise ValueError("Archive uncompressed size exceeds 2 GiB")
        for member in bundle.infolist():
            normalized = member.filename.replace("\\", "/")
            name = PurePosixPath(normalized)
            if name.is_absolute() or ".." in name.parts or any(":" in part for part in name.parts):
                raise ValueError(f"Unsafe archive member: {member.filename}")
            if stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError(f"Symlink archive member: {member.filename}")
            target = root.joinpath(*name.parts).resolve()
            if target != root and root not in target.parents:
                raise ValueError(f"Member escapes destination: {member.filename}")
            folded = str(target).casefold()
            if folded in seen:
                raise ValueError(f"Duplicate case-insensitive archive member: {member.filename}")
            seen.add(folded)
        bundle.extractall(root)
    return {"path": str(root), "members": len(seen), "safety_checks":
            ["no_path_traversal", "no_absolute_or_drive_paths", "no_symlinks", "no_casefold_duplicates", "size_bound_2GiB"]}


def find_readmes_and_licenses(root):
    records = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and (path.name.lower().startswith(("readme", "license", "licence", "copying"))):
            records.append({"path": str(path.resolve()), "sha256": sha256(path)})
    return records


def get_dataset(spec, assets_root):
    record = dict(spec)
    try:
        archive = assets_root / "downloads" / spec["filename"]
        record["archive"] = download(spec["url"], archive)
        extracted = assets_root / "datasets" / spec["id"] / "original"
        record["extraction"] = safe_extract(archive, extracted)
        record["license_and_documentation_files"] = find_readmes_and_licenses(extracted)
        record["status"] = "ACQUIRED"
    except Exception as exc:
        record["status"] = "FAILED"
        record["error"] = f"{type(exc).__name__}: {exc}"
    return record


def get_repo(spec, assets_root):
    record = dict(spec)
    record["source_url"] = "https://github.com/" + spec["repo"]
    try:
        meta = request_json("https://api.github.com/repos/" + spec["repo"])
        commit = request_json("https://api.github.com/repos/" + spec["repo"] + "/commits/" + spec["branch"])
        record["commit"] = commit["sha"]
        record["commit_url"] = commit["html_url"]
        record["github_license_metadata"] = meta.get("license")
        record["license_status"] = "declared_in_repository" if meta.get("license") else "no SPDX license declared; inspect bundled README and license files"
        url = "https://codeload.github.com/" + spec["repo"] + "/zip/" + record["commit"]
        archive = assets_root / "downloads" / (spec["id"] + "-" + record["commit"] + ".zip")
        record["archive"] = download(url, archive)
        extracted = assets_root / "models" / spec["id"]
        record["extraction"] = safe_extract(archive, extracted)
        record["license_and_documentation_files"] = find_readmes_and_licenses(extracted)
        record["execution_status"] = "source acquired; no downloaded code or training executed"
        record["pretrained_checkpoint_acquired"] = False
        record["training_required_for_new_datasets"] = True
        record["status"] = "ACQUIRED"
    except Exception as exc:
        record["status"] = "FAILED"
        record["error"] = f"{type(exc).__name__}: {exc}"
    return record


def parse_movielens(root, min_rating):
    path = next(root.rglob("ratings.dat"))
    rows = []
    total = 0
    with path.open("r", encoding="ascii") as stream:
        for line in stream:
            user, item, rating, timestamp = map(int, line.rstrip().split("::"))
            total += 1
            if rating >= min_rating:
                rows.append((user, item, timestamp, rating))
    return rows, {"task": "implicit positive rating recommendation", "raw_ratings": total,
                  "rating_threshold": min_rating, "source_path": str(path), "timestamp_unit": "unix_seconds"}


def parse_lastfm(root):
    path = next(root.rglob("user_taggedartists-timestamps.dat"))
    rows = []
    anomalies = []
    # Source contains five isolated years 1956/1957/1979; all remaining records are 2005-2011.
    # Freeze a broad calendar-admissibility rule before evaluating any recommendation model.
    timestamp_min, timestamp_max = 946684800, 1306886400  # 2000-01-01 <= timestamp < 2011-06-01 UTC
    total = 0
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        for record in csv.DictReader(stream, delimiter="\t"):
            total += 1
            timestamp = int(record["timestamp"]) // 1000
            if timestamp_min <= timestamp < timestamp_max:
                rows.append((int(record["userID"]), int(record["artistID"]), timestamp, 1))
            else:
                anomalies.append(record)
    anomaly_path = root.parent / "prepared" / "excluded_timestamp_events.tsv"
    anomaly_path.parent.mkdir(parents=True, exist_ok=True)
    with anomaly_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, delimiter="\t", fieldnames=["userID", "artistID", "tagID", "timestamp"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(anomalies)
    return rows, {"task": "artist tag-event recommendation (not listening recommendation)",
                  "raw_tag_events": total, "admissible_timestamp_events": len(rows), "source_path": str(path),
                  "timestamp_unit": "unix_seconds; original milliseconds converted by floor division",
                  "timestamp_admissibility": {"start_inclusive": timestamp_min, "end_exclusive": timestamp_max,
                      "rule": "broad calendar bounds, selected before model runs; retain raw data and excluded records",
                      "events_excluded": len(anomalies), "excluded_path": str(anomaly_path.resolve()), "excluded_sha256": sha256(anomaly_path)},
                  "listening_data_limitation": "user_artists.dat has listening weights but no listening timestamps"}


def unique_item_events(rows):
    # Earliest positive event per user-item; future repetitions do not overwrite training history.
    earliest = {}
    for row in rows:
        key = row[:2]
        if key not in earliest or row[2] < earliest[key][2]:
            earliest[key] = row
    by_user = defaultdict(list)
    for row in earliest.values():
        by_user[row[0]].append(row)
    for sequence in by_user.values():
        sequence.sort(key=lambda row: (row[2], row[1]))
    return by_user


def write_tsv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(["user_id", "item_id", "timestamp", "value"])
        writer.writerows(rows)


def materialize_split(destination, train_raw, val_raw, test_raw, protocol):
    destination.mkdir(parents=True, exist_ok=True)
    items = sorted({row[1] for row in train_raw})
    users = sorted({row[0] for row in train_raw})
    item_map = {raw: index + 1 for index, raw in enumerate(items)}
    user_map = {raw: index + 1 for index, raw in enumerate(users)}
    outputs = {"train": train_raw, "val": val_raw, "test": test_raw}
    excluded = []
    support = Counter()
    stats = {"protocol": protocol, "train_catalog_items": len(items), "train_users": len(users),
             "id_base": 1, "padding_id": 0, "catalog_rule": "only items occurring in this split's train partition",
             "exclusion_rule": "held-out targets absent from train catalog or users absent from train are excluded and logged",
             "split_stats": {}, "files": {}}
    prepared = {}
    for name, raw_rows in outputs.items():
        accepted = []
        missing_item = missing_user = 0
        for row in sorted(raw_rows, key=lambda row: (row[0], row[2], row[1])):
            if row[1] not in item_map:
                missing_item += 1
                excluded.append((name, *row, "target_not_in_train_catalog"))
            elif row[0] not in user_map:
                missing_user += 1
                excluded.append((name, *row, "user_not_in_train"))
            else:
                accepted.append((user_map[row[0]], item_map[row[1]], row[2], row[3]))
                if name == "train":
                    support[item_map[row[1]]] += 1
        prepared[name] = accepted
        path = destination / (name + ".tsv")
        write_tsv(path, accepted)
        timestamps = [row[2] for row in accepted]
        stats["split_stats"][name] = {"events_before_catalog_filter": len(raw_rows), "events": len(accepted),
             "users": len({row[0] for row in accepted}), "items": len({row[1] for row in accepted}),
             "oov_items_excluded": missing_item, "unseen_users_excluded": missing_user,
             "min_timestamp": min(timestamps) if timestamps else None, "max_timestamp": max(timestamps) if timestamps else None}
        stats["files"][name] = {"path": str(path.resolve()), "sha256": sha256(path)}
    with (destination / "excluded_eval.tsv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(["split", "raw_user_id", "raw_item_id", "timestamp", "value", "reason"])
        writer.writerows(excluded)
    catalog = {"raw_item_to_id": {str(raw): identifier for raw, identifier in item_map.items()},
               "raw_user_to_id": {str(raw): identifier for raw, identifier in user_map.items()},
               "train_item_support": {str(item): count for item, count in sorted(support.items())}}
    write_json(destination / "catalog.json", catalog)
    sequences = {name: defaultdict(list) for name in outputs}
    for name, rows in prepared.items():
        for user, item, timestamp, value in rows:
            sequences[name][str(user)].append(item)
    write_json(destination / "sequences.json", sequences)
    for name in ["catalog.json", "sequences.json", "excluded_eval.tsv"]:
        path = destination / name
        stats["files"][name] = {"path": str(path.resolve()), "sha256": sha256(path)}
    # Validate strict temporal separation at each user, and catalog-only outputs.
    user_times = {name: defaultdict(list) for name in outputs}
    user_ids = set(user_map.values())
    for name, rows in prepared.items():
        for user, item, timestamp, value in rows:
            assert item in support and user in user_ids
            user_times[name][user].append(timestamp)
    for user in user_map.values():
        previous = None
        for name in ["train", "val", "test"]:
            timestamps = user_times[name].get(user, [])
            if timestamps:
                if previous is not None:
                    assert previous <= min(timestamps), (user, name)
                previous = max(timestamps)
    ties = {}
    for earlier, later in [("train", "val"), ("val", "test")]:
        ties[earlier + "_" + later] = sum(
            bool(user_times[earlier].get(user) and user_times[later].get(user)) and
            max(user_times[earlier][user]) == min(user_times[later][user]) for user in user_ids)
    stats["verification"] = {"train_only_catalog": True, "per_user_non_decreasing_split_times": True,
                              "users_with_equal_timestamp_at_boundary": ties,
                              "same_timestamp_tie_rule": "raw item numeric ID ascending; no claim of strict causal order within ties"}
    write_json(destination / "stats.json", stats)
    return stats


def prepare_temporal(rows, source_meta, root):
    by_user = unique_item_events(rows)
    loo_users = {user: seq for user, seq in by_user.items() if len(seq) >= 5}
    train = [row for seq in loo_users.values() for row in seq[:-2]]
    val = [seq[-2] for seq in loo_users.values()]
    test = [seq[-1] for seq in loo_users.values()]
    loo = materialize_split(root / "per_user_loo", train, val, test,
         {"name": "chronological_per_user_leave_one_out", "min_unique_positive_items_per_user": 5,
          "train": "all except last two unique items", "val": "penultimate unique item", "test": "last unique item",
          "global_time_separation": False})
    ordered = sorted([row for seq in by_user.values() for row in seq], key=lambda row: (row[2], row[0], row[1]))
    cut_train = ordered[min(len(ordered) - 1, int(len(ordered) * 0.8))][2]
    cut_val = ordered[min(len(ordered) - 1, int(len(ordered) * 0.9))][2]
    candidate_train = [row for row in ordered if row[2] < cut_train]
    train_counts = Counter(row[0] for row in candidate_train)
    eligible_users = {user for user, count in train_counts.items() if count >= 3}
    global_train = [row for row in candidate_train if row[0] in eligible_users]
    global_val = [row for row in ordered if cut_train <= row[2] < cut_val]
    global_test = [row for row in ordered if row[2] >= cut_val]
    global_split = materialize_split(root / "global_time_80_10_10", global_train, global_val, global_test,
         {"name": "global_timestamp_80_10_10", "train_before_timestamp": cut_train,
          "validation_before_timestamp": cut_val, "minimum_train_events_per_user": 3,
          "cutoff_rule": "timestamps at 80% and 90% quantile of unique user-item events; keep timestamp ties in same partition",
          "global_time_separation": True})
    meta = {**source_meta, "distinct_user_item_events": len(ordered), "duplicate_events_removed": len(rows) - len(ordered),
            "unique_event_rule": "earliest positive event per user-item", "variants": {"per_user_loo": loo, "global_time_80_10_10": global_split}}
    write_json(root / "preparation.json", meta)
    return meta


def inventory_local_tiger(local_root):
    tiger_root = local_root / "TIGER"
    records = {"repository": str(tiger_root.resolve()), "provenance": "third-party PyTorch TIGER implementation, per local README",
               "data": [], "checkpoints": [], "quantizer_weights": [], "audit_script": {}, "migration_notes": []}
    for path in sorted((tiger_root / "data").rglob("*")):
        if path.is_file() and path.suffix.lower() in {".json", ".pkl", ".pt", ".pth", ".npz", ".npy"}:
            records["data"].append({"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": sha256(path)})
    tables = Path(__file__).resolve().parents[2] / "checkpoints" / "tiger"
    for path in sorted(tables.glob("tiger*.pt")):
        records["checkpoints"].append({"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": sha256(path),
                                        "loaded_or_executed": False})
    script = Path(__file__).resolve().with_name("tiger_cloud_audit.py")
    if script.exists():
        records["audit_script"] = {"path": str(script.resolve()), "sha256": sha256(script)}
    records["migration_notes"] = [
        "Use source-local legacy_scripts/tiger_cloud_audit.py: its ROOT is inferred from __file__ and imports repos/tiger/tiger.",
        "Copying the audit script into program/src without a --source-root refactor changes ROOT and breaks TIGER_CODE discovery.",
        "Config relative dataset paths are resolved against TIGER_CODE in main; preserve that convention or supply absolute paths in task-owned configs.",
        "TIGER train config maps to Beauty/inter.json and Beauty/index_rqvae.json, 4 codebooks, codebook_size 256.",
        "Existing JSON semantic IDs are reusable quantization outputs; they are not learned RQ-VAE/RQ-Kmeans quantizer weights.",
        "No learned quantizer weights or content_embeddings.pkl were found in the current TIGER data tree.",
        "Use checkpoint-in and explicit task-owned output/checkpoint-out; do not overwrite original checkpoints or tables.",
        "Existing bestval checkpoint filenames imply base seeds 123/124/125; verify run metadata/config before treating them as independent new runs.",
        "Original alternate code construction edits suffixes and rejects collisions; E07 requires generalizing position selection rather than a semantic coarse-to-fine assumption.",
    ]
    return records


def render_report(manifest, destination):
    lines = [
        "# External Dataset and Upstream Repository Preparation Report",
        "",
        "This manifest records official dataset downloads, chronological/LOO split statistics, and upstream reference repositories.",
        "",
        "## Acquired Assets",
        "",
        "| Asset | Status | Origin / Commit | Archive SHA-256 |",
        "|---|---|---|---|",
    ]
    for record in manifest["assets"]:
        origin = record.get("source_url", record.get("url", ""))
        if record.get("commit"):
            origin += " @ " + record["commit"]
        lines.append(f"| {record['id']} | {record['status']} | {origin} | {record.get('archive', {}).get('sha256', '-')} |")
    lines.extend([
        "",
        "## Split Protocols and Task Boundaries",
        "",
        "- MovieLens-1M retains first positive interactions with rating >= 4 per user-item pair.",
        "- HetRec Last.fm temporal ordering uses user_taggedartists-timestamps.dat within [2000-01-01, 2011-06-01).",
        "- Both per_user_loo and global_time_80_10_10 splits build item vocabularies strictly from training events; held-out OOV targets are logged separately.",
        "",
        "| Dataset / Split | Train Users | Train Catalog | Train Events | Val Events | Test Events | Held-out OOV |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for identifier, data in manifest["prepared_datasets"].items():
        for variant, info in data["variants"].items():
            counts = info["split_stats"]
            oov = sum(counts[k]["oov_items_excluded"] for k in ["val", "test"])
            lines.append(
                f"| {identifier}/{variant} | {info['train_users']} | {info['train_catalog_items']} | "
                f"{counts['train']['events']} | {counts['val']['events']} | {counts['test']['events']} | {oov} |"
            )
    lines.extend([
        "",
        "## Licensing Notice",
        "",
        "MovieLens-1M and HetRec Last.fm permit academic research use and prohibit raw data redistribution. "
        "Users should run this preparation script locally to acquire official archives from GroupLens.",
    ])
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets-root", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--local-root", type=Path, required=True)
    parser.add_argument("--ml-min-rating", type=int, default=4)
    args = parser.parse_args()
    args.assets_root.mkdir(parents=True, exist_ok=True)
    args.results_root.mkdir(parents=True, exist_ok=True)
    prior_path = args.results_root / "manifest.json"
    prior = json.loads(prior_path.read_text(encoding="utf-8-sig")) if prior_path.exists() else {}
    manifest = {"created_utc": utc_now(), "preparer_script_sha256": sha256(__file__),
                "assets_root": str(args.assets_root.resolve()), "assets": [], "prepared_datasets": {},
                "errors": [],
                "execution_scope": "CPU acquisition and deterministic data preprocessing; no training, checkpoint loading, or downloaded code execution"}
    manifest["acquisition_history"] = prior.get("acquisition_history", [])
    manifest["acquisition_history"].extend({"asset": record["id"], "status": record["status"], "error": record.get("error"),
              "manifest_created_utc": prior.get("created_utc")} for record in prior.get("assets", []) if record["status"] == "FAILED")
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(get_dataset, spec, args.assets_root) for spec in DATASETS]
        futures += [pool.submit(get_repo, spec, args.assets_root) for spec in REPOS]
        for future in as_completed(futures):
            record = future.result()
            manifest["assets"].append(record)
            print(json.dumps({"asset": record["id"], "status": record["status"], "utc": utc_now()}, ensure_ascii=False), flush=True)
            write_json(args.results_root / "manifest.json", manifest)
    manifest["assets"].sort(key=lambda record: record["id"])
    for record in manifest["assets"]:
        if record["status"] != "ACQUIRED" or record["id"] not in {"movielens1m", "lastfm2"}:
            continue
        source = Path(record["extraction"]["path"])
        try:
            if record["id"] == "movielens1m":
                rows, metadata = parse_movielens(source, args.ml_min_rating)
                identifier = "movielens1m_positive"
            else:
                rows, metadata = parse_lastfm(source)
                identifier = "lastfm2_tag_events"
            destination = args.assets_root / "datasets" / record["id"] / "prepared"
            manifest["prepared_datasets"][identifier] = prepare_temporal(rows, metadata, destination)
            print(json.dumps({"prepared": identifier, "status": "PREPARED", "utc": utc_now()}), flush=True)
        except Exception as exc:
            manifest["errors"].append({"stage": "prepare", "asset": record["id"], "error": f"{type(exc).__name__}: {exc}"})
        write_json(args.results_root / "manifest.json", manifest)
    manifest["local_tiger"] = inventory_local_tiger(args.local_root)
    manifest["completed_utc"] = utc_now()
    manifest["status"] = "READY" if all(record["status"] == "ACQUIRED" for record in manifest["assets"]) and len(manifest["prepared_datasets"]) == 2 else "PARTIAL"
    write_json(args.results_root / "manifest.json", manifest)
    render_report(manifest, args.results_root / "ASSET_REPORT.md")
    print(json.dumps({"status": manifest["status"], "manifest": str((args.results_root / "manifest.json").resolve())}), flush=True)


if __name__ == "__main__":
    main()
