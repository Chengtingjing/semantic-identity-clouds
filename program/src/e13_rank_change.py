"""Within-checkpoint E13 top-10 ranking perturbation audit under fixed learned weights and graph.

Compare each completed jointly trained transition model with itself after masking
alternate scoring slots. Keep its learned codes, parameters, native graph,
decoder budget, queries and start RNG fixed. Reproduce all original predictions
exactly before publishing any changed-list count.
"""
import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "results" / "E13"
OUT = WORK / "rank_change"
sys.path.insert(0, str(ROOT / "program/src"))
import numpy as np
import psutil
import torch
from e13_joint_core import JointModel
import rpg_audit

CATEGORIES = ("Beauty", "Toys_and_Games", "Sports_and_Outdoors")

def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def bind(path):
    path = Path(path)
    return {"path": str(path), "sha256": digest(path)}

def save(path, value):
    path = Path(path)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)

def verify_binding(path, expected):
    assert digest(path) == expected, str(path)
    return bind(path)

def metrics(pred, targets, n_items):
    assert pred.shape == (len(targets), 10)
    assert np.all((pred > 0) & (pred < n_items))
    assert np.all(np.diff(np.sort(pred, axis=1), axis=1) != 0)
    hit = pred == targets[:, None]
    return (hit / np.log2(np.arange(1, 11) + 1)).sum(1), hit.any(1).astype(float)

def decode(model, logits, versions, valid, graph, nodes, steps, beam):
    for _ in range(steps):
        neighbors = graph[nodes].reshape(len(nodes), -1)
        unique = [torch.unique(row) for row in neighbors]
        assert all(len(row) >= beam for row in unique)
        ids = torch.nn.utils.rnn.pad_sequence(unique, batch_first=True, padding_value=0)
        mask = valid[ids]
        scores = logits.gather(1, versions[ids].reshape(len(nodes), -1)).reshape(
            len(nodes), ids.shape[1], 2, model.digits).mean(-1)
        pooled = model.selector(scores, mask).masked_fill(ids == 0, -float("inf"))
        nodes = ids.gather(1, pooled.topk(beam, dim=1).indices)
    return nodes[:, :10]

def run_category(category):
    report_path = OUT / f"{category}.json"
    if report_path.exists():
        prior = read(report_path)
        assert prior["passed"] and prior["source"] == bind(__file__)
        for item in prior["input_bindings"] + [prior["raw"]]:
            verify_binding(item["path"], item["sha256"])
        print(json.dumps({"reused_complete": category, "changed_ordered_top10": prior["changed_ordered_top10"]}), flush=True)
        return prior
    folder = ROOT / "results/E13/seed2024/learnable_quantizer" / category / "transition"
    meta_path = folder / "native_test.json"
    train_path = folder / "training.json"
    meta, train = read(meta_path), read(train_path)
    ident = meta["identity"]
    assert ident["stage"] == "learnable_quantizer" and ident["policy"] == "transition"
    assert ident["seed"] == train["training_seed"] == 2024 and train["complete"]
    assert not train["selection_uses_test"]
    assert ident["training_identity"] == train["identity"]
    assert ident["trained_checkpoint_sha256"] == train["best_checkpoint_sha256"]
    inputs = [bind(meta_path), bind(train_path)]
    inputs.append(verify_binding(folder / "native_test.npz", meta["npz_sha256"]))
    inputs.append(verify_binding(train["best_checkpoint"], train["best_checkpoint_sha256"]))
    inputs.append(verify_binding(folder / "hard_base.npy", train["hard_base_sha256"]))
    graph_info = ident["trained_graph"]
    inputs.append(verify_binding(graph_info["path"], graph_info["graph_sha256"]))
    inputs.append(verify_binding(Path(graph_info["path"]).with_suffix(".json"), graph_info["metadata_sha256"]))
    qref = ident["query_test_receipt"]
    inputs.append(verify_binding(qref["path"], qref["npz_sha256"]))
    cloud_path = folder.parent / "hard_clouds.npz"
    cloud_meta_path = folder.parent / "hard_clouds.json"
    cloud_meta = read(cloud_meta_path)
    assert cloud_meta == ident["hardening_receipt"]
    inputs.extend([bind(cloud_meta_path), verify_binding(cloud_path, cloud_meta["npz_sha256"])])
    for item in train["identity"]["source"]:
        inputs.append(verify_binding(item["path"], item["sha256"]))

    with np.load(folder / "native_test.npz", allow_pickle=False) as z:
        original = {k: np.asarray(z[k]) for k in z.files}
    with np.load(qref["path"], allow_pickle=False) as z:
        data = {k: np.asarray(z[k]) for k in z.files}
    assert np.array_equal(data["user_id"], original["user_id"])
    assert np.array_equal(data["target_id"], original["target_id"])
    assert len(np.unique(data["user_id"])) == len(data["user_id"])
    with np.load(cloud_path, allow_pickle=False) as z:
        cloud, mask = np.asarray(z["transition"]), np.asarray(z["common_mask"])
    base = np.load(folder / "hard_base.npy", allow_pickle=False)
    assert np.array_equal(cloud[:, 0], base)
    assert hashlib.sha256(cloud.tobytes() + mask.tobytes()).hexdigest() == ident["cloud_mask_sha256"]

    audit = rpg_audit.FrozenRPG(category, 2024)
    assert audit.cfg == ident["native_budget"]
    u, t, x, lens = audit.queries("test")
    for actual, expected in ((u, data["user_id"]), (t, data["target_id"]),
                             (x, data["inputs"]), (lens, data["lens"])):
        assert np.array_equal(actual, expected)
    for key in ("split_sha256", "mapping_sha256"):
        assert audit.identity[key] == qref["identity"][key]
    checkpoint = torch.load(train["best_checkpoint"], map_location="cuda", weights_only=True)
    assert json.loads(json.dumps(checkpoint["identity"])) == train["identity"]
    base_t = torch.as_tensor(base, device="cuda")
    active_mask = torch.as_tensor(mask, device="cuda")
    canonical_mask = active_mask.clone()
    canonical_mask[:, 1] = False
    model = JointModel(audit.model, base_t, torch.zeros(audit.n, dtype=torch.long, device="cuda"),
                       active_mask).cuda()
    # Native inference uses hardened codes; the content quantizer is not invoked.
    native_state = {k: v for k, v in checkpoint["model"].items() if not k.startswith("quantizer.")}
    model.load_state_dict(native_state, strict=True)
    model.eval()
    del checkpoint, native_state
    versions = torch.as_tensor(cloud + np.arange(audit.d) * 256, device="cuda")
    graph = torch.as_tensor(np.load(graph_info["path"], allow_pickle=False), device="cuda")
    assert graph.shape == (audit.n, audit.cfg["edges"])
    n = len(data["lens"])
    active, canonical = np.zeros((n, 10), np.int64), np.zeros((n, 10), np.int64)
    beam, batch, steps = max(10, audit.cfg["beams"]), audit.cfg["batch"], audit.cfg["steps"]
    rng = torch.Generator(device="cuda").manual_seed(ident["evaluation_rng_seed"])
    start = time.perf_counter()
    with torch.inference_mode():
        for a in range(0, n, batch):
            b = min(a + batch, n)
            ii = torch.as_tensor(data["inputs"][a:b], device="cuda")
            ll = torch.as_tensor(data["lens"][a:b], device="cuda")
            logits = model.hard_query_logits(ii, ll, base_t).flatten(1)
            nodes = torch.randint(1, audit.n, (b - a, beam), generator=rng, device="cuda")
            active[a:b] = decode(model, logits, versions, active_mask, graph, nodes.clone(),
                                 steps, beam).cpu().numpy()
            canonical[a:b] = decode(model, logits, versions, canonical_mask, graph, nodes.clone(),
                                    steps, beam).cpu().numpy()
            assert np.array_equal(active[a:b], original["predictions"][a:b]), f"Original prediction mismatch {category} rows {a}:{b}"
            if a == 0 or b == n or a // batch % 100 == 0:
                print(f"RANK_AUDIT {category} {b}/{n} active predictions exactly reproduced", flush=True)
    andcg, arecall = metrics(active, data["target_id"], audit.n)
    cndcg, crecall = metrics(canonical, data["target_id"], audit.n)
    assert np.allclose(andcg, original["ndcg@10"], rtol=0, atol=1e-12)
    assert np.array_equal(arecall, original["recall@10"])
    changed = np.any(active != canonical, axis=1)
    set_changed = np.any(np.sort(active, axis=1) != np.sort(canonical, axis=1), axis=1)
    assert np.all(~set_changed | changed)
    for item in inputs:
        verify_binding(item["path"], item["sha256"])
    raw_path = OUT / f"{category}.npz"
    assert not raw_path.exists()
    np.savez_compressed(raw_path, user_id=data["user_id"], target_id=data["target_id"],
                        transition_predictions=active, same_model_canonical_only_predictions=canonical,
                        changed_ordered_top10=changed, changed_top10_set=set_changed,
                        transition_ndcg=andcg, canonical_only_ndcg=cndcg,
                        transition_recall=arecall, canonical_only_recall=crecall)
    result = dict(passed=True, category=category, training_seed=2024, users=n,
                  changed_ordered_top10=int(changed.sum()),
                  changed_ordered_top10_percent=float(changed.mean() * 100),
                  changed_top10_set=int(set_changed.sum()),
                  changed_top10_set_percent=float(set_changed.mean() * 100),
                  order_only_changes=int((changed & ~set_changed).sum()),
                  mean_top10_overlap=float(np.mean((active[:, :, None] == canonical[:, None, :]).any(2).sum(1))),
                  original_transition_predictions_exactly_reproduced=True,
                  transition_ndcg=float(andcg.mean()), canonical_only_ndcg=float(cndcg.mean()),
                  transition_recall=float(arecall.mean()), canonical_only_recall=float(crecall.mean()),
                  same_model_ndcg_delta=float((andcg - cndcg).mean()),
                  same_model_recall_delta=float((arecall - crecall).mean()),
                  matched_controls="Same selected transition checkpoint, learned hard codes, native transition graph, queries, beam/edge/step/batch budget and per-batch start nodes. Only alternate scoring slots masked.",
                  interpretation="Inference scoring ablation conditional on a transition-trained model and its graph; not a separately retrained static system or a canonical-graph rebuild.",
                  no_new_training_or_seed=True, does_not_increment_primary_E13_matrix=True,
                  duration_seconds=time.perf_counter()-start, source=bind(__file__),
                  input_bindings=inputs, raw=bind(raw_path))
    save(report_path, result)
    print(json.dumps({k: v for k, v in result.items() if k not in ("input_bindings", "matched_controls")}), flush=True)
    del graph, model, audit, base_t, active_mask, canonical_mask, versions, logits
    torch.cuda.empty_cache()
    return result

def main():
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / "complete.json").exists()
    rows = [run_category(c) for c in CATEGORIES]
    result = dict(passed=True, created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  pid=os.getpid(), created_epoch=psutil.Process().create_time(),
                  command=psutil.Process().cmdline(), source=bind(__file__), categories=list(CATEGORIES),
                  all_original_transition_predictions_exactly_reproduced=True,
                  training_seed=2024, no_training_or_experiment_status_writers=True, rows=rows)
    save(OUT / "complete.json", result)
    print("PASS supplementary rank-change audit across all three full test sets", flush=True)

if __name__ == "__main__":
    main()

