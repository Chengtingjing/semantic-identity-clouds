"""Independently verify full-test rank-change counts from saved prediction pairs."""
import hashlib
import json
from pathlib import Path
import numpy as np

WORK = Path(__file__).resolve().parents[2] / "results" / "E13"
OUT = WORK / "rank_change"

def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

complete = load(OUT / "complete.json")
assert complete["passed"] and complete["all_original_transition_predictions_exactly_reproduced"]
assert digest(complete["source"]["path"]) == complete["source"]["sha256"]
verified = []
for row in complete["rows"]:
    assert row == load(OUT / (row["category"] + ".json"))
    assert digest(row["raw"]["path"]) == row["raw"]["sha256"]
    original_npz = next(x for x in row["input_bindings"] if Path(x["path"]).name == "native_test.npz")
    assert digest(original_npz["path"]) == original_npz["sha256"]
    with np.load(row["raw"]["path"], allow_pickle=False) as z:
        pair = {k: np.asarray(z[k]) for k in z.files}
    with np.load(original_npz["path"], allow_pickle=False) as z:
        original = {k: np.asarray(z[k]) for k in z.files}
    for key in ("user_id", "target_id"):
        assert np.array_equal(pair[key], original[key])
    active = pair["transition_predictions"]
    canonical = pair["same_model_canonical_only_predictions"]
    assert np.array_equal(active, original["predictions"])
    assert active.shape == canonical.shape == (row["users"], 10)
    assert len(set(pair["user_id"].tolist())) == row["users"]
    ordered = np.asarray([tuple(a) != tuple(b) for a, b in zip(active, canonical)])
    membership = np.asarray([frozenset(a) != frozenset(b) for a, b in zip(active, canonical)])
    assert np.array_equal(ordered, pair["changed_ordered_top10"])
    assert np.array_equal(membership, pair["changed_top10_set"])
    assert int(ordered.sum()) == row["changed_ordered_top10"]
    assert int(membership.sum()) == row["changed_top10_set"]
    assert abs(100 * int(ordered.sum()) / row["users"] - row["changed_ordered_top10_percent"]) < 1e-12
    for pred, prefix in ((active, "transition"), (canonical, "canonical_only")):
        assert all(len(set(v)) == 10 and min(v) > 0 for v in pred)
        ranks = [next((i + 1 for i, item in enumerate(p) if item == target), 0)
                 for p, target in zip(pred, pair["target_id"])]
        recall = sum(rank != 0 for rank in ranks) / len(ranks)
        ndcg = sum(1 / np.log2(rank + 1) if rank else 0 for rank in ranks) / len(ranks)
        assert abs(recall - row[prefix + "_recall"]) < 1e-12
        assert abs(ndcg - row[prefix + "_ndcg"]) < 1e-12
    verified.append(dict(category=row["category"], users=row["users"],
                         changed_ordered_top10=int(ordered.sum()),
                         changed_top10_membership=int(membership.sum()),
                         exact_original_predictions_verified=True))
result = dict(passed=True, categories=verified, full_test_rows=sum(x["users"] for x in verified),
              same_model_canonical_only_scoring_ablation=True,
              complete={"path":str(OUT/"complete.json"), "sha256":digest(OUT/"complete.json")},
              source={"path":str(Path(__file__)), "sha256":digest(__file__)})
with (OUT / "independent_verification.json").open("x", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False, indent=2)
print(json.dumps(result, ensure_ascii=False))

