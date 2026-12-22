"""Independent train-query/logit cache for learned E10 pooling.

Does not modify FrozenRPG identity or parent E02 val/test caches. Train targets
belong to sequence[:-2]; the last two interactions are never gate-training data.
Complete matching parent val/test caches may be read, otherwise independent E10
caches are built. This module has no execution side effects on import.
"""
from __future__ import annotations
import hashlib
import json
import os
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from common import ROOT, sha256, write_json, progress, utc
from rpg_audit import FrozenRPG


class TrainingAudit(FrozenRPG):
    def __init__(self, category, seed=2024, temperature=0.07):
        super().__init__(category, seed, temperature)
        self.training_identity = {
            **self.identity,
            "training_audit_source_sha256": sha256(__file__),
            "train_query_protocol": "one next-item query per user: history=sequence[:-2], target=history[-1], context=history[:-1][-50:]",
            "heldout_events_used_in_training": False,
        }

    def queries(self, split):
        if split != "train":
            return super().queries(split)
        users, targets, inputs, lengths = [], [], [], []
        for user, sequence in self.sequences.items():
            history = sequence[:-2]
            if len(history) < 2:
                continue
            context = [self.item2id[item] for item in history[:-1][-50:]]
            users.append(user)
            targets.append(self.item2id[history[-1]])
            lengths.append(len(context))
            inputs.append(context + [0] * (50 - len(context)))
        if not users:
            raise ValueError("No valid train next-item queries")
        return (np.asarray(users), np.asarray(targets, np.int64),
                np.asarray(inputs, np.int64), np.asarray(lengths, np.int64))

    def cache_logits(self, split, experiment="E10", batch=64):
        if split not in {"train", "val", "test"}:
            raise ValueError(split)
        users, targets, inputs, lengths = self.queries(split)
        if split != "train":
            parent_folder = ROOT / "program/cache/logits" / self.category / f"seed{self.seed}" / split
            parent_array, parent_meta = parent_folder / "token_logits.npy", parent_folder / "identity.json"
            expected = {**self.identity, "split": split, "n_users": len(users), "complete": True}
            if parent_array.exists() and parent_meta.exists():
                if json.loads(parent_meta.read_text(encoding="utf-8")) == expected:
                    data = np.load(parent_array, mmap_mode="r")
                    if data.shape != (len(users), self.d * 256):
                        raise ValueError("Completed parent logit-cache shape mismatch")
                    return data, users, targets
                # Never overwrite a parent cache whose identity differs.
        folder = ROOT / "program/cache/e10_query_logits" / self.category / f"seed{self.seed}" / split
        folder.mkdir(parents=True, exist_ok=True)
        array_path, metadata_path = folder / "token_logits.npy", folder / "identity.json"
        row_hash = hashlib.sha256(users.tobytes() + targets.tobytes() + inputs.tobytes() + lengths.tobytes()).hexdigest()
        identity = {**self.training_identity, "split": split, "query_rows_sha256": row_hash,
                    "n_users": len(users), "complete": True}
        if array_path.exists() and metadata_path.exists():
            if json.loads(metadata_path.read_text(encoding="utf-8")) != identity:
                raise ValueError("Independent E10 logit-cache identity changed")
            data = np.load(array_path, mmap_mode="r")
            if data.shape != (len(users), self.d * 256):
                raise ValueError("Independent cache shape mismatch")
            return data, users, targets
        partial, partial_meta = folder / "token_logits.partial.npy", folder / "partial.json"
        completed = 0
        if partial.exists() and partial_meta.exists():
            state = json.loads(partial_meta.read_text(encoding="utf-8"))
            if state["identity"] != identity:
                raise ValueError("Partial independent cache identity changed")
            completed = state["done"]
            output = np.lib.format.open_memmap(partial, mode="r+")
        else:
            output = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float32, shape=(len(users), self.d * 256))
        started = time.perf_counter()
        with torch.inference_mode():
            for start in range(completed, len(users), batch):
                stop = min(start + batch, len(users))
                item_ids = torch.as_tensor(inputs[start:stop], device="cuda")
                lens = torch.as_tensor(lengths[start:stop], device="cuda")
                hidden = self.model.gpt2(
                    inputs_embeds=self.model.gpt2.wte(self.model.item_id2tokens[item_ids]).mean(-2),
                    attention_mask=(item_ids != 0).long(),
                ).last_hidden_state
                hidden = hidden[torch.arange(stop-start, device="cuda"), lens-1]
                token_embedding = F.normalize(self.model.gpt2.wte.weight[1:-1], dim=-1).view(self.d, 256, -1)
                logits = torch.stack([
                    F.log_softmax(F.normalize(self.model.pred_heads[k](hidden), dim=-1) @ token_embedding[k].T / self.temperature, dim=-1)
                    for k in range(self.d)
                ], dim=1).reshape(stop-start, -1)
                output[start:stop] = logits.cpu().numpy()
                output.flush()
                write_json(partial_meta, {"identity": identity, "done": stop, "updated_utc": utc()})
                if start == completed or stop == len(users) or (start // batch) % 100 == 0:
                    print(f"E10 LOGITS {self.category} {split} {stop}/{len(users)} {100*stop/len(users):.2f}%", flush=True)
                    progress(experiment, "independent_query_logits", stop, len(users), category=self.category, split=split)
        del output
        os.replace(partial, array_path)
        write_json(metadata_path, identity)
        np.savez_compressed(folder / "users_targets.npz", user_id=users, target_id=targets)
        write_json(folder / "cache_compute.json", {
            "elapsed_seconds_this_pass": time.perf_counter() - started,
            "resumed_queries": completed, "queries": len(users), "logit_bytes": array_path.stat().st_size,
            "frozen_checkpoint_sha256": self.identity["checkpoint_sha256"],
            "parent_val_test_caches_modified": False,
        })
        return np.load(array_path, mmap_mode="r"), users, targets
