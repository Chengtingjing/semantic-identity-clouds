"""Produce an evidence-bound, programmable LETTER training/alias-decoder design.

This planner inspects files and dependency metadata only. It does not import
downloaded code, start training, install packages, or fetch model weights.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

CATEGORIES = ["Beauty", "Toys_and_Games", "Sports_and_Outdoors", "CDs_and_Vinyl"]
SEEDS = [2024, 2025, 2026]
COMMIT = "8d0154e28de37dbb6e24871c508ad8ddb1921cda"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_record(path):
    path = Path(path)
    return {"path": str(path.resolve()), "exists": path.is_file(),
            "sha256": sha256(path) if path.is_file() else None, "bytes": path.stat().st_size if path.is_file() else None}


def package_record(package, reason, required=True):
    try:
        version = importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        version = None
    return {"package": package, "installed_version": version, "required_for_letter_tiger": required, "reason": reason}


def inspect_category(source_root, category):
    cache = source_root / "RPG/cache/AmazonReviews2014" / category / "processed"
    mapping_path, sequences_path = cache / "id_mapping.json", cache / "all_item_seqs.json"
    embedding_path = cache / "all-MiniLM-L6-v2.sent_emb"
    mapping, sequences = read_json(mapping_path), read_json(sequences_path)
    catalog_size = len(mapping["id2item"]) - 1
    assert catalog_size > 0
    ids = sorted(int(value) for item, value in mapping["item2id"].items() if int(value) > 0)
    assert ids == list(range(1, catalog_size + 1)), "Embedding row contract requires contiguous positive RPG item IDs"
    dimension = embedding_path.stat().st_size // (4 * catalog_size)
    assert dimension == 384 and embedding_path.stat().st_size == catalog_size * dimension * 4
    train_frequency = Counter(item for sequence in sequences.values() for item in sequence[:-2])
    assert all(item in mapping["item2id"] for sequence in sequences.values() for item in sequence)
    heldout_oov = {name: sum(sequence[index] not in train_frequency for sequence in sequences.values())
                   for name, index in [("validation", -2), ("test", -1)]}
    return {"category": category, "users": len(sequences), "catalog_items": catalog_size,
        "train_supported_items": len(train_frequency), "catalog_items_without_train_support": catalog_size - len(train_frequency),
        "heldout_targets_without_train_support": heldout_oov,
        "input_files": {"id_mapping": file_record(mapping_path), "sequences": file_record(sequences_path), "content_embeddings": file_record(embedding_path)},
        "content_embedding_format": {"dtype": "float32", "shape": [catalog_size, dimension], "format": "raw binary, no NPY header",
            "row_rule": "row = RPG item2id[raw_item] - 1; source pad ID0 is omitted from embeddings"},
        "id_conversion": {"letter_item_id": "RPG positive item ID - 1 (0 is a real LETTER item, not tensor padding)",
            "raw_user_id": "preserve original opaque sequence key in all evaluation exports",
            "letter_inter_json": "raw_user_id -> list of converted item IDs, with the final two interactions held out"},
        "quantizer_fit_mask": "only item rows with train-prefix support; encode the fixed full metadata catalog using the frozen learned quantizer",
        "catalog_scope": "fixed transductive metadata catalog; held-out behavioral targets never used in CF/RQ fitting or alias construction",
        "output_contract": {"input_dense": f"letter/{category}/content.float32.npy", "row_binding": f"letter/{category}/row_binding.json",
            "interactions": f"letter/{category}/{category}.inter.json", "cf_embeddings": f"letter/{category}/seed{{seed}}/cf32.pt",
            "quantizer_checkpoint": f"letter/{category}/seed{{seed}}/rqvae_best.pth",
            "base_ids": f"letter/{category}/seed{{seed}}/{category}.index.json",
            "generative_checkpoint": f"letter/{category}/seed{{seed}}/model/",
            "frozen_alias_receipt": f"letter/{category}/seed{{seed}}/alias_receipt.json",
            "predictions": f"letter/{category}/seed{{seed}}/{{policy}}/predictions.jsonl"}}


def make_design(args):
    repo = args.letter_root
    required_source = ["README.md", "RQ-VAE/main.py", "RQ-VAE/models/rqvae.py", "RQ-VAE/models/rq.py",
        "RQ-VAE/models/vq.py", "RQ-VAE/models/layers.py", "RQ-VAE/trainer.py", "RQ-VAE/generate_indices.py",
        "LETTER-TIGER/modeling_letter.py", "LETTER-TIGER/finetune.py", "LETTER-TIGER/data.py",
        "LETTER-TIGER/test.py", "LETTER-TIGER/generation_trie.py", "LETTER-TIGER/evaluate.py",
        "LETTER-TIGER/ckpt/TIGER/config.json", "LETTER-TIGER/ckpt/TIGER/spiece.model"]
    source_files = [file_record(repo / name) for name in required_source]
    assert all(record["exists"] for record in source_files)
    dependencies = [
        package_record("torch", "neural CF, RQ-VAE, LETTER encoder-decoder training"),
        package_record("numpy", "raw embedding conversion and reproducible ID binding"),
        package_record("transformers", "T5 config/tokenizer/LETTER model and generation; version adaptation required"),
        package_record("sentencepiece", "bundled local T5 tokenizer"),
        package_record("tokenizers", "semantic tokens and local tokenizer serialization"),
        package_record("accelerate", "Trainer device and mixed precision integration"),
        package_record("safetensors", "save fresh model weights without arbitrary pickle objects"),
        package_record("scikit-learn", "official RQ initialization KMeans"),
        package_record("scipy", "clustering dependencies"),
        package_record("k-means-constrained", "official codebook constrained clustering/diversity groups"),
        package_record("wandb", "official RQ imports; remote reporting must remain disabled"),
        package_record("tqdm", "official progress reporting"),
        package_record("deepspeed", "LETTER-LC-Rec optional distributed variant, not needed for local LETTER-TIGER", False),
        package_record("bitsandbytes", "LC-Rec optional quantized LLM training, not needed for random-init LETTER-TIGER", False),
        package_record("peft", "LC-Rec LoRA variant, not needed for LETTER-TIGER", False),
    ]
    native_config = read_json(repo / "LETTER-TIGER/ckpt/TIGER/config.json")
    return {"created_utc": datetime.now(timezone.utc).isoformat(), "status": "DESIGN_COMPLETE_PENDING_IMPLEMENTATION_AND_TRAINING",
        "execution_started": False, "experiment_complete": False, "e03_accepted": False,
        "source": {"repository": "https://github.com/HonghuiBao2000/LETTER", "commit": COMMIT,
            "paper": "Learnable Item Tokenization for Generative Recommendation, CIKM 2024",
            "paper_url": "https://arxiv.org/abs/2405.07314", "license": "not declared in downloaded repository; do not assign an invented license",
            "local_root": str(repo.resolve()), "files": source_files},
        "weights_policy": {"download_unknown_license_weights": False, "initialization": "random-init LETTER(T5Config) as official finetune.py; local config/tokenizer only",
            "pretrained_checkpoint": None, "rq_quantizer_weights": "must train new neural weights; inherited RPG PQ outputs are not LETTER RQ-VAE",
            "use_cached_minilm_embeddings": True, "call_external_embedding_or_model_api": False},
        "resource_and_seed_contract": {"planned_seeds": SEEDS, "maximum_random_seeds_for_this_experiment": 3,
            "pipeline_seed": "same registered seed controls CF/RQ/LETTER, samplers and KMeans; official hardcoded seed42 must be overridden in local wrapper",
            "stop_rule": "stop scheduling further registered seeds only after a full paired cell family is validated and the prespecified evidence requirement is met; retain every observed result",
            "test_tuning": False, "native_beam": 20, "native_returned_coordinate_top_k": 10,
            "backend_specific_epochs_and_dimensions": "freeze below before opening test metrics; memory-driven batch/gradient-accumulation adjustments preserve effective batch"},
        "dependencies": dependencies,
        "categories": [inspect_category(args.source_root, category) for category in CATEGORIES],
        "stages": [
            {"id": "L0_inputs", "depends_on": [], "action": "Read and SHA-bind existing raw-user sequences, item2id/id2item and MiniLM float32 cache. Convert rows to NPY without changing order; save row_binding and original raw IDs.",
             "checks": ["384 dimensions and exactly N non-padding rows", "every interaction maps to a known source item", "hash and sample values agree with original binary", "train/validation/test remain original LOO", "all val/test labels retained separately, no future prefix counts"]},
            {"id": "L1_cf32", "depends_on": ["L0_inputs"], "action": "Train a real 32-dimensional SASRec CF encoder from train prefixes and export learned item embeddings excluding tensor padding. This is a prerequisite of LETTER collaborative alignment, not a substitute generative backend.",
             "implementation": "trace the acquired official kang205/SASRec source; modern PyTorch adaptation must be explicitly labelled and preserve causal attention/BCE negatives/position embeddings",
             "proposed_fixed_config": {"hidden_dim": 32, "max_history": 20, "blocks": 2, "heads": 1, "dropout": 0.2, "lr": 0.001, "epochs_cap": 200, "validation_patience": 20, "selection": "validation NDCG@10; no test selection"},
             "checks": ["training pairs entirely before each user's final two items", "full source item binding", "neural checkpoint hash and CF export shape [N,32]", "no zero/PQ/proxy vector substitutes", "model adaptation/config differs from published result tables and is disclosed"]},
            {"id": "L2_rqvae", "depends_on": ["L0_inputs", "L1_cf32"], "action": "Import and train official RQVAE encoder, decoder, residual codebooks, CF alignment and codebook-diversity regularization on train-supported item rows. Preserve original emb_idx so CF rows remain aligned.",
             "fixed_config_from_official_train_script_and_defaults": {"input_dim": 384, "num_emb_list": [256,256,256,256], "e_dim": 32,
                 "layers": [2048,1024,512,256,128,64], "alpha": 0.01, "beta": 0.0001, "quant_loss_weight": 1.0,
                 "lr": 0.001, "weight_decay": 0.0001, "batch_size": 1024, "epochs_cap": 20000, "eval_every_epochs": 2000,
                 "kmeans_init": True, "kmeans_iters": 100, "n_clusters": 10, "sk_epsilons": [0.0,0.0,0.0,0.003], "sk_iters": 50},
             "selection": "original unsupervised training reconstruction+collision criterion, without held-out recommendation targets; record every checkpoint criterion. No post-test tokenizer selection.",
             "checks": ["nonzero encoder/decoder/codebook gradients and changed neural weights", "CF loss plus beta diversity term actually enabled", "finite reconstruction/quant/CF/total losses", "save full config/state plus fit-item mask", "never use raw .sem_ids as a neural quantizer checkpoint"]},
            {"id": "L3_unique_sid", "depends_on": ["L2_rqvae"], "action": "Freeze selected neural RQ-VAE and use its get_indices to encode fixed catalog embeddings; apply official Sinkhorn collision handling up to its declared 20 retries, then inspect complete-code ownership.",
             "collision_boundary": "If any full-code collision remains, stop the unique-owner audit cell. A deterministic extra collision suffix for all items is a separate declared adapter variant, introduced before generative training and kept identical for every policy; it cannot be silently described as unmodified official LETTER.",
             "checks": ["each full SID has exactly one catalog owner", "semantic stage tokens remain distinct by position", "RQ outputs, neural checkpoint and ID order have hashes", "padding/EOS are never treated as real items"]},
            {"id": "L4_letter_generation", "depends_on": ["L3_unique_sid"], "action": "Load the bundled local T5 config/tokenizer, add the semantic position tokens, construct the actual official LETTER class with random weights, and train its ranking-temperature loss on real sequence-prefix targets. Save fresh trained generative weights.",
             "architecture": native_config, "fixed_config_from_official_run_train": {"lr": 0.0005, "epochs_cap": 200, "weight_decay": 0.01,
                 "effective_batch": 512, "gradient_accumulation": 2, "warmup_ratio": 0.01, "scheduler": "cosine", "temperature": 1.0,
                 "max_history_items": 20, "early_stopping_patience": 20, "selection": "validation loss, matching official Trainer behavior; separately record validation NDCG/alias trace"},
             "checks": ["official LETTER ranking_loss/model used rather than a random quantizer or RPG scorer", "real train labels and all required losses", "validation only model selection", "source compatibility patches recorded", "save config/tokenizer/safetensors/optimizer/seed/commands", "report_to=[] and no remote WandB logging"]},
            {"id": "L5_alias_decoder", "depends_on": ["L4_letter_generation"], "action": "Freeze trained LETTER weights. Build train-only receipt and matched-null clouds on the new neural SIDs. Use official Trie plus model.generate; parse every completed SID back to its unique owner, exclude actually visited owners, deduplicate item ranks and retain coordinate scores.",
             "allocation": "joint deterministic feasible recipient set; base+at most one alias per recipient; exact recipient capacity/train support and declared donor bins matched across policies; never copy/rebind another item's full SID",
             "position_rule": "evaluate four single learned-codebook positions on validation under the same predefined policies/budget; freeze an active legal position by trace criterion and deterministic tie-break before test. No assumption of semantic coarse-to-fine order; do not edit a separately added owner-disambiguation suffix.",
             "position_selection": "first numeric position with at least one validation query showing returned-alias use and item-ranking change; if none, preserve no-activation outcome instead of choosing from test",
             "budget": {"beam": 20, "returned_sequences": 10, "do_sample": False, "complete_code_trie": True, "no_extra_candidates_to_fill_duplicate_items": True},
             "exports": ["raw user ID", "target raw/catalog ID", "native token sequence and sequence score", "coordinate owner/index", "item predictions", "alias entering returned top10", "first/winning alias per item", "target/item rank changes", "NDCG/Recall and matched residual", "wall time/memory"]},
            {"id": "L6_acceptance", "depends_on": ["L5_alias_decoder"], "action": "Run the complete frozen-model policy family locally on all four registered categories. Validate ownership, same users/targets, capacity/support masks and hashes; compute paired user-cluster intervals preserving all observed pipeline seeds.",
             "component_complete_requires": ["actual neural RQ and generative checkpoints", "full per-user policy family and legal-owner/visited checks", "real returned-alias and item-ranking effect counters", "all measured positive/zero/negative outcomes retained"],
             "e03_evidence_requirement": "At least one real additional generative backend has observed alias activation and a real item-ranking effect under a verified fair policy family; positive accuracy gains are reported only if measured and supported by intervals.",
             "no_activation": "A completed run with no effect stays a boundary result; it does not complete the required activation evidence. Known-signal E04 is complementary and not relabelled as real-data E03."},
        ],
        "compatibility_work": [
            {"source": "RQ-VAE/main.py", "issue": "hardcoded seed42 and generic datasets/models/trainer imports", "local_adapter": "pass registered seed; import official models under unique package namespace; avoid collisions with HuggingFace datasets and other repositories"},
            {"source": "RQ-VAE/trainer.py", "issue": "KMeansConstrained and KMeans version defaults; WandB imports", "local_adapter": "pin/record package versions and KMeans n_init behavior, use registered seed, disable remote logging; preserve constrained diversity groups"},
            {"source": "RQ-VAE/generate_indices.py", "issue": "top-level argparse/CUDA/checkpoint side effects and strict=False state loading", "local_adapter": "wrap pure RQVAE/get_indices calls; strict-load the newly trained neural weights; explicitly supply trained alpha/beta/CF binding and deterministic output paths"},
            {"source": "LETTER-TIGER/finetune.py", "issue": "top-level CUDA_VISIBLE_DEVICES override and outdated TrainingArguments evaluation_strategy", "local_adapter": "call official class from a local wrapper, preserve authorized device, use current API eval_strategy, report_to=[], and documented effective batch"},
            {"source": "LETTER-TIGER/modeling_letter.py", "issue": "older transformers internal imports and forward API", "local_adapter": "compatibility patch only; compare loss/logits against official mathematical ranking_loss at frozen temperature; retain full implementation identity and hashes"},
            {"source": "LETTER-TIGER/test.py/evaluate.py", "issue": "hardcoded online t5-small loads, CUDA override, shuffled test data, coordinate-string-only hit computation", "local_adapter": "local config/tokenizer only; native generation with complete trie, stable explicit user IDs, alias-to-owner decoding, visited masks and paired item-level metrics"},
        ],
        "separate_optional_extension": {"name": "neutral-union alias training", "belongs_to": "E13/joint-training extension",
            "default_enabled": False, "description": "A separate checkpoint may train equally on a union of train-only policy aliases to study co-adaptation; union ownership must be unique and supervision/budget equal. It cannot silently replace frozen base-only E03 or support a no-retraining claim."}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--letter-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    design = make_design(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    candidate = args.output.with_name(args.output.name + ".partial")
    candidate.write_text(json.dumps(design, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(candidate, args.output)
    missing = [item["package"] for item in design["dependencies"] if item["required_for_letter_tiger"] and item["installed_version"] is None]
    print(json.dumps({"status": design["status"], "categories": len(design["categories"]),
        "missing_required_packages": missing, "training_started": False, "output": str(args.output.resolve())}), flush=True)


if __name__ == "__main__":
    main()
