import argparse
import os
from pathlib import Path
import posixpath


REPRODUCTION_CONFIGS = {
    "Sports_and_Outdoors": {
        "lr": 0.003,
        "temperature": 0.03,
        "n_codebook": 16,
        "num_beams": 100,
        "n_edges": 30,
        "propagation_steps": 5,
    },
    "Beauty": {
        "lr": 0.01,
        "temperature": 0.03,
        "n_codebook": 32,
        "num_beams": 20,
        "n_edges": 200,
        "propagation_steps": 3,
    },
    "Toys_and_Games": {
        "lr": 0.003,
        "temperature": 0.03,
        "n_codebook": 16,
        "num_beams": 200,
        "n_edges": 20,
        "propagation_steps": 3,
    },
    "CDs_and_Vinyl": {
        "lr": 0.001,
        "temperature": 0.03,
        "n_codebook": 64,
        "num_beams": 20,
        "n_edges": 500,
        "propagation_steps": 5,
    },
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Preflight checks for the original RPG KDD'25 reproduction settings."
    )
    parser.add_argument(
        "--category",
        choices=sorted(REPRODUCTION_CONFIGS),
        default="Beauty",
        help="Amazon Reviews 2014 category to check.",
    )
    parser.add_argument(
        "--cache_dir",
        default="cache",
        help="RPG cache directory.",
    )
    parser.add_argument(
        "--sent_emb_model",
        default="text-embedding-3-large",
        help="Embedding model name or OpenAI-compatible slug.",
    )
    parser.add_argument(
        "--require_cached_embeddings",
        action="store_true",
        help="Fail unless text-embedding-3-large sentence embeddings already exist.",
    )
    parser.add_argument(
        "--require_cuda",
        action="store_true",
        help="Fail unless the active Python environment sees CUDA.",
    )
    return parser.parse_args()


def check_openai_package():
    try:
        import openai  # noqa: F401
    except Exception as exc:
        return False, f"openai package missing: {exc}"
    return True, "openai package available"


def check_torch_cuda():
    try:
        import torch
    except Exception as exc:
        return False, f"torch import failed: {exc}"

    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        return True, f"CUDA available: {name}"
    return False, f"CUDA not visible to torch ({torch.__version__})"


def check_embedding_api(api_key, base_url, model):
    try:
        from openai import OpenAI
        client_kwargs = {"api_key": api_key}
        if base_url:
            client_kwargs["base_url"] = base_url
        client = OpenAI(**client_kwargs)
        response = client.embeddings.create(
            model=model,
            input=["preflight embedding probe"],
        )
        dim = len(response.data[0].embedding)
        return True, f"{model} API reachable (dim={dim})"
    except Exception as exc:
        status = getattr(exc, "status_code", None)
        prefix = f"status={status}, " if status is not None else ""
        return False, f"{model} API probe failed: {prefix}{exc}"


def cache_paths(cache_dir, category, config, model):
    processed = Path(cache_dir) / "AmazonReviews2014" / category / "processed"
    model_base = posixpath.basename(model)
    emb = processed / f"{model_base}.sent_emb"
    sem = processed / (
        f"{model_base}_OPQ{config['n_codebook']},"
        f"IVF1,PQ{config['n_codebook']}x8.sem_ids"
    )
    return emb, sem


def main():
    args = parse_args()
    cfg = REPRODUCTION_CONFIGS[args.category]
    failures = []

    print(f"Category: {args.category}")
    print("README reproduction hyperparameters:")
    for key, value in cfg.items():
        print(f"  --{key}={value}")
    print("Default original settings expected from config.yaml:")
    print(f"  --sent_emb_model={args.sent_emb_model}")
    print("  --sent_emb_dim=3072")
    print("  --sent_emb_pca=512")
    print("  --epochs=150")
    print("  --metadata=sentence")

    ok, msg = check_openai_package()
    print(f"[{'OK' if ok else 'MISS'}] {msg}")
    if not ok:
        failures.append(msg)

    api_key = os.environ.get("OPENAI_API_KEY", "")
    if api_key.strip():
        print(f"[OK] OPENAI_API_KEY is set (length={len(api_key)})")
    else:
        msg = "OPENAI_API_KEY is not set; embedding generation cannot start without a cached file"
        print(f"[MISS] {msg}")

    base_url = os.environ.get("OPENAI_BASE_URL", "")
    if base_url.strip():
        print(f"[OK] OPENAI_BASE_URL is set: {base_url}")

    ok, msg = check_torch_cuda()
    print(f"[{'OK' if ok else 'MISS'}] {msg}")
    if args.require_cuda and not ok:
        failures.append(msg)

    emb, sem = cache_paths(args.cache_dir, args.category, cfg, args.sent_emb_model)
    if emb.exists():
        print(f"[OK] cached embeddings: {emb} ({emb.stat().st_size} bytes)")
    else:
        msg = f"cached embeddings missing: {emb}"
        print(f"[MISS] {msg}")
        if api_key.strip():
            ok, probe_msg = check_embedding_api(api_key, base_url, args.sent_emb_model)
            print(f"[{'OK' if ok else 'MISS'}] {probe_msg}")
            if not ok:
                failures.append(probe_msg)
        if args.require_cached_embeddings or not api_key.strip():
            failures.append(msg)

    if sem.exists():
        print(f"[OK] cached semantic IDs: {sem} ({sem.stat().st_size} bytes)")
    else:
        print(f"[INFO] cached semantic IDs missing: {sem}")
        print("       They will be generated after embeddings exist.")

    if failures:
        print("\nPreflight failed:")
        for failure in failures:
            print(f"  - {failure}")
        raise SystemExit(1)

    print("\nPreflight passed for starting an original-setting run.")


if __name__ == "__main__":
    main()
