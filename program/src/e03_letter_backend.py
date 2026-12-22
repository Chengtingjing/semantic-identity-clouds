"""Real train-only LETTER pipeline: CF -> neural RQ-VAE -> LETTER -> native audit.

All four categories and all four learned positions are declared before test.
This program never accepts a geometry proxy, inherited PQ IDs or random weights
as an evaluated trained backend. GPU starts belong to the central scheduler.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from transformers import T5Config, T5Tokenizer, get_cosine_schedule_with_warmup

import letter_support as support
from e03_tiger import decode_prediction


def fixed_design():
    return {'backend': 'official LETTER local compatibility adapter', 'source_commit': support.COMMIT,
        'categories': support.CATEGORIES, 'master_seeds': [2024, 2025, 2026], 'maximum_master_seeds': 3,
        'test_parameter_selection': False, 'learned_positions': list(support.LEARNED_POSITIONS),
        'position_rule': 'predeclare and execute all four learned positions; retain every zero/negative/positive result',
        'cf': {'implementation': 'modern causal PyTorch adaptation of kang205/SASRec', 'dimension': 32,
               'history': 20, 'blocks': 2, 'heads': 1, 'dropout': 0.2, 'lr': 0.001,
               'train_batch': 512, 'epochs_cap': 200, 'patience': 20, 'selection': 'validation full-catalog CE loss'},
        'rq': {'learned_codebooks': [256] * 4, 'dimension': 32, 'layers': [2048, 1024, 512, 256, 128, 64],
               'alpha_cf': 0.01, 'beta_diversity': 0.0001, 'mu_commitment': 0.25,
               'lr': 0.001, 'weight_decay': 0.0001, 'batch': 1024, 'epochs_cap': 20000,
               'validation_fraction_of_train_supported_metadata_rows': 0.10,
               'evaluation_every_epochs': 100, 'patience_evaluations': 20,
               'selection': 'official total reconstruction+quantization/diversity+CF loss on fixed validation metadata rows',
               'sk_epsilons': [0, 0, 0, 0.003], 'sk_iters': 50,
               'collision_handling': 'official frozen-weight per-collision Sinkhorn, at most20 retries; if residual collision, declared unique-owner suffix before generation training'},
        'letter': {'initialization': 'fresh random official LETTER(T5Config), local tokenizer/config only',
                   'lr': 0.0005, 'weight_decay': 0.01, 'effective_batch': 512, 'micro_batch': 32,
                   'epochs_cap': 200, 'patience': 20, 'warmup_ratio': 0.01,
                   'scheduler': 'cosine', 'temperature': 1, 'max_history': 20,
                   'selection': 'validation teacher-forced ranking loss', 'precision': 'float32'},
        'evaluation': {'native_beam': 20, 'returned_coordinates': 10, 'do_sample': False,
                       'complete_official_trie': True, 'visited_owner_mask': True,
                       'aggregation': 'deduplicate by unique item owner in returned top10; no refill'},
        'stop_rule': 'finish all category×position×policy cells; verify training/ownership/fairness/actual activation; then decide next master seed; retain all outcomes',
        'reporting': 'component completion, alias activation, rank change, and accuracy support are distinct'}


def paths(args, category):
    category_root = args.output / category
    return category_root, category_root / ('seed' + str(args.seed))


def load_inputs(args, category):
    category_root, seed_root = paths(args, category)
    receipt = support.read_json(category_root / 'inputs_receipt.json')
    for filename, expected in receipt['output_hashes'].items():
        if support.digest(filename) != expected:
            raise ValueError('Input hash mismatch: ' + filename)
    content = np.load(category_root / 'content.npy', mmap_mode='r')
    interactions = support.read_json(category_root / 'interactions.json')
    return category_root, seed_root, content, interactions, receipt


def completion(root, stage):
    path = root / 'stages' / (stage + '.json')
    if not path.exists():
        return None
    receipt = support.read_json(path)
    if receipt['status'] != 'COMPLETE':
        raise ValueError('Invalid completed training stage status')
    for filename, expected in receipt['output_hashes'].items():
        if support.digest(filename) != expected:
            raise ValueError('Completed stage artifact changed: ' + filename)
    return receipt


def gradients(model):
    result = {}
    for label in ['encoder', 'decoder', 'rq', 'item', 'shared', 'lm_head']:
        values = [float(parameter.grad.detach().float().norm().item()) for name, parameter in model.named_parameters()
                  if (name == label or name.startswith(label + '.')) and parameter.grad is not None]
        if values:
            result[label] = sum(values)
    return result


def cf_arrays(interactions, catalog, rng):
    users = list(interactions)
    x, y, negative = [], [], []
    for user in users:
        train = interactions[user][:-2]
        observed = set(train)
        if len(observed) >= catalog:
            raise ValueError('No valid unobserved training negative')
        sequence = [item + 1 for item in train[-21:]]
        a, b = sequence[:-1], sequence[1:]
        c = []
        for _ in b:
            item = int(rng.integers(catalog))
            while item in observed:
                item = int(rng.integers(catalog))
            c.append(item + 1)
        x.append([0] * (20 - len(a)) + a)
        y.append([0] * (20 - len(b)) + b)
        negative.append([0] * (20 - len(c)) + c)
    return torch.tensor(x), torch.tensor(y), torch.tensor(negative)


def cf_validation(model, interactions, device, batch=256):
    values = []
    users = list(interactions)
    model.eval()
    with torch.inference_mode():
        for offset in range(0, len(users), batch):
            sequences = [interactions[user] for user in users[offset:offset + batch]]
            histories = [[item + 1 for item in sequence[:-2][-20:]] for sequence in sequences]
            inputs = torch.tensor([[0] * (20 - len(history)) + history for history in histories], device=device)
            target = torch.tensor([sequence[-2] for sequence in sequences], device=device)
            representation = model(inputs)[:, -1]
            logits = representation @ model.item.weight[1:].T
            loss = F.cross_entropy(logits, target, reduction='none')
            values.extend(loss.cpu().tolist())
    return float(np.mean(values))


def train_cf(args, category):
    _, root, content, interactions, input_receipt = load_inputs(args, category)
    old = completion(root, 'cf')
    if old:
        support.progress(category, 'cf_resumed_complete', 1, 1)
        return old
    support.seed_all(args.seed)
    device = torch.device(args.device)
    model = support.LocalSASRec(len(content)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    initial = support.tensor_hash(model.state_dict())
    state_path, best_path = root / 'state/cf_latest.pt', root / 'cf_best.pt'
    start, best, bad, history, first_grad = 0, float('inf'), 0, [], None
    if state_path.exists():
        state = torch.load(state_path, map_location=device, weights_only=True)
        model.load_state_dict(state['model'], strict=True)
        optimizer.load_state_dict(state['optimizer'])
        start, best, bad, history = state['epoch'], state['best'], state['bad'], state['history']
        first_grad, initial = state['first_grad'], state['initial_hash']
        support.restore_rng(state['rng'])
    for epoch in range(start, 200):
        model.train()
        rng = np.random.default_rng(args.seed + epoch)
        x, y, negative = cf_arrays(interactions, len(content), rng)
        order = rng.permutation(len(x))
        total_loss, pairs = 0.0, 0
        for offset in range(0, len(order), 512):
            selection = order[offset:offset + 512]
            a, b, c = x[selection].to(device), y[selection].to(device), negative[selection].to(device)
            output = model(a)
            mask = b != 0
            positive_logits = (output * model.item(b)).sum(-1)[mask]
            negative_logits = (output * model.item(c)).sum(-1)[mask]
            loss = F.binary_cross_entropy_with_logits(positive_logits, torch.ones_like(positive_logits)) + \
                   F.binary_cross_entropy_with_logits(negative_logits, torch.zeros_like(negative_logits))
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite CF loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if first_grad is None:
                first_grad = gradients(model)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
            total_loss += float(loss.item()) * int(mask.sum())
            pairs += int(mask.sum())
        validation = cf_validation(model, interactions, device)
        entry = {'epoch': epoch + 1, 'training_bce_loss': total_loss / pairs,
                 'validation_full_catalog_ce_loss': validation, 'training_pairs': pairs}
        history.append(entry)
        if validation < best:
            best, bad = validation, 0
            support.atomic_torch(best_path, {'model': model.state_dict(), 'epoch': epoch + 1,
                'validation_loss': best, 'initial_hash': initial, 'first_grad': first_grad})
        else:
            bad += 1
        support.atomic_torch(state_path, {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
            'epoch': epoch + 1, 'best': best, 'bad': bad, 'history': history,
            'initial_hash': initial, 'first_grad': first_grad, 'rng': support.rng_state()})
        support.progress(category, 'cf_training', epoch + 1, 200, validation_loss=validation, patience_used=bad)
        if bad >= 20:
            break
    selected = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(selected['model'], strict=True)
    cf_path = root / 'cf32.npy'
    root.mkdir(parents=True, exist_ok=True)
    np.save(cf_path, model.item.weight[1:].detach().cpu().numpy(), allow_pickle=False)
    final = support.tensor_hash(model.state_dict())
    if final == initial or not first_grad.get('item', 0) > 0:
        raise ValueError('CF weights were not demonstrably trained')
    receipt = {'status': 'COMPLETE', 'stage': 'cf', 'category': category, 'master_seed': args.seed,
        'implementation': 'local modern causal PyTorch SASRec adaptation; not published TF1 weights/results',
        'train_behavior_scope': 'source sequence[:-2] only; no future items in negative exclusion',
        'selected_epoch': selected['epoch'], 'selection': 'validation full-catalog CE loss', 'validation_loss': best,
        'initial_weight_hash': initial, 'selected_weight_hash': final, 'first_step_gradient_norms': first_grad,
        'history': history, 'export_shape': list(np.load(cf_path, mmap_mode='r').shape),
        'input_receipt_sha256': support.identity(input_receipt),
        'reference_source_hashes': {str(path.resolve()): support.digest(path) for path in
            [args.letter_root.parents[1] / 'sasrec_official/SASRec-e3738967fddab206d6eeb4fda433e7a7034dd8b1' / name
             for name in ['model.py', 'modules.py']]},
        'output_hashes': {str(path.resolve()): support.digest(path) for path in [best_path, cf_path]}, 'created_utc': support.utc()}
    support.save_json(root / 'stages/cf.json', receipt)
    return receipt


def rq_labels(model, seed, threads):
    return {str(index): support.constrained_groups(layer.embedding.weight.detach().cpu().numpy(), 10, seed, threads)[1]
            for index, layer in enumerate(model.rq.vq_layers)}


def rq_losses(model, content, rows, labels, device, train, optimizer=None, first_grad=None):
    model.train(train)
    sums = np.zeros(4, dtype=np.float64)
    ordered = np.random.permutation(rows) if train else rows
    for offset in range(0, len(ordered), 1024):
        selection = np.asarray(ordered[offset:offset + 1024])
        value = torch.from_numpy(np.asarray(content[selection]).copy()).to(device)
        with torch.set_grad_enabled(train):
            output, quant_loss, indices, dense = model(value, labels, use_sk=True)
            loss, cf_loss, recon, quant = model.compute_loss(output, quant_loss, torch.tensor(selection), dense, xs=value)
            if not all(torch.isfinite(x).item() for x in [loss, cf_loss, recon, quant]):
                raise ValueError('Nonfinite official RQ/CF/diversity loss')
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if first_grad is None:
                    first_grad = gradients(model)
                optimizer.step()
        sums += np.asarray([float(x.detach()) for x in [loss, cf_loss, recon, quant]]) * len(selection)
    return (sums / len(rows)).tolist(), first_grad


def train_rq(args, category):
    category_root, root, content, _, input_receipt = load_inputs(args, category)
    old = completion(root, 'rq')
    if old:
        support.progress(category, 'rq_resumed_complete', 1, 1)
        return old
    if not completion(root, 'cf'):
        raise ValueError('Trained CF checkpoint prerequisite missing')
    support.seed_all(args.seed)
    _, RQVAE, _, compat = support.load_official(args.letter_root, args.output / 'compatibility', args.seed, args.cpu_threads)
    device = torch.device(args.device)
    cf = np.load(root / 'cf32.npy')
    assert cf.shape == (len(content), 32) and np.isfinite(cf).all()
    model = support.rq_model(RQVAE, cf, device)
    supported = np.flatnonzero(np.load(category_root / 'train_fit_mask.npy'))
    permutation = np.random.default_rng(args.seed).permutation(supported)
    val_count = max(256, math.ceil(len(permutation) * 0.10))
    validation_rows, fit_rows = np.sort(permutation[:val_count]), np.sort(permutation[val_count:])
    assert not set(fit_rows).intersection(validation_rows) and len(fit_rows) >= 256
    np.save(root / 'rq_fit_rows.npy', fit_rows, allow_pickle=False)
    np.save(root / 'rq_validation_rows.npy', validation_rows, allow_pickle=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    state_path, best_path = root / 'state/rq_latest.pt', root / 'rqvae_best.pt'
    start, best, bad, history, first_grad, initial = 0, float('inf'), 0, [], None, None
    if state_path.exists():
        state = torch.load(state_path, map_location=device, weights_only=True)
        model.load_state_dict(state['model'], strict=True)
        for layer in model.rq.vq_layers:
            layer.initted = True
        optimizer.load_state_dict(state['optimizer'])
        start, best, bad, history, first_grad, initial = state['epoch'], state['best'], state['bad'], state['history'], state['first_grad'], state['initial_hash']
        support.restore_rng(state['rng'])
    else:
        # Same official residual initialization, with chunked encoder execution.
        model.eval()
        with torch.inference_mode():
            latent = torch.cat([model.encoder(torch.from_numpy(np.asarray(content[fit_rows[offset:offset + 1024]]).copy()).to(device)).cpu()
                                for offset in range(0, len(fit_rows), 1024)]).to(device)
            model.rq.vq_ini(latent)
        initial = support.tensor_hash(model.state_dict())
    for epoch in range(start, 20000):
        labels = rq_labels(model, args.seed, args.cpu_threads)
        training, first_grad = rq_losses(model, content, fit_rows, labels, device, True, optimizer, first_grad)
        evaluation = epoch == 0 or (epoch + 1) % 100 == 0 or epoch + 1 == 20000
        entry = {'epoch': epoch + 1, 'train_total_loss': training[0], 'train_cf_loss': training[1],
                 'train_reconstruction_loss': training[2], 'train_quantization_plus_diversity_loss': training[3]}
        if evaluation:
            labels = rq_labels(model, args.seed, args.cpu_threads)
            validation, _ = rq_losses(model, content, validation_rows, labels, device, False)
            entry['validation_total_loss'] = validation[0]
            if validation[0] < best:
                best, bad = validation[0], 0
                support.atomic_torch(best_path, {'model': model.state_dict(), 'epoch': epoch + 1,
                    'validation_loss': best, 'labels': labels, 'initial_hash': initial, 'first_grad': first_grad})
            else:
                bad += 1
        history.append(entry)
        support.atomic_torch(state_path, {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
            'epoch': epoch + 1, 'best': best, 'bad': bad, 'history': history,
            'first_grad': first_grad, 'initial_hash': initial, 'rng': support.rng_state()})
        support.progress(category, 'rq_training', epoch + 1, 20000, **{key: value for key, value in entry.items() if key != 'epoch'}, patience_used=bad)
        if bad >= 20:
            break
    selected = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(selected['model'], strict=True)
    model.eval()
    for layer in model.rq.vq_layers:
        layer.initted = True
    labels = selected['labels']
    final = support.tensor_hash(model.state_dict())
    if initial == final or not all(first_grad.get(name, 0) > 0 for name in ['encoder', 'decoder', 'rq']):
        raise ValueError('Neural quantizer weights/gradients failed training proof')
    indices = []
    with torch.inference_mode():
        for offset in range(0, len(content), 64):
            values = torch.from_numpy(np.asarray(content[offset:offset + 64]).copy()).to(device)
            indices.extend(model.get_indices(values, labels, use_sk=False).cpu().tolist())
    retry_history = []
    for retry in range(20):
        groups = defaultdict(list)
        for item, code in enumerate(indices):
            groups[tuple(code)].append(item)
        collisions = [items for items in groups.values() if len(items) > 1]
        retry_history.append({'retry': retry, 'collision_groups': len(collisions), 'duplicate_items': sum(len(items) - 1 for items in collisions)})
        if not collisions:
            break
        with torch.inference_mode():
            for items in collisions:
                values = torch.from_numpy(np.asarray(content[items]).copy()).to(device)
                codes = model.get_indices(values, labels, use_sk=True).cpu().tolist()
                for item, code in zip(items, codes):
                    indices[item] = code
    groups = defaultdict(list)
    for item, code in enumerate(indices):
        groups[tuple(code)].append(item)
    residual = sum(len(items) - 1 for items in groups.values())
    suffix = residual > 0
    if suffix:
        for items in groups.values():
            for rank, item in enumerate(sorted(items)):
                indices[item].append(rank)
    assert len({tuple(code) for code in indices}) == len(content)
    mapping_path = root / 'index.json'
    support.save_json(mapping_path, {str(item): code for item, code in enumerate(indices)})
    receipt = {'status': 'COMPLETE', 'stage': 'rq', 'category': category, 'master_seed': args.seed,
        'source': 'official LETTER RQVAE with actual encoder/decoder/residual weights and CF/diversity losses',
        'cf_alpha': 0.01, 'diversity_beta': 0.0001, 'initial_weight_hash': initial, 'selected_weight_hash': final,
        'first_step_gradient_norms': first_grad, 'selected_epoch': selected['epoch'], 'validation_loss': selected['validation_loss'],
        'selection': 'fixed10% metadata rows drawn exclusively from train-supported catalog; official total loss; no held-out behavioral targets',
        'fit_rows': len(fit_rows), 'validation_rows': len(validation_rows), 'catalog_encoded': len(content),
        'learned_codebooks': 4, 'learned_positions': list(support.LEARNED_POSITIONS),
        'official_collision_retries': retry_history, 'residual_duplicates_before_suffix': residual,
        'owner_suffix_added': suffix, 'full_code_length': len(indices[0]),
        'collision_adapter': 'deterministic within-collision-group rank suffix for every item, introduced before LETTER training' if suffix else 'official4 learned codebooks only',
        'history': history, 'compatibility': compat,
        'output_hashes': {str(path.resolve()): support.digest(path) for path in [best_path, mapping_path, root / 'rq_fit_rows.npy', root / 'rq_validation_rows.npy']}, 'created_utc': support.utc()}
    support.save_json(root / 'stages/rq.json', receipt)
    return receipt


def tokenizer_for_mapping(args, root, mapping):
    tokenizer = T5Tokenizer.from_pretrained(args.letter_root / 'LETTER-TIGER/ckpt/TIGER', local_files_only=True,
                                          model_max_length=512, legacy=True)
    strings = [support.token_string(position, token) for position in range(4) for token in range(256)]
    if len(next(iter(mapping.values()))) == 5:
        strings += [support.token_string(4, token) for token in range(max(code[4] for code in mapping.values()) + 1)]
    tokenizer.add_tokens(strings)
    for code in list(mapping.values())[:64]:
        token_ids = support.code_tokens(tokenizer, code)
        if tokenizer.encode(''.join(support.token_string(position, token) for position, token in enumerate(code))) != token_ids + [1]:
            raise ValueError('Pretokenized sequence differs from official text tokenizer')
    model_root = root / 'model'
    tokenizer.save_pretrained(model_root)
    support.save_json(root / 'token_manifest.json', {'semantic_token_ids': {name: tokenizer.convert_tokens_to_ids(name) for name in strings},
        'vocabulary_size': len(tokenizer), 'pad_start_token_id': 0, 'eos_token_id': 1,
        'tokenizer_math': 'direct added-token IDs plus EOS independently equal official concatenated-string encoding'})
    return tokenizer


def gen_validation(model, loader, device):
    model.eval()
    total, tokens = 0.0, 0
    with torch.inference_mode():
        for batch in loader:
            labels = batch['labels'].to(device)
            output = model(input_ids=batch['input_ids'].to(device), attention_mask=batch['attention_mask'].to(device), labels=labels)
            count = int((labels != -100).sum())
            total += float(output.loss.item()) * count
            tokens += count
    return total / tokens


def train_letter(args, category):
    _, root, _, interactions, _ = load_inputs(args, category)
    old = completion(root, 'letter')
    if old:
        support.progress(category, 'letter_resumed_complete', 1, 1)
        return old
    if not completion(root, 'rq'):
        raise ValueError('Actual trained neural quantizer prerequisite missing')
    support.seed_all(args.seed)
    LETTER, _, _, compat = support.load_official(args.letter_root, args.output / 'compatibility', args.seed, args.cpu_threads)
    mapping = {int(item): code for item, code in support.read_json(root / 'index.json').items()}
    tokenizer = tokenizer_for_mapping(args, root, mapping)
    codes = {item: support.code_tokens(tokenizer, code) for item, code in mapping.items()}
    config = T5Config.from_pretrained(args.letter_root / 'LETTER-TIGER/ckpt/TIGER', local_files_only=True)
    config.vocab_size, config.use_cache, config.letter_temperature = len(tokenizer), False, 1.0
    device = torch.device(args.device)
    model = LETTER(config).to(device)
    model.set_hyper(1.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005, weight_decay=0.01)
    train = support.SequencePairs(interactions, codes, 'train')
    valid = support.SequencePairs(interactions, codes, 'val')
    generator = torch.Generator().manual_seed(args.seed)
    loader = torch.utils.data.DataLoader(train, batch_size=32, shuffle=True, generator=generator,
        num_workers=0, collate_fn=support.collate_pairs, pin_memory=device.type == 'cuda')
    validation_loader = torch.utils.data.DataLoader(valid, batch_size=32, shuffle=False, num_workers=0, collate_fn=support.collate_pairs)
    total_steps = math.ceil(len(train) / 512) * 200
    scheduler = get_cosine_schedule_with_warmup(optimizer, math.ceil(total_steps * 0.01), total_steps)
    initial = support.tensor_hash(model.state_dict())
    state_path, best_path = root / 'state/letter_latest.pt', root / 'letter_best.pt'
    start, best, bad, history, first_grad, optimizer_steps = 0, float('inf'), 0, [], None, 0
    if state_path.exists():
        state = torch.load(state_path, map_location=device, weights_only=True)
        model.load_state_dict(state['model'], strict=True)
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        start, best, bad, history = state['epoch'], state['best'], state['bad'], state['history']
        first_grad, initial, optimizer_steps = state['first_grad'], state['initial_hash'], state['optimizer_steps']
        generator.set_state(state['loader_generator'].cpu())
        support.restore_rng(state['rng'])
    for epoch in range(start, 200):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss, seen, accumulated = 0.0, 0, 0
        for batch_index, batch in enumerate(loader):
            count = len(batch['rows'])
            output = model(input_ids=batch['input_ids'].to(device), attention_mask=batch['attention_mask'].to(device), labels=batch['labels'].to(device))
            if not torch.isfinite(output.loss):
                raise ValueError('Nonfinite official LETTER ranking loss')
            (output.loss * count / 512).backward()
            accumulated += count
            total_loss += float(output.loss.item()) * count
            seen += count
            if accumulated == 512 or batch_index + 1 == len(loader):
                if accumulated < 512:
                    for parameter in model.parameters():
                        if parameter.grad is not None:
                            parameter.grad.mul_(512 / accumulated)
                if first_grad is None:
                    first_grad = gradients(model)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                optimizer_steps += 1
                accumulated = 0
            if batch_index % 100 == 0 or batch_index + 1 == len(loader):
                support.progress(category, 'letter_training_epoch', seen, len(train), epoch=epoch + 1,
                                 epochs_cap=200, optimizer_steps=optimizer_steps)
        validation = gen_validation(model, validation_loader, device)
        entry = {'epoch': epoch + 1, 'train_ranking_loss': total_loss / seen,
                 'validation_ranking_loss': validation, 'training_pairs': seen, 'optimizer_steps': optimizer_steps}
        history.append(entry)
        if validation < best:
            best, bad = validation, 0
            support.atomic_torch(best_path, {'model': model.state_dict(), 'epoch': epoch + 1,
                'validation_loss': best, 'initial_hash': initial, 'first_grad': first_grad})
        else:
            bad += 1
        support.atomic_torch(state_path, {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(), 'epoch': epoch + 1, 'best': best, 'bad': bad,
            'history': history, 'first_grad': first_grad, 'initial_hash': initial, 'optimizer_steps': optimizer_steps,
            'loader_generator': generator.get_state(), 'rng': support.rng_state()})
        support.progress(category, 'letter_training', epoch + 1, 200, validation_loss=validation, patience_used=bad)
        if bad >= 20:
            break
    selected = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(selected['model'], strict=True)
    model.eval()
    final = support.tensor_hash(model.state_dict())
    if initial == final or not first_grad.get('encoder', 0) > 0 or not first_grad.get('decoder', 0) > 0:
        raise ValueError('Actual LETTER encoder/decoder weights were not trained')
    model.save_pretrained(root / 'model', safe_serialization=True)
    tokenizer.save_pretrained(root / 'model')
    artifacts = [best_path, root / 'token_manifest.json'] + sorted(path for path in (root / 'model').iterdir() if path.is_file())
    receipt = {'status': 'COMPLETE', 'stage': 'letter', 'category': category, 'master_seed': args.seed,
        'implementation': 'official LETTER class with recorded compatibility-only patch and native T5 generation',
        'selection': 'validation ranking loss; no test model selection', 'selected_epoch': selected['epoch'],
        'validation_loss': selected['validation_loss'], 'temperature': 1, 'effective_batch': 512, 'micro_batch': 32,
        'precision': 'float32', 'train_behavior_scope': 'all source sequence[:-2] prefix-next-item pairs; history20',
        'initial_weight_hash': initial, 'selected_weight_hash': final, 'first_step_gradient_norms': first_grad,
        'history': history, 'training_pairs_per_epoch': len(train), 'validation_users': len(valid),
        'compatibility': compat, 'pretrained_weights_loaded': False, 'remote_reporting': False,
        'output_hashes': {str(path.resolve()): support.digest(path) for path in artifacts}, 'created_utc': support.utc()}
    support.save_json(root / 'stages/letter.json', receipt)
    return receipt


def evaluate_cell(args, category, position, policy, cloud, protocol, model, tokenizer, Trie, interactions, baseline):
    _, root = paths(args, category)
    cell = root / 'test' / ('static' if policy == 'static' else 'position' + str(position) + '/' + policy)
    fingerprint = support.identity({'protocol': protocol, 'cloud': cloud, 'position': position, 'policy': policy})
    meta_path, prediction_path = cell / 'cell.json', cell / 'predictions.jsonl'
    if meta_path.exists():
        meta = support.read_json(meta_path)
        if meta['fingerprint'] != fingerprint or support.digest(prediction_path) != meta['predictions_sha256']:
            raise ValueError('Completed LETTER prediction protocol/hash changed')
        support.progress(category, 'decode_cached', 1, 1, position=position, policy=policy)
        return meta, [json.loads(line) for line in prediction_path.read_text(encoding='utf-8').splitlines()]
    codes = {item: support.code_tokens(tokenizer, alternatives[0]) for item, alternatives in cloud.items()}
    dataset = support.SequencePairs(interactions, codes, 'test')
    loader = torch.utils.data.DataLoader(dataset, batch_size=8, shuffle=False, num_workers=0, collate_fn=support.collate_pairs)
    trie = support.OwnerTrie(Trie, cloud, tokenizer)
    base_rows = {row['user_id']: row for row in baseline} if baseline else {}
    device = torch.device(args.device)
    cell.mkdir(parents=True, exist_ok=True)
    partial = prediction_path.with_name('predictions.jsonl.partial')
    records = []
    started = time.perf_counter()
    length = len(next(iter(cloud.values()))[0])
    with partial.open('w', encoding='utf-8') as stream, torch.inference_mode():
        for batch_index, batch in enumerate(loader):
            trie.visited = [row['visited'] for row in batch['rows']]
            output = model.generate(input_ids=batch['input_ids'].to(device), attention_mask=batch['attention_mask'].to(device),
                num_beams=20, num_return_sequences=10, max_new_tokens=length + 1, do_sample=False,
                early_stopping=False, length_penalty=1.0, use_cache=False,
                prefix_allowed_tokens_fn=trie.allowed, return_dict_in_generate=True, output_scores=True)
            sequences = output.sequences.cpu().tolist()
            scores = output.sequences_scores.cpu().tolist()
            for user_index, user_row in enumerate(batch['rows']):
                predictions, native_sequences, coordinate_scores = [], [], []
                for index in range(user_index * 10, (user_index + 1) * 10):
                    sequence = sequences[index]
                    if sequence[0] != 0 or 1 not in sequence[1:]:
                        raise ValueError('Native LETTER sequence not completed with correct BOS/EOS')
                    eos = sequence.index(1, 1)
                    if eos != length + 1 or any(token != 0 for token in sequence[eos + 1:]):
                        raise ValueError('Native LETTER generated incomplete/extra coordinate tokens')
                    predictions.append(sequence[1:eos])
                    native_sequences.append(sequence)
                    coordinate_scores.append(scores[index])
                row = {'user_id': user_row['user_id'], 'target': user_row['target'], 'policy': policy,
                    'position': position, **decode_prediction(predictions, trie.owner, user_row['target']),
                    'native_generated_sequences': native_sequences, 'coordinate_sequence_scores': coordinate_scores}
                if any(entry['item'] in user_row['visited'] for entry in row['predicted_coordinates']):
                    raise ValueError('Visited owner escaped actual native Trie')
                if baseline:
                    base = base_rows[row['user_id']]
                    assert row['target'] == base['target']
                    row.update({'static_target_rank': base['target_rank'],
                        'item_ranking_changed': row['predictions'] != base['predictions'],
                        'target_rank_changed': row['target_rank'] != base['target_rank'],
                        'delta_ndcg@10': row['ndcg@10'] - base['ndcg@10'],
                        'delta_recall@10': row['recall@10'] - base['recall@10']})
                stream.write(json.dumps(row, separators=(',', ':')) + '\n')
                records.append(row)
            if batch_index % 25 == 0 or len(records) == len(dataset):
                support.progress(category, 'native_decode', len(records), len(dataset), position=position, policy=policy)
    os.replace(partial, prediction_path)
    keys = ['ndcg@10', 'recall@10', 'native_coordinate_ndcg@10', 'returned_distinct_items',
        'alternate_entering_returned_top10', 'alternate_first_coordinate_for_item', 'alternate_target_winning_in_returned_list']
    if baseline:
        keys += ['item_ranking_changed', 'target_rank_changed', 'delta_ndcg@10', 'delta_recall@10']
    metrics = {key: sum(float(row[key]) for row in records) / len(records) for key in keys}
    metrics['queries_with_any_returned_alias_rate'] = sum(row['alternate_entering_returned_top10'] > 0 for row in records) / len(records)
    metrics['alternate_returned_coordinate_rate'] = sum(row['alternate_entering_returned_top10'] for row in records) / (10 * len(records))
    metrics['alternate_first_coordinate_item_rate'] = sum(row['alternate_first_coordinate_for_item'] for row in records) / sum(row['returned_distinct_items'] for row in records)
    metadata = {'status': 'COMPLETE', 'fingerprint': fingerprint, 'category': category, 'position': position, 'policy': policy,
        'users': len(records), 'metrics': metrics, 'predictions_path': str(prediction_path.resolve()),
        'predictions_sha256': support.digest(prediction_path), 'wall_seconds': time.perf_counter() - started,
        'completed_utc': support.utc(), 'full_population': True,
        'actual_alias_use_observed': metrics['queries_with_any_returned_alias_rate'] > 0,
        'item_ranking_changes_observed': metrics.get('item_ranking_changed', 0) > 0}
    support.save_json(meta_path, metadata)
    return metadata, records


def evaluate(args, category):
    _, root, _, interactions, input_receipt = load_inputs(args, category)
    for stage in ['cf', 'rq', 'letter']:
        if not completion(root, stage):
            raise ValueError('Actual training prerequisite missing: ' + stage)
    LETTER, _, Trie, compat = support.load_official(args.letter_root, args.output / 'compatibility', args.seed, args.cpu_threads)
    mapping = support.read_json(root / 'index.json')
    family = support.matched_family(mapping, interactions, args.seed)
    declaration = {'status': 'ALL4_LEARNED_POSITIONS_PREDECLARED_BEFORE_TEST', 'category': category, 'master_seed': args.seed,
        'positions': list(support.LEARNED_POSITIONS), 'policies': list(support.POLICIES), 'augmented_cells': 12,
        'shared_recipients': family[0][1]['shared_recipients'], 'shared_recipient_hash': family[0][1]['shared_recipient_hash'],
        'equal_capacity_mask_hash': family[0][1]['equal_capacity_mask_hash'], 'beam': 20, 'top_k': 10,
        'original_rq_suffix_edited': False, 'test_position_selection': False, 'created_utc': support.utc()}
    declaration_path = root / 'family_declaration.json'
    if declaration_path.exists():
        old = support.read_json(declaration_path)
        if {key: value for key, value in old.items() if key != 'created_utc'} != {key: value for key, value in declaration.items() if key != 'created_utc'}:
            raise ValueError('LETTER family predeclaration changed')
        declaration = old
    else:
        support.save_json(declaration_path, declaration)
    protocol = {'backend': 'official LETTER plus recorded local compatibility/ownership adapter',
        'source_commit': support.COMMIT, 'category': category, 'master_seed': args.seed,
        'runner_sha256': support.digest(__file__), 'support_sha256': support.digest(support.__file__),
        'family_declaration_sha256': support.digest(declaration_path),
        'input_receipt_sha256': support.identity(input_receipt),
        'index_path': str((root / 'index.json').resolve()), 'index_sha256': support.digest(root / 'index.json'),
        'token_manifest_path': str((root / 'token_manifest.json').resolve()), 'token_manifest_sha256': support.digest(root / 'token_manifest.json'),
        'interactions_path': str((args.output / category / 'interactions.json').resolve()),
        'interactions_sha256': support.digest(args.output / category / 'interactions.json'),
        'training_receipt_hashes': {str((root / 'stages' / (stage + '.json')).resolve()): support.digest(root / 'stages' / (stage + '.json')) for stage in ['cf', 'rq', 'letter']},
        'frozen_generative_safetensors_sha256': support.digest(root / 'model/model.safetensors'),
        'frozen_rq_checkpoint_sha256': support.digest(root / 'rqvae_best.pt'),
        'compatibility': compat, 'beam': 20, 'returned_coordinate_top_k': 10,
        'no_retraining_after_aliases': True, 'full_population': True, 'positions': list(support.LEARNED_POSITIONS),
        'aggregation': 'first returned coordinate per item; no refill', 'created_utc': declaration['created_utc']}
    support.save_json(root / 'protocol.json', protocol)
    for position, (clouds, receipt) in family.items():
        support.save_json(root / 'position' / str(position) / 'clouds.json', clouds)
        support.save_json(root / 'position' / str(position) / 'receipt.json', receipt)
    tokenizer = T5Tokenizer.from_pretrained(root / 'model', local_files_only=True, legacy=True)
    model = LETTER.from_pretrained(root / 'model', local_files_only=True).to(args.device)
    model.set_hyper(1.0)
    model.requires_grad_(False)
    model.eval()
    results = {}
    results['static'], baseline = evaluate_cell(args, category, None, 'static', family[0][0]['static'], protocol, model, tokenizer, Trie, interactions, None)
    done = 1
    for position, (clouds, _) in family.items():
        results[str(position)] = {}
        for policy in support.POLICIES[1:]:
            results[str(position)][policy], _ = evaluate_cell(args, category, position, policy, clouds[policy], protocol,
                                                            model, tokenizer, Trie, interactions, baseline)
            done += 1
            support.progress(category, 'full_frozen_family', done, 13)
    support.save_json(root / 'execution.json', {'status': 'ALL13_DECLARED_CELLS_EVALUATED', 'category': category,
        'master_seed': args.seed, 'positions': list(support.LEARNED_POSITIONS), 'cells': results,
        'component_accepted': False, 'e03_accepted': False, 'interpretation': 'independent audit required; every zero/negative/positive result retained'})


def cpu_check(args):
    if args.device != 'cpu':
        raise ValueError('CPU compatibility gate cannot allocate GPU')
    support.seed_all(2024)
    LETTER, RQVAE, Trie, compat = support.load_official(args.letter_root, args.output / 'compatibility', 2024, args.cpu_threads)
    temporary = args.output / 'cpu_check'
    temporary.mkdir(parents=True, exist_ok=True)
    cf_gate = support.LocalSASRec(32).eval()
    padded = torch.tensor([[0] * 18 + [1, 2], [0] * 18 + [1, 3]])
    cf_output = cf_gate(padded)
    cf_causal_padding = bool(torch.isfinite(cf_output).all()) and bool((cf_output[:, :18] == 0).all()) and \
        bool(torch.allclose(cf_output[0, 18], cf_output[1, 18], atol=1e-6, rtol=1e-6))
    test_values = np.random.default_rng(2024).normal(size=(256, 32)).astype(np.float32)
    _, diversity_labels = support.constrained_groups(test_values, 10, 2024, args.cpu_threads)
    group_sizes = Counter(diversity_labels)
    constrained_diversity_feasible = len(group_sizes) == 10 and min(group_sizes.values()) >= 2
    cf = np.random.default_rng(2024).normal(size=(32, 32)).astype(np.float32)
    model = support.rq_model(RQVAE, cf, torch.device('cpu'), kmeans=False)
    labels = {str(position): [index % 10 for index in range(256)] for position in range(4)}
    values = torch.randn(32, 384)
    initial = support.tensor_hash(model.state_dict())
    output, quant, _, dense = model(values, labels)
    total, cf_loss, recon, quant_loss = model.compute_loss(output, quant, torch.arange(32), dense, xs=values)
    total.backward()
    rq_grad = gradients(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    optimizer.step()
    rq_changed = initial != support.tensor_hash(model.state_dict())
    decomposition = abs(float(total.detach()) - float((recon + quant_loss + 0.01 * cf_loss).detach())) < 1e-6
    mapping = {item: [item % 256, (item * 3) % 256, (item * 5) % 256, (item * 7) % 256] for item in range(32)}
    tokenizer = tokenizer_for_mapping(args, temporary, mapping)
    config = T5Config.from_pretrained(args.letter_root / 'LETTER-TIGER/ckpt/TIGER', local_files_only=True)
    config.vocab_size, config.use_cache = len(tokenizer), False
    gen = LETTER(config)
    gen.set_hyper(1.0)
    codes = {item: support.code_tokens(tokenizer, code) for item, code in mapping.items()}
    inputs = torch.tensor([codes[0] + codes[1] + [1], codes[2] + codes[3] + [1]])
    labels_tensor = torch.tensor([codes[4] + [1], codes[5] + [1]])
    gen.eval()
    result = gen(input_ids=inputs, attention_mask=torch.ones_like(inputs), labels=labels_tensor)
    expected = F.cross_entropy(result.logits.reshape(-1, config.vocab_size), labels_tensor.reshape(-1))
    ranking_equal = abs(float(result.loss.detach()) - float(expected.detach())) < 1e-6
    result.loss.backward()
    gen_grad = gradients(gen)
    with torch.no_grad():
        gen.set_hyper(2.0)
        check = gen(input_ids=inputs, attention_mask=torch.ones_like(inputs), labels=labels_tensor)
        expected2 = F.cross_entropy((check.logits / 2).reshape(-1, config.vocab_size), labels_tensor.reshape(-1))
        ranking_temperature_equal = abs(float(check.loss) - float(expected2)) < 1e-6
        gen.set_hyper(1.0)
        cloud = {item: [code] for item, code in mapping.items()}
        alias = mapping[0].copy()
        alias[0] = 33
        cloud[0].append(alias)
        trie = support.OwnerTrie(Trie, cloud, tokenizer)
        trie.visited = [set(), {0}]
        alias_tokens = support.code_tokens(tokenizer, alias)
        alias_allowed = all(alias_tokens[depth] in trie.allowed(0, torch.tensor([0] + alias_tokens[:depth])) for depth in range(4))
        alias_visited_blocked = alias_tokens[0] not in trie.allowed(1, torch.tensor([0]))
        item0_base_allowed = codes[0][0] in trie.allowed(0, torch.tensor([0]))
        native = gen.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs), num_beams=20,
            num_return_sequences=10, max_new_tokens=5, do_sample=False, use_cache=False,
            prefix_allowed_tokens_fn=trie.allowed, return_dict_in_generate=True, output_scores=True)
        generated = native.sequences[:, 1:-1].tolist()
        generated_owned = all(tuple(code) in trie.owner for code in generated)
        visited_excluded = all(trie.owner[tuple(code)][0] != 0 for code in generated[10:])
    report = {'status': 'CPU_ADAPTATION_VERIFIED', 'scope': 'synthetic compatibility checks only; no synthetic results used as E03 experiment evidence',
        'compatibility': compat, 'official_rq_total_loss_decomposition': decomposition,
        'official_rq_loss_values': {'total': float(total.detach()), 'cf': float(cf_loss.detach()), 'reconstruction': float(recon.detach()), 'quantization_plus_diversity': float(quant_loss.detach())},
        'rq_gradient_norms': rq_grad, 'rq_weights_changed_after_backward_step': rq_changed,
        'letter_ranking_ce_equal_at_temperature1': ranking_equal, 'letter_ranking_ce_equal_at_temperature2': ranking_temperature_equal,
        'letter_gradient_norms': gen_grad, 'alias_path_allowed': alias_allowed,
        'cf_causal_attention_and_padding_verified': cf_causal_padding,
        'constrained_diversity_clustering_verified': constrained_diversity_feasible,
        'constrained_diversity_cluster_sizes': dict(group_sizes),
        'visited_owner_alias_blocked': alias_visited_blocked, 'real_item0_available': item0_base_allowed,
        'native_generated_coordinates_owned': generated_owned, 'visited_owner_excluded_in_native_generation': visited_excluded,
        'native_generated_sequences': native.sequences.tolist(),
        'dependencies': {package: importlib.metadata.version(package) for package in ['torch', 'numpy', 'scipy', 'scikit-learn', 'transformers', 'sentencepiece', 'k-means-constrained', 'wandb']}}
    report['passed'] = all([decomposition, rq_changed, ranking_equal, ranking_temperature_equal, alias_allowed, constrained_diversity_feasible, cf_causal_padding,
        alias_visited_blocked, item0_base_allowed, generated_owned, visited_excluded,
        all(rq_grad.get(name, 0) > 0 for name in ['encoder', 'decoder', 'rq']),
        all(gen_grad.get(name, 0) > 0 for name in ['encoder', 'decoder'])])
    support.save_json(args.output / 'cpu_adaptation_verification.json', report)
    if not report['passed']:
        raise ValueError('LETTER CPU compatibility gate failed')
    support.save_json(args.output / 'design.ready.json', {'status': 'IMPLEMENTED_CPU_VERIFIED_READY_FOR_REAL_TRAINING',
        'experiment_accepted': False, 'cpu_check_sha256': support.digest(args.output / 'cpu_adaptation_verification.json'),
        'runner_sha256': support.digest(__file__), 'support_sha256': support.digest(support.__file__), 'design': fixed_design()})
    support.progress('all', 'cpu_compatibility_gate', 1, 1, passed=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--letter-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--category', choices=support.CATEGORIES + ['all'], default='all')
    parser.add_argument('--seed', type=int, choices=[2024, 2025, 2026], default=2024)
    parser.add_argument('--stage', choices=['prepare', 'cpu-check', 'cf', 'rq', 'letter', 'evaluate', 'all'], default='prepare')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--cpu-threads', type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(args.cpu_threads)
    args.output.mkdir(parents=True, exist_ok=True)
    design_path = args.output / 'design.json'
    if design_path.exists() and support.read_json(design_path) != fixed_design():
        raise ValueError('Prespecified LETTER design changed')
    support.save_json(design_path, fixed_design())
    if args.stage == 'cpu-check':
        cpu_check(args)
        return
    categories = support.CATEGORIES if args.category == 'all' else [args.category]
    for category in categories:
        if args.stage in ['prepare', 'all']:
            support.prepare_inputs(args.source_root, args.output / category, category)
            support.progress(category, 'inputs_prepared', 1, 1)
        for stage, function in [('cf', train_cf), ('rq', train_rq), ('letter', train_letter), ('evaluate', evaluate)]:
            if args.stage in [stage, 'all']:
                if not (args.output / 'design.ready.json').exists():
                    raise ValueError('CPU adaptation ready gate required before real training/evaluation')
                ready = support.read_json(args.output / 'design.ready.json')
                if ready['runner_sha256'] != support.digest(__file__) or ready['support_sha256'] != support.digest(support.__file__):
                    raise ValueError('CPU adaptation gate invalidated by source changes; rerun cpu-check')
                function(args, category)


if __name__ == '__main__':
    main()
