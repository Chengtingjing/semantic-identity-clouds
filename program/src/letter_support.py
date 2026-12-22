"""Local data, source-compatibility and fair-cloud utilities for real LETTER.

Acquired source is retained verbatim. Adaptations are copied or bound locally
and recorded; no downloaded training/test entry point is executed.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import random
import sys
import types
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault('WANDB_MODE', 'disabled')
os.environ.setdefault('WANDB_DISABLED', 'true')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from e03_tiger import digest, identity, read_json, save_json, support_bin, utc


CATEGORIES = ['Beauty', 'Toys_and_Games', 'Sports_and_Outdoors', 'CDs_and_Vinyl']
COMMIT = '8d0154e28de37dbb6e24871c508ad8ddb1921cda'
POLICIES = ('static', 'transition', 'in_context_random', 'support_matched_random')
LEARNED_POSITIONS = (0, 1, 2, 3)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def progress(category, stage, done, total, **extra):
    print(json.dumps({'experiment': 'E03_LETTER', 'category': category, 'stage': stage,
        'done': done, 'total': total, 'progress_percent': round(100 * done / max(total, 1), 2),
        'utc': utc(), **extra}), flush=True)


def tensor_hash(state):
    h = hashlib.sha256()
    for key, value in sorted(state.items()):
        h.update(key.encode())
        h.update(str(tuple(value.shape)).encode())
        h.update(str(value.dtype).encode())
        h.update(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def rng_state():
    n = np.random.get_state()
    return {'python': random.getstate(), 'numpy': [n[0], n[1].tolist(), int(n[2]), int(n[3]), float(n[4])],
            'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state['python'])
    n = state['numpy']
    np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), n[2], n[3], n[4]))
    torch.set_rng_state(state['torch'].cpu())
    if state['cuda'] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([value.cpu() for value in state['cuda']])


def atomic_torch(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + '.partial')
    torch.save(value, partial)
    os.replace(partial, path)


def prepare_inputs(source_root, output, category):
    output.mkdir(parents=True, exist_ok=True)
    cache = source_root / 'RPG/cache/AmazonReviews2014' / category / 'processed'
    mapping_path, sequences_path = cache / 'id_mapping.json', cache / 'all_item_seqs.json'
    embedding_path = cache / 'all-MiniLM-L6-v2.sent_emb'
    mapping, raw = read_json(mapping_path), read_json(sequences_path)
    count = len(mapping['id2item']) - 1
    assert sorted(int(value) for value in mapping['item2id'].values() if int(value) > 0) == list(range(1, count + 1))
    assert embedding_path.stat().st_size == count * 384 * 4
    embeddings = np.memmap(embedding_path, dtype=np.float32, mode='r', shape=(count, 384))
    content_path = output / 'content.npy'
    if not content_path.exists():
        partial = content_path.with_name('content.npy.partial')
        with partial.open('wb') as f:
            np.save(f, np.asarray(embeddings), allow_pickle=False)
        os.replace(partial, content_path)
    converted = {user: [int(mapping['item2id'][item]) - 1 for item in sequence] for user, sequence in raw.items()}
    assert all(len(sequence) >= 3 and all(0 <= item < count for item in sequence) for sequence in converted.values())
    frequency = Counter(item for sequence in converted.values() for item in sequence[:-2])
    binding = {'category': category, 'letter_id0_is_real_item': True,
        'embedding_row_rule': 'row=RPG item2id[raw]-1', 'raw_items_by_row': mapping['id2item'][1:],
        'source_input_hashes': {str(path.resolve()): digest(path) for path in [mapping_path, sequences_path, embedding_path]}}
    fit_mask = np.zeros(count, dtype=np.bool_)
    fit_mask[list(frequency)] = True
    save_json(output / 'interactions.json', converted)
    save_json(output / 'row_binding.json', binding)
    np.save(output / 'train_fit_mask.npy', fit_mask, allow_pickle=False)
    copied = np.load(content_path, mmap_mode='r')
    assert copied.shape == embeddings.shape and np.isfinite(copied).all()
    assert np.array_equal(copied, embeddings)
    receipt = {'status': 'PREPARED', 'category': category, 'catalog_items': count, 'users': len(converted),
        'train_supported_items': len(frequency), 'content_shape': [count, 384],
        'catalog_scope': 'fixed metadata catalog; all held-out targets retained; only train-supported rows used for RQ fitting',
        'source_input_hashes': binding['source_input_hashes'],
        'output_hashes': {str(path.resolve()): digest(path) for path in [content_path, output / 'interactions.json',
            output / 'row_binding.json', output / 'train_fit_mask.npy']}, 'created_utc': utc()}
    save_json(output / 'inputs_receipt.json', receipt)
    return receipt


def constrained_groups(data, n_clusters, seed, threads, initialization=False):
    from k_means_constrained import KMeansConstrained
    values = np.asarray(data, dtype=np.float32)
    size_min = min(len(values) // (n_clusters * 2), 50 if initialization else 10)
    original_max = size_min * 4 if initialization else n_clusters * 6
    # The published init maximum can hold only 51,200 rows at 256 centers.
    # Widen only to the mathematical feasibility bound for a larger catalog.
    size_max = max(original_max, math.ceil(len(values) / n_clusters))
    km = KMeansConstrained(n_clusters=n_clusters, size_min=size_min, size_max=size_max,
        max_iter=10, n_init=10, n_jobs=threads, random_state=seed, verbose=False)
    km.fit(values)
    return torch.from_numpy(km.cluster_centers_.astype(np.float32)), km.labels_.tolist()


def load_official(letter_root, compatibility_root, seed, threads):
    compatibility_root.mkdir(parents=True, exist_ok=True)
    source = letter_root / 'LETTER-TIGER/modeling_letter.py'
    text = source.read_text(encoding='utf-8')
    patches = [
        ('from transformers.modeling_utils import PreTrainedModel, find_pruneable_heads_and_indices, prune_linear_layer',
         'from transformers.modeling_utils import PreTrainedModel\nfrom transformers.pytorch_utils import find_pruneable_heads_and_indices, prune_linear_layer'),
        ('from transformers import BeamScorer, BeamSearchScorer',
         'from transformers.generation.beam_search import BeamScorer, BeamSearchScorer'),
        ('        loss = self.total_loss(lm_logits, labels, decoder_input_ids)',
         '        loss = self.total_loss(lm_logits, labels, decoder_input_ids) if labels is not None else None')]
    for original, replacement in patches:
        if text.count(original) != 1:
            raise ValueError(f'Official compatibility source changed: {original}')
        text = text.replace(original, replacement)
    copy_path = compatibility_root / 'modeling_letter_compat.py'
    if not copy_path.exists() or copy_path.read_text(encoding='utf-8') != text:
        candidate = copy_path.with_name(copy_path.name + '.' + str(os.getpid()) + '.partial')
        candidate.write_text(text, encoding='utf-8')
        os.replace(candidate, copy_path)
    spec = importlib.util.spec_from_file_location('local_letter_modeling_compat', copy_path)
    letter_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(letter_module)
    trie_path = letter_root / 'LETTER-TIGER/generation_trie.py'
    spec = importlib.util.spec_from_file_location('official_letter_generation_trie', trie_path)
    trie_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trie_module)
    package = types.ModuleType('official_letter_rq')
    package.__path__ = [str(letter_root / 'RQ-VAE/models')]
    sys.modules['official_letter_rq'] = package
    from importlib import import_module
    rq_module = import_module('official_letter_rq.rqvae')
    vq_module = import_module('official_letter_rq.vq')

    def initialize_constrained(self, data, n_clusters=10):
        return constrained_groups(data.detach().cpu().numpy(), n_clusters, seed, threads, initialization=True)

    vq_module.VectorQuantizer.constrained_km = initialize_constrained
    receipt = {'status': 'COMPATIBILITY_LOADED', 'source_repository': 'https://github.com/HonghuiBao2000/LETTER',
        'source_commit': COMMIT, 'source_license': 'no declared repository license; local use/adaptation only, source not redistributed',
        'original_model_sha256': digest(source), 'compat_model_sha256': digest(copy_path),
        'original_model_path': str(source.resolve()), 'compat_model_path': str(copy_path.resolve()),
        'original_trie_sha256': digest(trie_path), 'original_trie_path': str(trie_path.resolve()),
        'original_rq_source_hashes': {str(path.resolve()): digest(path) for path in sorted((letter_root / 'RQ-VAE/models').glob('*.py'))},
        'patches': [{'original': original, 'replacement': replacement} for original, replacement in patches],
        'bound_adaptations': ['VectorQuantizer.constrained_km uses registered seed and authorized thread count',
            'init size_max widened only to ceil(N/256) when published max makes large-catalog clustering infeasible'],
        'math_unchanged': 'official encoder/decoder/residual quantization, CF loss, diversity loss, ranking-temperature loss and native Trie preserved',
        'wandb_remote_disabled': True, 'downloaded_entry_points_not_executed': True}
    receipt_path = compatibility_root / 'compatibility_receipt.json'
    if not receipt_path.exists() or read_json(receipt_path) != receipt:
        save_json(receipt_path, receipt)
    return letter_module.LETTER, rq_module.RQVAE, trie_module.Trie, receipt


def rq_model(RQVAE, cf, device, kmeans=True):
    return RQVAE(in_dim=384, num_emb_list=[256] * 4, e_dim=32,
        layers=[2048, 1024, 512, 256, 128, 64], dropout_prob=0, bn=False,
        loss_type='mse', quant_loss_weight=1, kmeans_init=kmeans, kmeans_iters=100,
        sk_epsilons=[0, 0, 0, 0.003], sk_iters=50, alpha=0.01, beta=0.0001,
        n_clusters=10, sample_strategy='all', cf_embedding=cf).to(device)


class LocalSASRec(nn.Module):
    """Causal PyTorch adaptation of acquired kang205/SASRec; no pretrained weights."""
    def __init__(self, catalog, dimension=32):
        super().__init__()
        self.item = nn.Embedding(catalog + 1, dimension, padding_idx=0)
        self.position = nn.Embedding(20, dimension)
        self.dropout = nn.Dropout(0.2)
        self.attention_norm = nn.ModuleList([nn.LayerNorm(dimension, eps=1e-8) for _ in range(2)])
        self.attention = nn.ModuleList([nn.MultiheadAttention(dimension, 1, dropout=0.2, batch_first=True) for _ in range(2)])
        self.ff_norm = nn.ModuleList([nn.LayerNorm(dimension, eps=1e-8) for _ in range(2)])
        self.ff = nn.ModuleList([nn.Sequential(nn.Linear(dimension, dimension), nn.ReLU(), nn.Dropout(0.2),
                                             nn.Linear(dimension, dimension), nn.Dropout(0.2)) for _ in range(2)])
        self.final = nn.LayerNorm(dimension, eps=1e-8)

    def forward(self, items):
        mask = items == 0
        value = self.dropout(self.item(items) * math.sqrt(32) + self.position(torch.arange(items.shape[1], device=items.device))[None])
        value = value.masked_fill(mask[..., None], 0)
        causal = torch.triu(torch.ones(items.shape[1], items.shape[1], dtype=torch.bool, device=items.device), diagonal=1)
        # Real queries cannot attend padding or future tokens. Padding queries
        # can attend their own zero entry so no all-masked row becomes NaN.
        combined = causal[None].expand(items.shape[0], -1, -1).clone() | mask[:, None, :]
        batch_indices, positions = torch.nonzero(mask, as_tuple=True)
        combined[batch_indices, positions, positions] = False
        for norm, attention, fnorm, ff in zip(self.attention_norm, self.attention, self.ff_norm, self.ff):
            query = norm(value)
            context, _ = attention(query, value, value, attn_mask=combined, need_weights=False)
            value = query + context
            value = value + ff(fnorm(value))
            value = value.masked_fill(mask[..., None], 0)
        return self.final(value).masked_fill(mask[..., None], 0)


class SequencePairs(torch.utils.data.Dataset):
    def __init__(self, interactions, token_codes, split):
        self.interactions = interactions
        self.codes = token_codes
        self.split = split
        self.users = list(interactions)
        self.pairs = []
        for uid, sequence in interactions.items():
            if split == 'train':
                self.pairs.extend((uid, index) for index in range(1, len(sequence) - 2))
            else:
                self.pairs.append((uid, len(sequence) - (2 if split == 'val' else 1)))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        uid, target_index = self.pairs[index]
        sequence = self.interactions[uid]
        history = sequence[max(0, target_index - 20):target_index]
        return {'user_id': uid, 'target': sequence[target_index],
                'input': [token for item in history for token in self.codes[item]] + [1],
                'label': self.codes[sequence[target_index]] + [1],
                'visited': set(sequence[:target_index])}


def collate_pairs(rows):
    inputs = nn.utils.rnn.pad_sequence([torch.tensor(row['input']) for row in rows], batch_first=True, padding_value=0)
    labels = nn.utils.rnn.pad_sequence([torch.tensor(row['label']) for row in rows], batch_first=True, padding_value=-100)
    return {'input_ids': inputs, 'attention_mask': inputs != 0, 'labels': labels, 'rows': rows}


def token_string(position, token):
    prefix = 'abcd'[position] if position < 4 else 'u'
    return '<' + prefix + '_' + str(token) + '>'


def code_tokens(tokenizer, code):
    result = tokenizer.convert_tokens_to_ids([token_string(position, token) for position, token in enumerate(code)])
    if any(token == tokenizer.unk_token_id for token in result):
        raise ValueError('Missing semantic token')
    return result


def matched_position(mapping, interactions, seed, position):
    bases = {int(item): list(code) for item, code in mapping.items()}
    assert len({tuple(code) for code in bases.values()}) == len(bases)
    frequency, votes = Counter(), defaultdict(Counter)
    for sequence in interactions.values():
        train = sequence[:-2]
        frequency.update(train)
        for donor, recipient in zip(train[:-1], train[1:]):
            votes[recipient][donor] += 1
    by_bin_token = defaultdict(dict)
    for item in sorted(bases):
        if frequency[item]:
            by_bin_token[support_bin(frequency[item])].setdefault(bases[item][position], item)
    base = {tuple(code) for code in bases.values()}
    clouds = {policy: {item: [code.copy()] for item, code in bases.items()} for policy in POLICIES}
    occupied = {policy: set(base) for policy in POLICIES[1:]}
    rng = random.Random(seed)
    receipts, skipped = [], Counter()

    def candidate(recipient, donor, policy):
        alternate = bases[recipient].copy()
        alternate[position] = bases[donor][position]
        key = tuple(alternate)
        return None if key in occupied[policy] else alternate

    for recipient in sorted(bases):
        donors = sorted(votes[recipient], key=lambda donor: (-votes[recipient][donor], donor))
        chosen = next(((donor, code) for donor in donors if (code := candidate(recipient, donor, 'transition')) is not None), None)
        if chosen is None:
            skipped['no_legal_train_transition'] += 1
            continue
        source, code = chosen
        bin_id = support_bin(frequency[source])
        local = [donor for donor in donors if support_bin(frequency[donor]) == bin_id]
        global_pool = list(by_bin_token[bin_id].values())
        rng.shuffle(local)
        rng.shuffle(global_pool)
        selection = {'transition': chosen}
        for policy, pool in [('in_context_random', local), ('support_matched_random', global_pool)]:
            pool = [donor for donor in pool if donor != source] + [donor for donor in pool if donor == source]
            picked = next(((donor, code) for donor in pool if (code := candidate(recipient, donor, policy)) is not None), None)
            if picked is None:
                break
            selection[policy] = picked
        if len(selection) != 3:
            skipped['not_jointly_feasible'] += 1
            continue
        for policy, (_, alternate) in selection.items():
            clouds[policy][recipient].append(alternate)
            occupied[policy].add(tuple(alternate))
        receipts.append({'recipient': recipient, 'effective_capacity': 2,
            'recipient_train_frequency': frequency[recipient], 'incoming_train_support': sum(votes[recipient].values()),
            'donor_support_bin': bin_id,
            'donors': {policy: {'item': donor, 'train_frequency': frequency[donor],
                'recipient_predecessor_votes': votes[recipient][donor], 'alternate': code}
                for policy, (donor, code) in selection.items()}})
    return clouds, {'seed': seed, 'edited_position': position, 'skipped': dict(skipped), 'receipts': receipts}


def matched_family(mapping, interactions, seed):
    family = {position: matched_position(mapping, interactions, seed, position) for position in LEARNED_POSITIONS}
    shared = set.intersection(*[{entry['recipient'] for entry in receipt['receipts']} for _, receipt in family.values()])
    for position, (clouds, receipt) in family.items():
        before = len(receipt['receipts'])
        receipt['receipts'] = [entry for entry in receipt['receipts'] if entry['recipient'] in shared]
        for policy in POLICIES[1:]:
            for item in clouds[policy]:
                if item not in shared:
                    clouds[policy][item] = clouds[policy][item][:1]
        capacity = {item: len(codes) for item, codes in clouds['transition'].items()}
        receipt.update({'shared_recipients': len(shared), 'pre_intersection_recipients': before,
            'shared_recipient_hash': identity(sorted(shared)), 'equal_capacity_mask_hash': identity(capacity),
            'matching': 'all4positions×3policies identical recipient/capacity mask and recipient support; donor log2-frequency bin matched',
            'source_split': 'source sequence[:-2] only',
            'global_null_sampling_unit': 'distinct edited-position token representative within support bin',
            'local_null_sampling': 'shuffled same-bin train predecessors, prefer different donor; singleton fallback'})
        for policy, cloud in clouds.items():
            codes = [tuple(code) for alternatives in cloud.values() for code in alternatives]
            assert len(codes) == len(set(codes))
            if policy != 'static':
                assert {item: len(codes) for item, codes in cloud.items()} == capacity
    assert len({receipt['equal_capacity_mask_hash'] for _, receipt in family.values()}) == 1
    return family


class OwnerTrie:
    """Official complete Trie with explicit owner eligibility at every prefix."""
    def __init__(self, Trie, cloud, tokenizer):
        sequences, self.owner, prefix_owners = [], {}, defaultdict(set)
        for item in sorted(cloud):
            for coordinate, code in enumerate(cloud[item]):
                tokens = code_tokens(tokenizer, code)
                key = tuple(tokens)
                if key in self.owner:
                    raise ValueError('Ambiguous complete code ownership')
                self.owner[key] = (item, coordinate)
                sequence = [0] + tokens + [1]
                sequences.append(sequence)
                for depth in range(1, len(sequence) + 1):
                    prefix_owners[tuple(sequence[:depth])].add(item)
        self.trie = Trie(sequences)
        self.prefix_owners = {prefix: frozenset(owners) for prefix, owners in prefix_owners.items()}
        self.visited = []

    def allowed(self, batch_id, sentence):
        prefix = sentence.tolist()
        visited = self.visited[batch_id]
        result = [token for token in self.trie.get(prefix)
                  if not self.prefix_owners[tuple(prefix + [token])].issubset(visited)]
        if not result:
            raise RuntimeError('No legal unvisited complete LETTER coordinate continuation')
        return result
