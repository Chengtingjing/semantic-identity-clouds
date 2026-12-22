"""Independent CPU reconstruction of every E09/E16 original construction.

No producer constructor or matcher is called.  Recorded GPU distance arithmetic
is replayed exactly after checkpoint-to-CPU agreement is checked separately.
"""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import itertools
import json
import numpy as np
from common import ROOT, CATEGORIES, sha256
from e05_e07_summary import native_inputs, memo_hash

RECIPES = [(m, div, source) for m in (2, 4) for div in ('low', 'high')
           for source in ('associated', 'permuted')]
PROTOTYPES = [('receipt', 2, None, False), ('reuse_cap2', 2, 2, False),
              ('reuse_cap10', 2, 10, False), ('diversity4', 4, None, True)]


def ensure(value, message):
    if not value:
        raise ValueError(message)


def equal(a, b, message):
    ensure(np.array_equal(a, b), message)


def near(a, b, message, atol=1e-12, rtol=0):
    ensure(np.asarray(a).shape == np.asarray(b).shape and
           np.allclose(a, b, atol=atol, rtol=rtol), message)


def array_hash(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes()).hexdigest()


def raw_npz(path, expected_hash=None):
    path = Path(path)
    if expected_hash is not None:
        ensure(memo_hash(path) == expected_hash, 'Construction raw hash mismatch: ' + str(path))
    with np.load(path, allow_pickle=False) as z:
        return {key: z[key] for key in z.files}


def ownership(base, cloud, mask):
    ensure(cloud.ndim == 3 and cloud.shape[0] == len(base) and cloud.shape[2] == base.shape[1], 'Cloud shape')
    ensure(mask.dtype == bool and mask.shape == cloud.shape[:2], 'Mask dtype/shape')
    ensure(not mask[0].any() and mask[1:, 0].all(), 'Padding/canonical mask')
    equal(cloud[:, 0], base, 'Canonical coordinates changed')
    ensure(np.issubdtype(cloud.dtype, np.integer) and (cloud >= 0).all() and (cloud < 256).all(), 'Coordinate bounds')
    registry = defaultdict(set)
    for item in range(1, len(base)):
        registry[tuple(base[item])].add(item)
    for item in range(1, len(base)):
        seen = set()
        for slot in np.flatnonzero(mask[item]):
            coordinate = tuple(cloud[item, slot])
            ensure(coordinate not in seen, 'Duplicate effective coordinate')
            seen.add(coordinate)
            if slot:
                ensure(not registry[coordinate] - {item}, 'Alias owner collision')
                registry[coordinate].add(item)


def balance(left, right):
    left = np.asarray(left, dtype=float); right = np.asarray(right, dtype=float)
    ensure(left.shape == right.shape and np.isfinite(left).all() and np.isfinite(right).all(), 'Distance balance raw values')
    if not len(left):
        return dict(n=0, mean_signal=None, mean_control=None, standardized_mean_difference=None,
                    paired_max_absolute_difference=None, empirical_wasserstein1=None)
    denominator = np.sqrt((np.var(left) + np.var(right)) / 2)
    return dict(n=len(left), mean_signal=float(left.mean()), mean_control=float(right.mean()),
                standardized_mean_difference=float((left.mean() - right.mean()) / denominator)
                if denominator else (0. if np.array_equal(left, right) else None),
                paired_max_absolute_difference=float(np.max(np.abs(left - right))),
                empirical_wasserstein1=float(np.mean(np.abs(np.sort(left) - np.sort(right)))))


def compare_report(actual, recorded, label):
    for key, value in actual.items():
        ensure(key in recorded, label + ': missing ' + key)
        if value is None:
            ensure(recorded[key] is None, label + ': nonempty ' + key)
        elif isinstance(value, (int, bool)):
            ensure(recorded[key] == value, label + ': ' + key)
        else:
            near(value, recorded[key], label + ': ' + key)


def geometry(signal, null, mask, position, distance, edges, raw, metadata):
    ensure(distance.ndim == 2 and distance.shape[0] == distance.shape[1] and np.isfinite(distance).all(), 'Learned distance shape/finite')
    bins = np.searchsorted(edges, distance, side='right')
    values = {name: [] for name in ('canonical_distance_signal', 'canonical_distance_null',
                                   'alias_pair_distance_signal', 'alias_pair_distance_null')}
    canonical_count = pair_count = mismatches = 0
    # Vectorized per-slot-pair order differs from the producer's per-item order.
    for left, right in itertools.combinations(range(mask.shape[1]), 2):
        items = np.flatnonzero(mask[:, left] & mask[:, right]); items = items[items > 0]
        st = signal[items][:, [left, right], position]; nt = null[items][:, [left, right], position]
        mismatches += int(np.sum(bins[st[:, 0], st[:, 1]] != bins[nt[:, 0], nt[:, 1]]))
        prefix = 'canonical_distance' if left == 0 else 'alias_pair_distance'
        values[prefix + '_signal'].extend(distance[st[:, 0], st[:, 1]].tolist())
        values[prefix + '_null'].extend(distance[nt[:, 0], nt[:, 1]].tolist())
        if left == 0: canonical_count += len(items)
        else: pair_count += len(items)
    ensure(mismatches == 0, 'Actual signal-null corresponding slot-pair bin mismatch')
    for prefix in ('canonical_distance', 'alias_pair_distance'):
        expected = np.column_stack((values[prefix + '_signal'], values[prefix + '_null']))
        observed = np.column_stack((raw[prefix + '_signal'], raw[prefix + '_null']))
        ensure(expected.shape == observed.shape, 'Raw distance pair count mismatch')
        sort = lambda x: x[np.lexsort((x[:, 1], x[:, 0]))]
        equal(sort(expected), sort(observed), 'Raw paired distance values mismatch')
    cb = balance(values['canonical_distance_signal'], values['canonical_distance_null'])
    pb = balance(values['alias_pair_distance_signal'], values['alias_pair_distance_null'])
    compare_report(cb, metadata['canonical_continuous_balance'], 'canonical continuous balance')
    compare_report(pb, metadata['within_alias_continuous_balance'], 'within-alias continuous balance')
    ensure(metadata['canonical_pairs'] == canonical_count and metadata['within_alias_pairs'] == pair_count,
           'Geometry metadata pair count')
    ensure(metadata['exact_all_slot_pair_bins'] and metadata['canonical_bin_mismatches'] == 0 and
           metadata['within_alias_bin_mismatches'] == 0, 'Geometry metadata bins')
    return dict(canonical_pairs=canonical_count, within_alias_pairs=pair_count, bin_mismatches=0,
                canonical_continuous_balance=cb, within_alias_continuous_balance=pb,
                continuous_balance_is_reported_not_an_acceptance_threshold=True)


def checkpoint_geometry(a, identity, saved_distance, cpu_threads):
    import torch
    torch.set_num_threads(cpu_threads)
    state = torch.load(identity['checkpoint'], map_location='cpu', weights_only=True)
    weight = state['gpt2.wte.weight'][1:-1].float().reshape(a.d, a.k, -1)[a.d - 1]
    norm = torch.linalg.vector_norm(weight, dim=1, keepdim=True).clamp_min(1e-12)
    weight = (weight / norm).numpy()
    # Mimic shifted float32 cosine then the producer's float64 2*(1-sim).
    shifted = np.float32(.5) * (weight @ weight.T + np.float32(1.))
    reconstructed = np.clip(2 * (1 - shifted.astype(np.float64)), 0, 2)
    near(reconstructed, saved_distance, 'Learned distance does not match frozen CPU checkpoint', atol=5e-6)
    error = float(np.max(np.abs(reconstructed - saved_distance)))
    del state, weight
    ensure(not torch.cuda.is_initialized(), 'CPU structural verification initialized CUDA')
    return dict(checkpoint_cpu_geometry_max_absolute_difference=error,
                checkpoint_cpu_geometry_absolute_tolerance=5e-6,
                exact_matching_replayed_with_recorded_gpu_distance=True)


def train_pca(a, provenance, meta, seed):
    path = Path(meta['source'])
    expected = a.processed / 'text-embedding-3-large.sent_emb'
    ensure(path.resolve() == expected.resolve() and memo_hash(path) == meta['source_sha256'], 'Content feature source')
    ensure(path.stat().st_size == (a.n - 1) * 3072 * 4, 'Content embedding size/ID contract')
    embeddings = np.memmap(path, mode='r', dtype=np.float32, shape=(a.n - 1, 3072))
    ids = np.flatnonzero(a.pop > 0); ids = ids[ids > 0]
    equal(ids, provenance['train_fit_ids'], 'PCA fit included non-train items or dropped train items')
    train = np.asarray(embeddings[ids - 1], dtype=np.float32)
    mean = train.mean(0, dtype=np.float64).astype(np.float32); equal(mean, provenance['pca_mean'], 'PCA train mean')
    rank = min(min(64, len(train) - 1, 3072) + 16, len(train), 3072)
    centered = train - mean
    omega = np.random.default_rng(seed).normal(size=(3072, rank)).astype(np.float32)
    q = np.linalg.qr(centered @ omega, mode='reduced')[0]
    q = np.linalg.qr(centered @ (centered.T @ q), mode='reduced')[0]
    _, singular, components = np.linalg.svd(q.T @ centered, full_matrices=False)
    retained = min(64, len(train) - 1, 3072)
    components = components[:retained].astype(np.float32)
    observed = provenance['pca_components']; ensure(observed.shape == components.shape, 'PCA component count')
    signs = np.where(np.sum(components * observed, axis=1) >= 0, 1., -1.)
    components *= signs[:, None]
    near(components, observed, 'Train-only PCA components cannot be reconstructed', atol=2e-4, rtol=2e-4)
    near(singular[:retained], provenance['pca_singular_values'], 'PCA singular values', atol=2e-4, rtol=2e-4)
    total = sum(float(np.sum(centered[start:start + 2048].astype(np.float64) ** 2)) for start in range(0, len(centered), 2048))
    fraction = float(np.sum(provenance['pca_singular_values'].astype(np.float64) ** 2) / total) if total else 0.
    near(fraction, meta['explained_variance'], 'PCA explained variance')
    x = np.zeros((a.n, retained), np.float32); x[1:] = (embeddings - mean) @ observed.T
    x /= np.maximum(np.linalg.norm(x, axis=1)[:, None], 1e-12)
    near(x, provenance['content_features'], 'Stored content features are not the saved PCA transform', atol=2e-5, rtol=2e-5)
    ensure(meta['train_fit_items'] == len(ids) and meta['train_pca_dimensions'] == retained, 'PCA metadata fit count')
    return dict(train_fit_items=len(ids), train_fit_ids_exact=True, full_train_pca_recomputed=True,
                component_max_error=float(np.max(np.abs(components - observed))),
                content_transform_max_error=float(np.max(np.abs(x - provenance['content_features']))),
                explained_variance=fraction)


def replay_e09(a, seed, distance, x):
    """Reconstruct original selection, nulls, permutation and common capacities."""
    rng = np.random.default_rng(seed); position = a.d - 1
    available = np.flatnonzero(a.pop > 0); available = available[available > 0]
    tokens = np.unique(a.base[available, position]); dd = distance[np.ix_(tokens, tokens)]
    population = dd[np.triu_indices(len(tokens), 1)]
    edges = np.unique(np.quantile(population, [.2, .4, .6, .8])) if len(population) else np.array([], float)
    geo = np.searchsorted(edges, distance, side='right')
    pools = defaultdict(list); by_token = defaultdict(lambda: defaultdict(list)); canonical = defaultdict(set)
    for i in range(1, a.n):
        canonical[tuple(a.base[i])].add(i)
        if a.pop[i] > 0:
            key = tuple(a.bins[i]); pools[key].append(i); by_token[key][int(a.base[i, position])].append(i)
    permutation = np.zeros(a.n, np.int64)
    for ids in pools.values():
        permutation[ids] = rng.permutation(ids)
    result = {}
    for maximum, diversity, source in RECIPES:
        tag = f'm{maximum}_{diversity}_{source}'
        signal = np.repeat(a.base[:, None, :], maximum, axis=1); null = signal.copy()
        mask = np.zeros((a.n, maximum), bool); mask[1:, 0] = True
        selected = np.zeros(mask.shape, np.int64); controls = selected.copy(); predecessors = selected.copy()
        signal_owners = {k: set(v) for k, v in canonical.items()}; null_owners = {k: set(v) for k, v in canonical.items()}
        reject = Counter()
        for i in rng.permutation(np.arange(1, a.n)):
            before = [int(j) for j, count in sorted(a.incoming[i].items(), key=lambda q: (-q[1], q[0]))
                      if count >= 2 and a.pop[j] > 0][:64]
            donor_list = [(int(permutation[j]) if source == 'permuted' else j, j) for j in before]
            used = {int(a.base[i, position])}; null_used = set(used)
            sp = [int(a.base[i, position])]; np0 = sp.copy()
            for slot in range(1, maximum):
                candidates = []
                for donor, origin in donor_list:
                    token = int(a.base[donor, position]); coordinate = a.base[i].copy(); coordinate[position] = token
                    if token in used or signal_owners.get(tuple(coordinate), set()) - {int(i)}: continue
                    score = float(np.mean(distance[token, list(used)])); content = float(x[i] @ x[donor])
                    candidates.append((score if diversity == 'high' else -score, content, -donor, donor, token, coordinate, origin))
                if not candidates: break
                _, _, _, donor, token, coordinate, origin = max(candidates, key=lambda v: v[:3])
                signature = tuple(a.bins[donor]); candidate_tokens = list(by_token[signature]); rng.shuffle(candidate_tokens)
                found = None
                for nt in candidate_tokens:
                    if nt in null_used or nt == token or geo[a.base[i, position], nt] != geo[a.base[i, position], token]: continue
                    if any(geo[prev_n, nt] != geo[prev_s, token] for prev_s, prev_n in zip(sp, np0)): continue
                    nc = a.base[i].copy(); nc[position] = nt
                    if null_owners.get(tuple(nc), set()) - {int(i)}:
                        reject['owner'] += 1; continue
                    found = (int(rng.choice(by_token[signature][nt])), nc); break
                if found is None:
                    reject['no_matched_null'] += 1; break
                nd, nc = found; signal[i, slot] = coordinate; null[i, slot] = nc; mask[i, slot] = True
                selected[i, slot] = donor; controls[i, slot] = nd; predecessors[i, slot] = origin
                used.add(token); null_used.add(int(nc[position])); sp.append(token); np0.append(int(nc[position]))
                signal_owners.setdefault(tuple(coordinate), set()).add(int(i)); null_owners.setdefault(tuple(nc), set()).add(int(i))
        result[tag] = dict(signal=signal, null=null, original_mask=mask, source_donors=selected,
                           null_source_donors=controls, source_predecessors=predecessors, rejections=dict(reject))
    for maximum in (2, 4):
        tags = [tag for tag in result if tag.startswith(f'm{maximum}_')]
        capacity = np.min(np.stack([result[tag]['original_mask'].sum(1) for tag in tags]), axis=0)
        shared = np.arange(maximum)[None, :] < capacity[:, None]; shared[0] = False
        for tag in tags: result[tag]['common_mask'] = shared.copy()
    return result, permutation, edges, tokens


def replay_e16_signal(a, seed, distance, maximum, cap, diverse):
    rng = np.random.default_rng(seed); position = a.d - 1
    signal = np.repeat(a.base[:, None, :], maximum, axis=1); mask = np.zeros((a.n, maximum), bool); mask[1:, 0] = True
    owners = defaultdict(set)
    for i in range(1, a.n): owners[tuple(a.base[i])].add(i)
    usage = Counter(); donors = np.zeros(mask.shape, np.int64); reject = Counter()
    for i in rng.permutation(np.arange(1, a.n)):
        choices = [(int(j), int(count)) for j, count in sorted(a.incoming[i].items(), key=lambda q: (-q[1], q[0]))
                   if count >= 2 and a.pop[j] > 0][:64]
        used = {int(a.base[i, position])}
        for slot in range(1, maximum):
            candidates = []
            for donor, count in choices:
                if cap is not None and usage[donor] >= cap:
                    reject['reuse_cap'] += 1; continue
                token = int(a.base[donor, position]); coordinate = a.base[i].copy(); coordinate[position] = token
                if token in used or owners[tuple(coordinate)] - {int(i)}: continue
                diversity = float(min(distance[token, previous] for previous in used))
                candidates.append((diversity if diverse else count, count, -donor, donor, coordinate))
            if not candidates: break
            _, _, _, donor, coordinate = max(candidates, key=lambda v: v[:3])
            signal[i, slot] = coordinate; mask[i, slot] = True; donors[i, slot] = donor; usage[donor] += 1
            used.add(int(coordinate[position])); owners[tuple(coordinate)].add(int(i))
    return signal, mask, donors, usage, reject


def replay_e16_null(a, seed, signal, original, donors, distance, indegree):
    position = a.d - 1; maximum = signal.shape[1]
    eligible = np.flatnonzero((a.pop > 0) | (a.support > 0)); eligible = eligible[eligible > 0]
    tokens = np.unique(a.base[eligible, position]); dd = distance[np.ix_(tokens, tokens)]
    population = dd[np.triu_indices(len(tokens), 1)]
    edges = np.unique(np.quantile(population, [.2, .4, .6, .8])) if len(population) else np.array([], float)
    geo = np.searchsorted(edges, distance, side='right')
    degree_edges = np.quantile(indegree[eligible], [.5, .9]) if len(eligible) else np.array([0., 0.])
    degree_bins = np.where(indegree <= degree_edges[0], 0, np.where(indegree < degree_edges[1], 1, 2))
    pool = defaultdict(lambda: defaultdict(list))
    for donor in eligible:
        pool[tuple(a.bins[donor]) + (int(degree_bins[donor]),)][int(a.base[donor, position])].append(int(donor))
    occupied = defaultdict(set)
    for i in range(1, a.n):
        occupied[tuple(a.base[i])].add(i)
        for slot in np.flatnonzero(original[i, 1:]) + 1: occupied[tuple(signal[i, slot])].add(i)
    null = np.repeat(a.base[:, None, :], maximum, axis=1); shared = original.copy(); control = np.zeros_like(donors)
    reject = Counter(); rng = np.random.default_rng(seed)
    for i in rng.permutation(np.arange(1, a.n)):
        sp = [int(a.base[i, position])]; np0 = sp.copy()
        for slot in np.flatnonzero(original[i, 1:]) + 1:
            donor = int(donors[i, slot]); st = int(signal[i, slot, position]); signature = tuple(a.bins[donor]) + (int(degree_bins[donor]),)
            feasible = []
            for nt, candidate_donors in pool[signature].items():
                if nt == st or nt in np0: continue
                if any(geo[prev_n, nt] != geo[prev_s, st] for prev_s, prev_n in zip(sp, np0)): continue
                coordinate = a.base[i].copy(); coordinate[position] = nt; code = tuple(coordinate)
                if occupied.get(code, set()) - {int(i)}:
                    reject['candidate_other_owner'] += 1; continue
                candidate_donors = [j for j in candidate_donors if j != donor]
                if candidate_donors: feasible.append((nt, candidate_donors, coordinate, code))
            if not feasible:
                shared[i, slot:] = False; reject['no_joint_slot_pair_matched_null'] += 1; break
            nt, candidate_donors, coordinate, code = feasible[int(rng.integers(len(feasible)))]
            j = int(rng.choice(candidate_donors)); null[i, slot] = coordinate; control[i, slot] = j
            occupied.setdefault(code, set()).add(int(i)); sp.append(st); np0.append(nt)
    return null, shared, control, degree_bins, degree_edges, edges, reject


def graph_receipt(a, category, seed, name, cloud, mask, identity):
    folder = ROOT / 'program/cache/graphs' / category / f'seed{seed}'
    graph = folder / (name + '.npy'); metadata = folder / (name + '.json')
    expected = dict(cloud_sha256=hashlib.sha256(cloud.tobytes() + mask.tobytes()).hexdigest(),
                    checkpoint_sha256=identity['checkpoint_sha256'], edges=CATEGORIES[category]['edges'],
                    reduction='max over valid coordinate pairs', algorithm='one-position exact factorization')
    ensure(json.loads(metadata.read_text(encoding='utf-8')) == expected, 'Graph construction identity mismatch')
    adjacency = np.load(graph, mmap_mode='r')
    ensure(adjacency.shape == (a.n, CATEGORIES[category]['edges']) and np.issubdtype(adjacency.dtype, np.integer), 'Graph dimensions')
    ensure((adjacency >= 0).all() and (adjacency < a.n).all() and not adjacency[0].any(), 'Graph item/padding bounds')
    return adjacency, dict(path=str(graph), file_sha256=memo_hash(graph), identity_verified=True,
                           note='graph provenance and bounds checked; complete GPU ranking is not rerun on CPU')


def input_a(category, seed, identity):
    a = native_inputs(category, seed, identity)
    from common import RPG_REPO
    a.processed = RPG_REPO / 'cache/AmazonReviews2014' / category / 'processed'
    return a


def verify_category(experiment, category, seed, cells, cpu_threads):
    folder = ROOT / 'results' / experiment / f'seed{seed}' / category
    construction = json.loads((folder / 'construction.json').read_text(encoding='utf-8'))
    identity = cells['static_base_full']['meta']['identity']; a = input_a(category, seed, identity)
    base_mask = np.zeros((a.n, 1), bool); base_mask[1:] = True
    static, static_receipt = graph_receipt(a, category, seed, experiment.lower() + '_static', a.base[:, None], base_mask, identity)
    if experiment == 'E09':
        provenance_path = folder / 'train_provenance.npz'
        ensure(Path(construction['train_provenance']['path']).resolve() == provenance_path.resolve(), 'Train provenance path')
        provenance = raw_npz(provenance_path, construction['train_provenance']['sha256'])
        equal(provenance['train_pop'], a.pop, 'Train popularity provenance')
        equal(provenance['train_bins'], a.bins, 'Train bins provenance')
        distance = provenance['learned_token_distance']; cpu = checkpoint_geometry(a, identity, distance, cpu_threads)
        pca = train_pca(a, provenance, construction['content_features'], seed)
        replay, permutation, edges, tokens = replay_e09(a, seed, distance, provenance['content_features'])
        equal(permutation, provenance['source_permutation'], 'Full train-bin source permutation')
        equal(edges, provenance['geometry_edges'], 'Train token geometry quantile edges')
        equal(tokens, provenance['train_available_tokens'], 'Train token geometry population')
        recipes = construction['recipes']; required = [f'm{m}_{div}_{source}' for m, div, source in RECIPES]
        ensure(set(recipes) == set(required), 'Full E09 recipe construction matrix')
    else:
        recipes = construction; required = [tag for tag, _, _, _ in PROTOTYPES]
        ensure(set(recipes) == set(required), 'Full E16 prototype construction matrix')
        indegree = np.zeros(a.n, np.int64); duplicates = 0
        for row in static[1:]:
            unique = np.unique(row[row > 0]); indegree[unique] += 1; duplicates += int((row > 0).sum() - len(unique))
        first = recipes[required[0]]; first_raw = raw_npz(first['raw_path'], first['raw_sha256'])
        distance = first_raw['learned_token_distance']; cpu = checkpoint_geometry(a, identity, distance, cpu_threads)
        pca = None
    reports = {}; graph_reports = {'static': static_receipt}
    # Check every cell identity, including unchanged inputs common to all cells.
    common_keys = ['category', 'seed', 'checkpoint', 'checkpoint_sha256', 'split_sha256', 'mapping_sha256',
                   'quantizer_sha256', 'temperature', 'scorer_source_sha256', 'audit_source_sha256', 'torch', 'native_budget']
    for cell in cells.values():
        for key in common_keys: ensure(cell['meta']['identity'][key] == identity[key], 'Within-category frozen input mismatch: ' + key)
    static_cell = cells['static_base_full']['meta']['identity']
    ensure(static_cell['role'] == 'base' and static_cell['path'] == 'full' and
           static_cell['recipe' if experiment == 'E09' else 'prototype'] == 'static', 'Static case identity')
    ensure(static_cell['raw_construction_sha256'] is None, 'Static cell has intervention source')
    ensure(static_cell['cloud_mask_sha256'] == hashlib.sha256(a.base[:, None].tobytes() + base_mask.tobytes()).hexdigest(), 'Static cloud hash')
    for tag in required:
        rec = recipes[tag]; raw_path = folder / (tag + ('_cloud.npz' if experiment == 'E09' else '_clouds.npz'))
        ensure(Path(rec['raw_path']).resolve() == raw_path.resolve(), 'Construction raw path')
        raw = raw_npz(raw_path, rec['raw_sha256']); equal(raw['base'], a.base, 'Saved base differs from original sem IDs')
        signal = raw['signal']; null = raw['null']; mask = raw['mask']; original = raw['original_mask']
        equal(mask, raw['common_mask'], 'Common cell mask mismatch'); ensure(np.all(mask <= original), 'Common support adds aliases')
        ensure(not original[0].any() and original[1:, 0].all(), 'Original padding/canonical mask')
        ensure(np.all(np.diff(original.astype(int), axis=1) <= 0) and np.all(np.diff(mask.astype(int), axis=1) <= 0), 'Non-prefix original/common mask')
        ownership(a.base, signal, original); ownership(a.base, signal, mask); ownership(a.base, null, mask)
        if experiment == 'E09':
            maximum, diversity, source_kind = next(row for row in RECIPES if f'm{row[0]}_{row[1]}_{row[2]}' == tag)
            ensure(rec['maximum'] == maximum and rec['diversity_selection'] == diversity and
                   rec['source_association'] == source_kind, 'E09 construction recipe metadata')
            for key in ('signal', 'null', 'original_mask', 'common_mask', 'source_donors', 'null_source_donors', 'source_predecessors'):
                equal(raw[key], replay[tag][key], 'Full E09 selection/null/permutation replay: ' + tag + '/' + key)
            ensure(rec['rejections'] == replay[tag]['rejections'], 'E09 rejection counts')
            ensure(rec['original_aliases'] == int(original[:, 1:].sum()) and rec['retained_aliases'] == int(mask[:, 1:].sum()), 'E09 aliases retained')
            ii, vv = np.where(mask[:, 1:]); vv += 1; source = raw['source_donors']; control = raw['null_source_donors']
            ensure(rec['source_array_sha256'] == hashlib.sha256(source.tobytes() + control.tobytes()).hexdigest(), 'E09 source arrays hash')
            ensure(rec['size_histogram'] == {str(k): v for k, v in Counter(mask.sum(1)[1:].tolist()).items()}, 'E09 actual size histogram')
            align = (provenance['content_features'][ii] * provenance['content_features'][source[ii, vv]]).sum(1)
            nalign = (provenance['content_features'][ii] * provenance['content_features'][control[ii, vv]]).sum(1)
            ensure(rec['source_content_cosine_mean'] is None if not len(align) else np.isclose(rec['source_content_cosine_mean'], float(align.mean()), atol=1e-12, rtol=0), 'E09 source content alignment')
            ensure(rec['null_content_cosine_mean'] is None if not len(nalign) else np.isclose(rec['null_content_cosine_mean'], float(nalign.mean()), atol=1e-12, rtol=0), 'E09 null content alignment')
            bm = rec['geometry']; cap_report = None
        else:
            _, maximum, cap, diverse = next(row for row in PROTOTYPES if row[0] == tag)
            equal(raw['learned_token_distance'], distance, 'E16 prototype distance changed')
            expected_signal, expected_original, source, usage, reject = replay_e16_signal(a, seed, distance, maximum, cap, diverse)
            for observed, expected, label in [(signal, expected_signal, 'signal'), (original, expected_original, 'original mask'),
                                               (raw['actual_source_donors'], source, 'actual selected donors')]:
                equal(observed, expected, 'Full E16 original construction replay: ' + tag + '/' + label)
            expected_null, expected_shared, control, degree_bins, degree_edges, edges, nreject = replay_e16_null(a, seed, signal, original, source, distance, indegree)
            for key, expected in [('null', expected_null), ('mask', expected_shared), ('null_source_donors', control),
                                  ('static_indegree', indegree), ('static_degree_bins', degree_bins), ('source_bins', a.bins),
                                  ('source_pop', a.pop), ('source_support', a.support), ('geometry_edges', edges)]:
                equal(raw[key], expected, 'Full E16 actual donor/null/degree replay: ' + tag + '/' + key)
            original_usage = Counter(source[original & (np.arange(maximum)[None, :] > 0)].tolist())
            retained_usage = Counter(source[mask & (np.arange(maximum)[None, :] > 0)].tolist())
            ensure(usage == original_usage, 'E16 original donor usage')
            maximum_original = max(original_usage.values(), default=0); maximum_retained = max(retained_usage.values(), default=0)
            ensure(cap is None or maximum_original <= cap and maximum_retained <= cap, 'E16 actual donor cap violated')
            pm = rec['prototype']; cm = rec['matched_control']; bm = cm['geometry']
            ensure(pm['maximum'] == maximum and pm['donor_reuse_cap'] == cap and
                   pm['diversity_selection'] == diverse and cm['donor_cap'] == cap, 'E16 prototype/cap metadata')
            ensure(pm['rejections'] == dict(reject) and cm['rejections'] == dict(nreject), 'E16 full original/null rejection count')
            ensure(pm['max_donor_reuse'] == maximum_original and cm['original_max_actual_donor_reuse'] == maximum_original and
                   cm['retained_max_actual_donor_reuse'] == maximum_retained, 'E16 donor maximum reuse metadata')
            ensure(pm['reuse_histogram'] == {str(k): v for k, v in Counter(original_usage.values()).items()} and
                   cm['original_reuse_histogram'] == pm['reuse_histogram'] and
                   cm['retained_reuse_histogram'] == {str(k): v for k, v in Counter(retained_usage.values()).items()}, 'E16 source reuse histograms')
            ensure(pm['donors_hash'] == hashlib.sha256(source.tobytes()).hexdigest(), 'E16 original source array hash')
            for key, arr in [('actual_source_array_hash', source), ('null_source_array_hash', control),
                             ('original_mask_hash', original), ('shared_mask_hash', mask), ('static_graph_hash', static)]:
                ensure(cm[key] == array_hash(arr), 'E16 structural metadata hash: ' + key)
            near(degree_edges, cm['static_degree_thresholds'], 'E16 degree thresholds')
            ensure(cm['duplicate_static_edges'] == duplicates, 'Static duplicate count')
            ensure(cm['requested_aliases'] == int(original[:, 1:].sum()) and cm['retained_aliases'] == int(mask[:, 1:].sum()), 'E16 source retention metadata')
            cap_report = dict(cap=cap, max_original_actual_source_reuse=maximum_original,
                              max_retained_actual_source_reuse=maximum_retained,
                              original_reuse_histogram=dict(Counter(original_usage.values())),
                              retained_reuse_histogram=dict(Counter(retained_usage.values())),
                              null_donor_caps_not_imposed=True)
        equal(edges, np.asarray(rec['geometry_edges'] if experiment == 'E09' else rec['matched_control']['geometry_edges']), 'Recorded geometry thresholds')
        distances = geometry(signal, null, mask, a.d - 1, distance, edges, raw, bm)
        ii, vv = np.where(mask[:, 1:]); vv += 1
        sd = source[ii, vv]; nd = control[ii, vv]
        equal(a.bins[sd], a.bins[nd], 'Actual donor popularity/support bins')
        ensure((sd > 0).all() and (nd > 0).all() and (a.pop[sd] > 0).all() and (a.pop[nd] > 0).all(), 'Non-train actual or null source')
        equal(a.base[sd, a.d - 1], signal[ii, vv, a.d - 1], 'Signal token actual source')
        equal(a.base[nd, a.d - 1], null[ii, vv, a.d - 1], 'Null token actual source')
        for role, cloud in [('signal', signal), ('null', null)]:
            cloud_hash = hashlib.sha256(cloud.tobytes() + mask.tobytes()).hexdigest()
            for path in ('full', 'score_only'):
                ci = cells[f'{tag}_{role}_{path}']['meta']['identity']
                ensure(ci['role'] == role and ci['path'] == path and ci['recipe' if experiment == 'E09' else 'prototype'] == tag, 'Cell recipe/role/path identity')
                ensure(ci['cloud_mask_sha256'] == cloud_hash and ci['raw_construction_sha256'] == rec['raw_sha256'], 'Cell raw/cloud construction hash')
                if experiment == 'E09': ensure(ci['train_provenance_sha256'] == construction['train_provenance']['sha256'], 'Cell train provenance hash')
            _, receipt = graph_receipt(a, category, seed, f'{experiment.lower()}_{tag}_{role}', cloud, mask, identity)
            graph_reports[tag + '/' + role] = receipt
        reports[tag] = dict(passed=True, full_original_and_common_construction_replayed=True,
                            original_aliases=int(original[:, 1:].sum()), retained_aliases=int(mask[:, 1:].sum()),
                            retention_fraction=float(mask[:, 1:].sum() / original[:, 1:].sum()) if original[:, 1:].sum() else None,
                            retained_recipients=int(mask[1:, 1:].any(1).sum()), raw_sha256=rec['raw_sha256'],
                            owner_checks=True, source_traceability=True, geometry=distances, donor_cap=cap_report)
    return a, dict(passed=True, source_and_mask_full_replay=True, pca=pca,
                   checkpoint_geometry=cpu, recipes=reports, graphs=graph_reports,
                   continuous_smd_preserved=True,
                   causal_scope='construction sensitivity with feasible support; not isolated semantic causality')
