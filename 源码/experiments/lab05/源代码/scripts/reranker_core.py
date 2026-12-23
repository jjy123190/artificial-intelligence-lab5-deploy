# Isolated retrieval-only research utilities. No generation or held-out labels.
from __future__ import annotations
import collections
import csv
import re
from pathlib import Path
import numpy as np
import torch
from torch import nn
from common import ROOT, digest, file_hash, normalize_answer, read_json, read_records, write_json

CONFIG_PATH = ROOT / 'configs/reranker_v1.json'
LABEL_STATUS = 'auto_screened_not_human_verified'


def load_config(path=CONFIG_PATH):
    config = read_json(path)
    if not re.fullmatch(r'[a-z0-9_]+', config['run_id']):
        raise ValueError('Unsafe run id')
    if config['train_split'] != 'train' or config['evaluation_split'] != 'dev':
        raise ValueError('This development runner never accepts test labels')
    if config['negative_label_status'] != LABEL_STATUS:
        raise ValueError('Human verification cannot be asserted by this runner')
    if config['retrieval_k'] != 20 or config['context_k'] != 3 or config['negative_count'] != 3:
        raise ValueError('The fixed first experiment is top20 -> top3 with 3 negatives')
    return config


def paths(config):
    out = ROOT / 'results' / config['run_id']
    qa = ROOT / 'qa' / config['run_id']
    return out, qa


def validate_inputs(train, dev, pool, corpus):
    for rows, split in [(train, 'train'), (dev, 'dev')]:
        if len({r['key'] for r in rows}) != len(rows):
            raise ValueError('Duplicate query keys')
        if any(r['split'] != split or not r['key'].startswith('hau:' + split + ':') for r in rows):
            raise ValueError('Wrong split')
    if {r['split_group_id'] for r in train} & {r['split_group_id'] for r in dev}:
        raise ValueError('Training/development group overlap')
    ids = {d['doc_id'] for d in pool}
    if len(ids) != len(pool) or ids != {r['gold_doc_id'] for r in train}:
        raise ValueError('Negative pool must be exactly training gold documents')
    corpus_map = {d['doc_id']: d for d in corpus}
    if len(corpus_map) != len(corpus):
        raise ValueError('Duplicate corpus document id')
    if any(d != corpus_map.get(d['doc_id']) for d in pool):
        raise ValueError('Training pool differs from public corpus')
    if any(r['gold_doc_id'] not in corpus_map for r in train + dev):
        raise ValueError('Gold document missing')


def load_data():
    from audit_splits import check_dataset
    audit = check_dataset()  # Test seal is hashed, never parsed as question/answer data.
    train = read_records(ROOT / 'data/train.jsonl')
    dev = read_records(ROOT / 'data/dev.jsonl')
    pool = read_records(ROOT / 'data/train_corpus.jsonl')
    corpus = read_records(ROOT / 'data/corpus.jsonl')
    validate_inputs(train, dev, pool, corpus)
    if tuple(map(len, (train, dev, pool, corpus))) != (179, 196, 173, 705):
        raise ValueError('Frozen dataset size drift')
    return train, dev, pool, corpus, audit


def stable_rank(scores, ids, k=None):
    values = np.asarray(scores)
    if values.shape != (len(ids),) or not np.isfinite(values).all():
        raise ValueError('Invalid ranking scores')
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate candidate ids')
    order = sorted(range(len(ids)), key=lambda i: (-float(values[i]), ids[i]))
    return order if k is None else order[:k]


def check_vectors(array, count, dimension=384):
    if array.shape != (count, dimension) or array.dtype != np.float32 or not np.isfinite(array).all():
        raise ValueError('Invalid embedding shape/dtype/value')
    if not np.allclose(np.linalg.norm(array, axis=1), 1.0, atol=1e-5):
        raise ValueError('Embeddings are not L2 normalized')


def find_corpus_cache(corpus, model_lock):
    for meta_path in sorted((ROOT / 'results/cache').glob('e5_*.json')):
        meta = read_json(meta_path)
        spec = meta['spec']
        expected = {'corpus_hash': digest(corpus), 'model': model_lock, 'pooling': 'attention_mask_mean',
                    'normalize': 'L2', 'prefixes': ['query: ', 'passage: '], 'max_length': 512}
        if any(spec.get(k) != v for k, v in expected.items()):
            continue
        vector_path = meta_path.with_suffix('.npy')
        if digest(spec) != meta['signature'] or file_hash(vector_path) != meta['array_sha256']:
            raise ValueError('Existing corpus cache failed integrity validation')
        vectors = np.load(vector_path, allow_pickle=False)
        check_vectors(vectors, len(corpus))
        return vectors, meta, meta_path
    raise ValueError('No verified matching corpus cache; refusing silent re-encoding')


def feature_tensor(query, passages):
    # Supports B,D + B,K,D and B,D + B,D; never includes ids, labels or English queries.
    if query.shape[-1] != passages.shape[-1]:
        raise ValueError('Embedding dimension mismatch')
    while query.ndim < passages.ndim:
        query = query.unsqueeze(-2)
    query = query.expand_as(passages)
    return torch.cat((query, passages, torch.abs(query - passages), query * passages), dim=-1)


class Reranker(nn.Module):
    def __init__(self, dimension=384, hidden=128, dropout=0.1):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(dimension * 4, hidden), nn.ReLU(),
                                     nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, features):
        return self.network(features).squeeze(-1)


def info_nce(logits, temperature):
    if logits.ndim != 2 or logits.shape[1] < 2 or temperature <= 0:
        raise ValueError('InfoNCE requires per-query positive/negative logits and temperature > 0')
    # Positive is column zero in each query; other queries are NOT implicit negatives.
    target = torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)
    return torch.nn.functional.cross_entropy(logits / temperature, target)


def alias_hits(row, document):
    text = ' ' + normalize_answer(document.get('title', '') + ' ' + document['text']) + ' '
    aliases = row.get('answer_pivot', []) + row.get('native_aliases', [])
    return sorted({normalize_answer(a) for a in aliases if normalize_answer(a)
                   and (' ' + normalize_answer(a) + ' ') in text})


def mine_negatives(train, pool, queries, pool_vectors, n=3):
    if {d['doc_id'] for d in pool} != {r['gold_doc_id'] for r in train}:
        raise ValueError('Attempt to mine outside training corpus')
    if len(queries) != len(train) or len(pool_vectors) != len(pool):
        raise ValueError('Misaligned mining embeddings')
    by_id = {d['doc_id']: d for d in pool}
    groups = collections.defaultdict(set)
    for row in train:
        if row['split'] != 'train':
            raise ValueError('Only training queries may mine negatives')
        groups[row['gold_doc_id']].add(row['split_group_id'])
    ids = [d['doc_id'] for d in pool]
    records, screening, skipped = [], [], []
    for query_index, row in enumerate(train):
        scores = pool_vectors @ queries[query_index]
        selected = []
        for rank, index in enumerate(stable_rank(scores, ids), 1):
            doc = pool[index]
            reasons = []
            if doc['doc_id'] == row['gold_doc_id']:
                reasons.append('gold_document')
            if row['split_group_id'] in groups[doc['doc_id']]:
                reasons.append('same_leakage_group')
            if normalize_answer(doc['title']) == normalize_answer(row['article_title']):
                reasons.append('same_article_title')
            if normalize_answer(doc['text']) == normalize_answer(by_id[row['gold_doc_id']]['text']):
                reasons.append('same_normalized_text')
            hits = alias_hits(row, doc)
            if hits:
                reasons.append('answer_alias_present')
            entry = {'key': row['key'], 'doc_id': doc['doc_id'], 'e5_rank_in_train_pool': rank,
                     'e5_score': float(scores[index]), 'exclusion_reasons': reasons, 'alias_hits': hits,
                     'decision': 'excluded' if reasons else 'selected_weak_negative',
                     'human_review_status': 'pending'}
            screening.append(entry)
            if not reasons:
                selected.append(entry)
            if len(selected) == n:
                break
        if len(selected) != n:
            skipped.append({'key': row['key'], 'reason': 'fewer_than_3_screened_candidates',
                            'available_negatives': len(selected)})
            continue
        records.append({'key': row['key'], 'split': 'train', 'split_group_id': row['split_group_id'],
                        'positive_doc_id': row['gold_doc_id'], 'negatives': selected,
                        'query_index': query_index, 'negative_label_status': LABEL_STATUS})
    return records, screening, skipped


def make_baseline(rows, queries, documents, corpus, k=20):
    ids = [d['doc_id'] for d in corpus]
    results = []
    for row, query in zip(rows, queries, strict=True):
        scores = documents @ query
        order = stable_rank(scores, ids)
        rank = next(i + 1 for i, j in enumerate(order) if ids[j] == row['gold_doc_id'])
        results.append({'key': row['key'], 'split_group_id': row['split_group_id'],
                        'gold_doc_id': row['gold_doc_id'], 'gold_rank': rank,
                        'top20': [{'doc_id': ids[j], 'e5_score': float(scores[j])} for j in order[:k]]})
    return results


def reranked_rows(baseline, scores):
    if scores.shape != (len(baseline), 20):
        raise ValueError('Expected scores for the SAME 20 candidates')
    results = []
    for base, values in zip(baseline, scores, strict=True):
        ids = [d['doc_id'] for d in base['top20']]
        order = stable_rank(values, ids)
        ranking = [ids[j] for j in order]
        if base['gold_doc_id'] in ranking:
            rank = ranking.index(base['gold_doc_id']) + 1
        else:
            if base['gold_rank'] <= 20:
                raise ValueError('Inconsistent baseline gold rank')
            rank = base['gold_rank']  # The tail of the original ranking is unchanged.
        results.append({'key': base['key'], 'split_group_id': base['split_group_id'],
                        'gold_doc_id': base['gold_doc_id'], 'baseline_gold_rank': base['gold_rank'],
                        'gold_rank': rank, 'rank_delta': base['gold_rank'] - rank,
                        'top20': [{**base['top20'][j], 'reranker_score': float(values[j])} for j in order]})
    return results


def metrics(rows):
    if not rows:
        raise ValueError('Cannot score an empty evaluation set')
    ranks = np.asarray([r['gold_rank'] for r in rows], dtype=np.int64)
    if np.any(ranks < 1):
        raise ValueError('Ranks are 1-based')
    result = {'n': len(rows), 'mrr': float(np.mean(1.0 / ranks)),
              'mrr_at_20': float(np.mean(np.where(ranks <= 20, 1.0 / ranks, 0.0)))}
    for k in (1, 3, 20):
        result['hit_at_' + str(k) + '_count'] = int(np.sum(ranks <= k))
        result['recall_at_' + str(k)] = float(np.mean(ranks <= k))
    return result


def paired_changes(baseline, reranked):
    if [r['key'] for r in baseline] != [r['key'] for r in reranked]:
        raise ValueError('Paired rows do not align')
    b = np.asarray([r['gold_rank'] for r in baseline])
    e = np.asarray([r['gold_rank'] for r in reranked])
    if not np.array_equal(b <= 20, e <= 20):
        raise ValueError('A reranker cannot change candidate Recall@20')
    return {'rank_improved': int(np.sum(e < b)), 'rank_worsened': int(np.sum(e > b)),
            'rank_tied': int(np.sum(e == b)), 'gained_top3': int(np.sum((b > 3) & (e <= 3))),
            'lost_top3': int(np.sum((b <= 3) & (e > 3)))}


def metric_values(rows, metric):
    ranks = np.asarray([r['gold_rank'] for r in rows], dtype=float)
    if metric == 'recall_at_3':
        return (ranks <= 3).astype(float)
    if metric == 'mrr':
        return 1.0 / ranks
    if metric == 'mrr_at_20':
        return np.where(ranks <= 20, 1.0 / ranks, 0.0)
    raise ValueError('Unknown metric')


def group_bootstrap(delta, groups, resamples=1000, seed=20261217):
    delta = np.asarray(delta, dtype=float)
    if len(delta) != len(groups) or not len(delta):
        raise ValueError('Bad bootstrap pairing')
    keys = sorted(set(groups))
    members = [np.asarray([i for i, g in enumerate(groups) if g == key]) for key in keys]
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(resamples):
        chosen = rng.integers(len(members), size=len(members))
        indices = np.concatenate([members[i] for i in chosen])
        estimates.append(float(delta[indices].mean()))
    return {'delta': float(delta.mean()), 'ci95': np.quantile(estimates, [0.025, 0.975]).tolist(),
            'unit': 'split_group_id', 'groups': len(keys), 'resamples': resamples, 'seed': seed,
            'interpretation': 'descriptive_dev_interval_after_dev_checkpoint_selection_not_test_inference'}


def verify_file_map(base, files):
    for relative, expected in files.items():
        if file_hash(base / relative) != expected:
            raise ValueError('Artifact changed: ' + relative)


def load_vectors(config, train, dev, corpus):
    out, _ = paths(config)
    manifest = read_json(out / 'cache/manifest.json')
    if manifest['config_sha256'] != digest(config):
        raise ValueError('Embedding config drift')
    expected = {'train': digest(train), 'dev': digest(dev), 'corpus': digest(corpus)}
    if manifest['dataset_digests'] != expected:
        raise ValueError('Embedding data identity drift')
    verify_file_map(out / 'cache', manifest['files'])
    arrays = [np.load(out / 'cache' / (name + '.npy'), allow_pickle=False) for name in ('train_queries', 'dev_queries', 'corpus')]
    for array, rows in zip(arrays, (train, dev, corpus), strict=True):
        check_vectors(array, len(rows))
    if manifest['train_query_keys'] != [r['key'] for r in train] or manifest['dev_query_keys'] != [r['key'] for r in dev]:
        raise ValueError('Query order drift')
    if manifest['corpus_doc_ids'] != [r['doc_id'] for r in corpus]:
        raise ValueError('Document order drift')
    return (*arrays, manifest)


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    with Path(path).open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
