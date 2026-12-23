"""Train-only, low-capacity residual ranking; no generation or encoder loads."""
from __future__ import annotations
import os
os.environ['MKL_THREADING_LAYER'] = 'SEQUENTIAL'
import math
import re
import unicodedata
from collections import Counter, defaultdict
import numpy as np
import torch
from torch import nn
from common import normalize_answer
from reranker_core import alias_hits, stable_rank


def tokens(text):
    text = unicodedata.normalize('NFKD', text.casefold())
    text = ''.join(c for c in text if not unicodedata.combining(c))
    return {s for s in re.findall(r'[^\W_]+', text, re.UNICODE) if len(s) >= 3 or s.isdigit()}


def build_idf(training_documents):
    if not training_documents:
        raise ValueError('Empty training text bank')
    counts = Counter(t for d in training_documents for t in tokens(d['title'] + ' ' + d['text']))
    n = len(training_documents)
    return {'n': n, 'unknown': math.log(1 + n),
            'terms': {t: math.log(1 + n / (1 + count)) for t, count in sorted(counts.items())}}


def lexical_features(question, documents, idf):
    terms = tokens(question)
    weights = {t: idf['terms'].get(t, idf['unknown']) for t in sorted(terms)}
    denominator = sum(weights.values()) or 1.0
    return np.asarray([[sum(weights[t] for t in sorted(terms & tokens(d[field]))) / denominator
                        for field in ('title', 'text')] for d in documents], dtype=np.float32)


def density(reference_queries, documents, k):
    if reference_queries.ndim != 2 or documents.ndim != 2 or not 1 <= k <= len(reference_queries):
        raise ValueError('Invalid density reference bank')
    sim = reference_queries @ documents.T
    return np.partition(sim, len(reference_queries) - k, axis=0)[-k:].mean(axis=0)


def training_features(train, pool, queries, pool_vectors, k=10):
    if any(r['split'] != 'train' or not r['key'].startswith('hau:train:') for r in train):
        raise ValueError('Training split only')
    if {d['doc_id'] for d in pool} != {r['gold_doc_id'] for r in train}:
        raise ValueError('Only training documents may be used as negatives')
    if len(train) != len(queries) or len(pool) != len(pool_vectors):
        raise ValueError('Embedding alignment mismatch')
    by_id = {d['doc_id']: j for j, d in enumerate(pool)}
    groups = defaultdict(set)
    for r in train:
        groups[r['gold_doc_id']].add(r['split_group_id'])
    idf = build_idf(pool)
    cosine = queries @ pool_vectors.T
    features, masks, target, review, density_audit = [], [], [], [], []
    for i, r in enumerate(train):
        reference = [j for j, other in enumerate(train) if other['split_group_id'] != r['split_group_id']]
        if len(reference) < k:
            raise ValueError('Too few group-excluded density references')
        hub = density(queries[reference], pool_vectors, k)
        lex = lexical_features(r['question'], pool, idf)
        features.append(np.column_stack([-hub, lex]))
        keep = np.zeros(len(pool), dtype=bool)
        positive = by_id[r['gold_doc_id']]
        target.append(positive)
        for j, d in enumerate(pool):
            reasons = []
            hits = alias_hits(r, d)
            if r['split_group_id'] in groups[d['doc_id']]: reasons.append('same_group')
            if normalize_answer(d['title']) == normalize_answer(r['article_title']): reasons.append('same_title')
            if normalize_answer(d['text']) == normalize_answer(pool[positive]['text']): reasons.append('same_text')
            if hits: reasons.append('answer_alias_present')
            keep[j] = j == positive or not reasons
            review.append({'key': r['key'], 'doc_id': d['doc_id'], 'is_positive': j == positive,
                           'selected_weak_negative': j != positive and bool(keep[j]),
                           'exclusion_reasons': reasons, 'alias_hits': hits,
                           'label_status': 'source_gold' if j == positive else 'auto_screened_not_human_verified'})
        if int(keep.sum()) < 2:
            raise ValueError('No screened negative for query')
        masks.append(keep)
        density_audit.append({'key': r['key'], 'excluded_group': r['split_group_id'],
                              'reference_keys': [train[j]['key'] for j in reference]})
    return (cosine.astype(np.float32), np.asarray(features, dtype=np.float32),
            np.asarray(masks), np.asarray(target, dtype=np.int64), idf, review, density_audit)


class AnchoredRanker(nn.Module):
    def __init__(self, initial=(0.5, 0.0, 0.0)):
        super().__init__()
        self.coefficients = nn.Parameter(torch.tensor(initial, dtype=torch.float32))

    def forward(self, cosine, features):
        if features.shape != (*cosine.shape, 3):
            raise ValueError('Expected density/title/text features')
        return cosine + torch.einsum('...f,f->...', features, self.coefficients)

    def project(self, lower, upper):
        with torch.no_grad():
            self.coefficients.copy_(self.coefficients.clamp(
                min=torch.tensor(lower), max=torch.tensor(upper)))


def contrastive_loss(scores, mask, target, temperature, smoothing):
    if scores.shape != mask.shape or target.shape != (len(scores),) or temperature <= 0:
        raise ValueError('Invalid contrastive inputs')
    if not mask[torch.arange(len(mask)), target].all() or not (mask.sum(1) >= 2).all():
        raise ValueError('Target excluded or no negatives')
    logp = torch.log_softmax((scores / temperature).masked_fill(~mask, -1e9), dim=1)
    hard = -logp[torch.arange(len(mask)), target]
    uniform = -(logp.masked_fill(~mask, 0).sum(1) / mask.sum(1))
    return ((1 - smoothing) * hard + smoothing * uniform).mean()


def candidate_inputs(rows, rankings, queries, corpus, document_vectors, document_density, idf):
    if len(rows) != len(rankings) or [r['key'] for r in rows] != [r['key'] for r in rankings]:
        raise ValueError('Ranking/query identity mismatch')
    by_id = {d['doc_id']: i for i, d in enumerate(corpus)}
    cosines, features = [], []
    for r, ranking, query in zip(rows, rankings, queries, strict=True):
        ids = [x['doc_id'] for x in ranking['top20']]
        if len(ids) != 20 or len(set(ids)) != 20:
            raise ValueError('Reranking requires exactly the unchanged twenty candidates')
        indices = [by_id[x] for x in ids]
        docs = [corpus[i] for i in indices]
        cosines.append(document_vectors[indices] @ query)
        features.append(np.column_stack([-document_density[indices], lexical_features(r['question'], docs, idf)]))
    return np.asarray(cosines, dtype=np.float32), np.asarray(features, dtype=np.float32)
