"""Result-independent split hygiene based only on questions and evidence identities."""
from __future__ import annotations
import collections
import html
import itertools
import urllib.parse
from common import digest, normalize_answer, passage_key

SPLITS = ('train', 'dev', 'test')
PAIRS = tuple(itertools.combinations(SPLITS, 2))


def text_key(value):
    return normalize_answer(html.unescape(value or ''))


def article_key(value):
    value = urllib.parse.unquote(html.unescape(value or ''))
    if value.startswith(('https://', 'http://')):
        value = urllib.parse.urlsplit(value).path.removeprefix('/wiki/')
    return passage_key(value.replace('_', ' ')).casefold()


def identities(row):
    # Do not consult answer aliases, answer offsets, or any model output.
    return {
        'question_hau': text_key(row['question']),
        'question_en': text_key(row.get('question_en', '')),
        'passage_exact': passage_key(row['gold_context_original']),
        'passage_loose': text_key(row['gold_context_original']),
        'article_title': article_key(row.get('article_title', '')),
    }


def overlap_matrix(rows, dimensions):
    by_split = {s: [identities(r) for r in rows if r['split'] == s] for s in SPLITS}
    result = {}
    for field in dimensions:
        sets = {s: {r[field] for r in rs if r[field]} for s, rs in by_split.items()}
        result[field] = {f'{a}__{b}': len(sets[a] & sets[b]) for a, b in PAIRS}
    return result


def near_duplicate_edges(rows, policy):
    """Conservative lexical matching; thresholds fixed before observing model results."""
    ids = [identities(r) for r in rows]
    edges = []
    for field, cfg in policy['lexical_near_duplicates'].items():
        n = cfg['ngram']
        features = []
        for item in ids:
            tokens = item[field].split()
            grams = ({tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1)}
                     if len(tokens) >= cfg['min_tokens'] else set())
            features.append(grams)
        for i, a in enumerate(features):
            if not a:
                continue
            for j in range(i+1, len(rows)):
                b = features[j]
                if not b or ids[i][field] == ids[j][field]:
                    continue  # Exact duplicates have their own edges.
                common = len(a & b)
                if not common:
                    continue
                jac = common / (len(a) + len(b) - common)
                containment = common / min(len(a), len(b))
                cmin = cfg['containment_min']
                if jac >= cfg['jaccard_min'] or (cmin is not None and containment >= cmin):
                    edges.append({'left': rows[i]['key'], 'right': rows[j]['key'],
                                  'field': field, 'jaccard': round(jac, 6),
                                  'containment': round(containment, 6)})
    return edges


def partition_rows(input_rows, policy):
    rows = sorted((dict(r) for r in input_rows), key=lambda r: r['key'])
    if len({r['key'] for r in rows}) != len(rows):
        raise ValueError('Duplicate split-qualified row key')
    ids = [identities(r) for r in rows]
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(i, j):
        a, b = find(i), find(j)
        if a != b:
            parent[max(a, b)] = min(a, b)

    exact_edges = []
    direct_fields = collections.defaultdict(set)
    for field in policy['exact_dimensions']:
        buckets = collections.defaultdict(list)
        for i, item in enumerate(ids):
            if item[field]:
                buckets[item[field]].append(i)
        for value, members in sorted(buckets.items()):
            if len(members) < 2:
                continue
            for j in members[1:]:
                join(members[0], j)
            keys = [rows[j]['key'] for j in members]
            exact_edges.append({'field': field, 'identity_sha256': digest(value), 'members': keys})
            for key in keys:
                direct_fields[key].add(field)

    near_edges = near_duplicate_edges(rows, policy)
    index = {r['key']: i for i, r in enumerate(rows)}
    for edge in near_edges:
        join(index[edge['left']], index[edge['right']])
        for key in [edge['left'], edge['right']]:
            direct_fields[key].add('near_' + edge['field'])

    components = collections.defaultdict(list)
    for i in range(len(rows)):
        components[find(i)].append(i)
    priority = {s: i for i, s in enumerate(policy['priority'])}
    clean = {s: [] for s in SPLITS}
    quarantined, removed, membership, groups = [], [], [], []
    for member_indices in components.values():
        keys = sorted(rows[i]['key'] for i in member_indices)
        group_id = 'grp_' + digest({'protocol': policy['protocol_id'], 'keys': keys})[:20]
        owner = min((rows[i]['split'] for i in member_indices), key=priority.get)
        groups.append({'group_id': group_id, 'reserved_split': owner, 'members': keys})
        for i in member_indices:
            row = rows[i]
            row['split_group_id'] = group_id
            row['article_key'] = ids[i]['article_title']
            reason = None
            if row['split'] != owner:
                state = 'excluded_lower_priority'
                reason = 'component_reserved_for_' + owner
                removed.append({'key': row['key'], 'group_id': group_id, 'reserved_split': owner,
                                'reason': reason, 'component_members': keys,
                                'matching_fields': sorted(direct_fields[row['key']])})
            elif not ids[i]['article_title']:
                state = 'quarantined_missing_article_title'
                reason = 'no_source_article_title_do_not_guess'
                quarantined.append(row)
            else:
                state = 'retained'
                clean[owner].append(row)
            membership.append({'key': row['key'], 'source_split': row['split'], 'reserved_split': owner,
                               'group_id': group_id, 'state': state, 'reason': reason,
                               'identity_hashes': {f: digest(v) if v else None for f, v in ids[i].items()}})
    for s in SPLITS:
        clean[s].sort(key=lambda r: r['key'])
    membership.sort(key=lambda r: r['key'])
    groups.sort(key=lambda r: r['group_id'])
    after_rows = [r for s in SPLITS for r in clean[s]]
    after = overlap_matrix(after_rows, policy['exact_dimensions'])
    if any(v for matrix in after.values() for v in matrix.values()):
        raise AssertionError('Exact identity crosses retained splits')
    retained = {r['key']: r['split'] for r in after_rows}
    cross_near = [e for e in near_edges if e['left'] in retained and e['right'] in retained
                  and retained[e['left']] != retained[e['right']]]
    if cross_near:
        raise AssertionError('Lexical near-duplicate crosses retained splits')
    group_sets = {s: {r['split_group_id'] for r in rs} for s, rs in clean.items()}
    group_overlap = {f'{a}__{b}': len(group_sets[a] & group_sets[b]) for a, b in PAIRS}
    if any(group_overlap.values()):
        raise AssertionError('Connected component crosses retained splits')
    audit = {
        'schema_version': 2, 'protocol_id': policy['protocol_id'], 'policy_sha256': digest(policy),
        'input_evidence_rows': {s: sum(r['split'] == s for r in rows) for s in SPLITS},
        'retained_questions': {s: len(v) for s, v in clean.items()},
        'retained_groups': {s: len(v) for s, v in group_sets.items()},
        'quarantined_keys': [r['key'] for r in quarantined], 'removed_rows': removed,
        'before_overlap': overlap_matrix(rows, policy['exact_dimensions']), 'after_overlap': after,
        'group_overlap_after': group_overlap, 'lexical_near_edges': near_edges,
        'cross_split_lexical_near_edges_before': sum(rows[index[e['left']]]['split'] != rows[index[e['right']]]['split'] for e in near_edges),
        'cross_split_lexical_near_edges_after': len(cross_near), 'exact_identity_edges': exact_edges,
        'components': groups, 'semantic_paraphrase_absence_proven': False,
        'limitations': policy['limitations'],
    }
    return clean, quarantined, membership, audit
