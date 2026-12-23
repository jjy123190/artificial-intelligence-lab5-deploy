"""Fail closed on dataset/lock drift without reading held-out question or answer text."""
from common import *
from split_rules import PAIRS


def check_dataset():
    prep = read_json(ROOT/'results/data_preparation.json')
    lock = read_json(ROOT/'configs/pilot_sample_lock.json')
    policy = read_json(ROOT/'configs/split_policy.json')
    if prep.get('schema_version') != 2 or lock.get('split_protocol') != policy['protocol_id']:
        raise ValueError('Group-disjoint dataset protocol is required')
    for name, expected in prep['files'].items():
        if file_hash(ROOT/name) != expected:
            raise ValueError('Dataset file changed: ' + name)
    for name, expected in prep['pipeline_hashes'].items():
        if file_hash(ROOT/'scripts'/name) != expected:
            raise ValueError('Data preparation code changed: ' + name)
    if digest(policy) != lock['policy_sha256']:
        raise ValueError('Split policy lock mismatch')
    audit = read_json(ROOT/'results/split_audit.json')
    if digest(audit) != lock['split_audit_sha256']:
        raise ValueError('Split audit lock mismatch')
    membership = [r for r in read_records(ROOT/'data/split_membership.jsonl') if r['state'] == 'retained']
    for dimension in policy['exact_dimensions'] + ['group_id']:
        sets = {}
        for split in ['train', 'dev', 'test']:
            values = [r['group_id'] if dimension == 'group_id' else r['identity_hashes'][dimension]
                      for r in membership if r['source_split'] == split]
            sets[split] = {v for v in values if v}
        for a, b in PAIRS:
            if sets[a] & sets[b]:
                raise ValueError(f'Leakage found: {dimension}, {a}/{b}')
    if audit['cross_split_lexical_near_edges_after'] != 0:
        raise ValueError('Lexical near-duplicate leakage')
    corpus = read_records(ROOT/'data/corpus.jsonl')
    pilot = read_records(ROOT/'data/pilot_dev.jsonl')
    if digest(corpus) != lock['corpus_sha256'] or digest(pilot) != lock['sample_sha256']:
        raise ValueError('Locked corpus/pilot changed')
    if len({r['split_group_id'] for r in pilot}) != len(pilot):
        raise ValueError('Pilot repeats an evidence/question group')
    dev_keys = {r['key'] for r in membership if r['source_split'] == 'dev'}
    if any(r['split'] != 'dev' or r['key'] not in dev_keys for r in pilot):
        raise ValueError('Pilot is not a subset of retained dev')
    train = read_records(ROOT/'data/train.jsonl')
    pool = read_records(ROOT/'data/train_corpus.jsonl')
    if {d['doc_id'] for d in pool} != {r['gold_doc_id'] for r in train}:
        raise ValueError('Supervised negative pool is not training-only')
    seal = read_json(ROOT/'data/heldout/test_seal.json')
    if seal['sha256'] != file_hash(ROOT/'data/heldout/test_labels.jsonl'):
        raise ValueError('Held-out seal changed')
    return {'status': 'passed', 'protocol': policy['protocol_id'], 'counts': prep['counts'],
            'pilot_questions': len(pilot), 'test_status': seal['status'],
            'test_label_text_read_by_this_check': False}


if __name__ == '__main__':
    print(canonical(check_dataset()))
