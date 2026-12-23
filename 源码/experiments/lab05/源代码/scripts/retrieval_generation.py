"""Matched D / D-prime generation on the original 24 development questions."""
from __future__ import annotations
import copy
import hashlib
import json
import os
import uuid
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from common import ROOT, digest, file_hash, read_json, read_records, answer_metrics
from pilot_core import make_request
from output_contract_v2 import payload_wire_bytes, validate_contract, output_order
from run_output_contract_v1 import now, exclusive_json, append_record

NAME = 'retrieval_generation_v1_20261217'
OUT = ROOT / 'results' / NAME
QA = ROOT / 'qa' / NAME
CONFIG = ROOT / 'configs/retrieval_generation_v1.json'
ARMS = ['D_e5', 'Dprime_density_k10']


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def check_hashes(mapping):
    bad = [name for name, expected in mapping.items()
           if not (ROOT / name).is_file() or file_hash(ROOT / name) != expected]
    require(not bad, 'Frozen input/code changed: ' + ', '.join(bad[:10]))


def same_generation_except_context(left, right):
    a, b = copy.deepcopy(left), copy.deepcopy(right)
    for obj in (a, b):
        require(len(obj['messages']) == 2, 'Expected two messages')
        text = obj['messages'][1]['content']
        before, context = text.split('\n\nReference passages:\n', 1)
        _, ending = context.rsplit('\n\nReturn the JSON object only.', 1)
        obj['messages'][1]['content'] = before + '\n\nReference passages:\n[CONTEXT]' + ending
    require(payload_wire_bytes(a) == payload_wire_bytes(b), 'Non-context generation difference')


def make_pair(row, corpus, rankings, generation, predecessor):
    """Question text and retrieval IDs are the only question-dependent generation inputs."""
    result = []
    for arm in ARMS:
        ranking = rankings[arm]
        require(len(ranking['top20']) == 20, 'Expected twenty retrieved candidates')
        ids = [x['doc_id'] for x in ranking['top20']]
        require(len(set(ids)) == 20 and all(x in corpus for x in ids), 'Invalid retrieval candidates')
        payload, evidence = make_request({'question': row['question']}, 'e5_rag', corpus,
                                         {'top20': ranking['top20']}, generation)
        payload = copy.deepcopy(payload)
        payload['format'] = copy.deepcopy(predecessor['payload']['format'])
        result.append({'key': row['key'], 'split_group_id': row['split_group_id'],
                       'sampling_type': row['sampling_type'], 'arm': arm,
                       'condition': 'e5_rag', 'payload': payload, 'evidence': evidence,
                       'wire_payload_sha256': sha_bytes(payload_wire_bytes(payload)),
                       'payload_sha256': digest(payload), 'gold_rank': ranking['gold_rank'],
                       'gold_evidence_provided': row['gold_doc_id'] in ids[:3]})
    require(payload_wire_bytes(result[0]['payload']) == payload_wire_bytes(predecessor['payload']),
            'D request does not exactly replay the frozen predecessor input')
    same_generation_except_context(result[0]['payload'], result[1]['payload'])
    return result


def frozen_files():
    result = {}
    for directory in ['data', 'configs', 'scripts', 'tests', 'results', 'qa', 'annotations', 'logs']:
        for path in sorted((ROOT / directory).rglob('*')):
            if not path.is_file() or '__pycache__' in path.parts or path.suffix in {'.pyc', '.lock'}:
                continue
            if NAME in path.parts:
                continue
            result[path.relative_to(ROOT).as_posix()] = file_hash(path)
    return result


def build_plan():
    if (OUT / 'plan.json').exists():
        return load_plan()
    cfg = read_json(CONFIG)
    require(cfg['run_id'] == NAME and cfg['questions'] == 24 and cfg['maximum_generation_calls'] == 48,
            'Unexpected experiment size')
    require(cfg['arms'] == ARMS and cfg['density_k'] == 10 and cfg['context_k'] == 3,
            'Unplanned retrieval variant')
    require(not any(cfg[k] for k in ['reuse_previous_outputs', 'deduplicate_identical_inputs',
                                      'automatic_repairs', 'implicit_retries', 'test_evaluations']),
            'Unexpected evaluation/caching policy')
    sample = read_records(ROOT / cfg['sample'])
    corpus_rows = read_records(ROOT / 'data/corpus.jsonl')
    lock = read_json(ROOT / 'configs/pilot_sample_lock.json')
    require(digest(sample) == lock['sample_sha256'] and digest(corpus_rows) == lock['corpus_sha256'],
            'Original sample/corpus lock mismatch')
    require(len(sample) == 24 and all(r['split'] == 'dev' for r in sample), 'Dev only')
    require(len({r['key'] for r in sample}) == 24 and len({r['split_group_id'] for r in sample}) == 24,
            'Duplicate query/group')
    parent = read_json(ROOT / cfg['generation_parent'])
    generation = parent['generation_config']
    require(generation == read_json(ROOT / 'configs/pilot.json'), 'Generation config drift')
    require(parent['sample_keys'] == [r['key'] for r in sample], 'Predecessor sample differs')
    old = {r['key']: r for r in parent['requests'] if r['condition'] == 'e5_rag'}
    corpus = {r['doc_id']: r for r in corpus_rows}
    predictions = {}
    for arm, filename in zip(ARMS, ['baseline_e5.jsonl', 'density_k10.jsonl'], strict=True):
        values = read_records(ROOT / cfg['retrieval_parent'] / 'predictions' / filename)
        require(len(values) == 196 and len({v['key'] for v in values}) == 196, 'Retrieval parent row count')
        require(all(v['key'].startswith('hau:dev:') for v in values), 'Unexpected retrieval split')
        predictions[arm] = {r['key']: r for r in values}
    requests = []
    identical = []
    for i, row in enumerate(sample):
        pair = make_pair(row, corpus, {a: predictions[a][row['key']] for a in ARMS}, generation, old[row['key']])
        if pair[0]['wire_payload_sha256'] == pair[1]['wire_payload_sha256']:
            identical.append(row['key'])
        if i % 2:
            pair.reverse()
        for item in pair:
            item['sequence'] = len(requests) + 1
            item['request_id'] = digest({'run': NAME, 'key': item['key'], 'arm': item['arm'],
                                          'wire_sha256': item['wire_payload_sha256']})
            requests.append(item)
    execution = copy.deepcopy(parent['execution_policy'])
    execution.update({'id': 'warning_only_serial_save_unload_matched_retrieval_v1',
                      'after_runtime_floor_crossing': 'record_warning_save_unload_continue'})
    require(not OUT.exists(), 'Incomplete preparation exists; do not overwrite')
    plan = {'experiment_id': NAME, 'created_at': now(), 'config': cfg,
            'generation_config': generation, 'expected_model_fingerprint': parent['expected_model_fingerprint'],
            'stage_config': {'results_dir': OUT.relative_to(ROOT).as_posix()}, 'execution_policy': execution,
            'identity_reference': 'logs/ollama_preflight.json', 'sample_keys': [r['key'] for r in sample],
            'sample_sha256': digest(sample), 'requests': requests, 'planned_requests': 48,
            'identical_input_pair_keys': identical, 'protected_sha256': frozen_files(),
            'reference_labels_used_for_generation': False, 'human_review_completed': False,
            'test_label_parsing': False, 'interpretation': 'exploratory_selected_method_on_reused_balanced_dev_sample'}
    OUT.mkdir(parents=True, exist_ok=False)
    exclusive_json(OUT / 'plan.json', plan)
    exclusive_json(OUT / 'plan_seal.json', {'at': now(), 'plan_sha256': file_hash(OUT / 'plan.json')})
    return plan


def load_plan():
    require(file_hash(OUT / 'plan.json') == read_json(OUT / 'plan_seal.json')['plan_sha256'], 'Plan seal mismatch')
    plan = read_json(OUT / 'plan.json')
    check_hashes(plan['protected_sha256'])
    return plan


def score_response(raw_text, item, aliases):
    parsed, validation = validate_contract(raw_text, item)
    metric = answer_metrics(parsed['answer'], aliases, parsed['abstain'])
    primary = metric if validation['contract_valid'] else {'em': 0.0, 'token_f1': 0.0}
    return {'parsed': parsed, 'contract_validation': validation,
            'automatic_metrics': primary, 'raw_text_metrics': metric,
            'output_order': output_order(raw_text)}


def artifact(path):
    return {'path': path.relative_to(ROOT).as_posix(), 'sha256': file_hash(path)}


def saved_responses(plan):
    items = {r['request_id']: r for r in plan['requests']}
    sample = {r['key']: r for r in read_records(ROOT / 'data/pilot_dev.jsonl')}
    rows = read_records(OUT / 'generation.jsonl') if (OUT / 'generation.jsonl').exists() else []
    seen = set()
    for row in rows:
        rid = row['request_id']
        require(rid in items and rid not in seen, 'Unknown/duplicate saved request')
        seen.add(rid)
        item = items[rid]
        require(row['key'] == item['key'] and row['arm'] == item['arm'], 'Saved row identity mismatch')
        require(row['wire_payload_sha256'] == item['wire_payload_sha256'], 'Saved wire identity mismatch')
        require(row['model_fingerprint'] == plan['expected_model_fingerprint'], 'Saved model identity mismatch')
        require(row['generation_calls'] == 1 and row['automatic_repair_calls'] == 0, 'Call budget mismatch')
        check_hashes({v['path']: v['sha256'] for v in row['artifacts'].values()})
        body = (ROOT / row['artifacts']['request']['path']).read_bytes()
        require(body == payload_wire_bytes(item['payload']), 'Saved request bytes mismatch')
        raw = read_json(ROOT / row['artifacts']['raw']['path'])
        events = read_records(ROOT / row['artifacts']['events']['path'])
        stream_events = [json.loads(x) for x in (ROOT / row['artifacts']['stream']['path']).read_bytes().splitlines() if x.strip()]
        require(events == raw['chunks'] == stream_events, 'Stream/event mismatch')
        require(events and events[-1].get('done') is True, 'Incomplete saved generation')
        require(''.join(e.get('message', {}).get('content', '') for e in events) == raw['content'] == row['raw_response'],
                'Raw response content mismatch')
        require(raw['final'] == row['ollama_final'] == events[-1], 'Final metadata mismatch')
        expected = score_response(raw['content'], item, sample[item['key']]['native_aliases'])
        require(all(row[k] == v for k, v in expected.items()), 'Saved metrics differ from raw output')
        resource = read_json(ROOT / row['artifacts']['resources']['path'])
        require(resource['summary'] == row['resource_summary'], 'Resource summary mismatch')
        source = read_json(ROOT / row['artifacts']['response']['path'])
        require(source == {k: v for k, v in row.items() if k != 'artifacts'} | {
                    'artifacts': {k: v for k, v in row['artifacts'].items() if k != 'response'}},
                'Response journal differs from saved response')
    return {r['request_id']: r for r in rows}


def audit_attempts(plan, saved):
    attempts = read_records(OUT / 'attempts.jsonl') if (OUT / 'attempts.jsonl').exists() else []
    planned = {r['request_id'] for r in plan['requests']}
    counts = {name: Counter(r['request_id'] for r in attempts if r['event'] == name)
              for name in ['started', 'send_attempted', 'completed']}
    require(all(set(c).issubset(planned) and all(n == 1 for n in c.values()) for c in counts.values()),
            'Unknown or repeated generation attempt')
    require(set(counts['completed']) == set(saved), 'Completed receipt/result mismatch')
    require(set(counts['started']) == set(counts['send_attempted']) == set(saved),
            'Unresolved attempt retained; no implicit retry')
    controls = read_records(OUT / 'controls.jsonl') if (OUT / 'controls.jsonl').exists() else []
    released = {}
    for item in controls:
        if item['event'] == 'finished':
            path = ROOT / item['artifact']
            require(file_hash(path) == item['sha256'], 'Unload artifact changed')
            record = read_json(path)
            require(record['released'] is True and item['released'] is True, 'Unconfirmed unload')
            require(not record['after']['allocation']['models'], 'Resident model after unload')
            require(item['request_id'] not in released, 'Duplicate unload completion')
            released[item['request_id']] = record
    require(set(released) == set(saved), 'Saved response missing confirmed unload')
    return {'send_attempts': sum(counts['send_attempted'].values()), 'saved': len(saved),
            'unloads_confirmed': len(released), 'implicit_retries': 0}


@contextmanager
def run_lock():
    coordinator = ROOT / 'results/pilot_running.lock'
    local = OUT / 'running.lock'
    acquired, token = [], uuid.uuid4().hex
    def foreign():
        return [p for p in (ROOT / 'results').rglob('running.lock') if p != local]
    def owned():
        require(not foreign(), 'Another experiment is active')
        require(all(p.exists() and read_json(p).get('token') == token for p in acquired), 'Lost lock ownership')
    require(not foreign() and not coordinator.exists() and not local.exists(), 'Existing experiment lock')
    try:
        for path in [coordinator, local]:
            exclusive_json(path, {'pid': os.getpid(), 'at': now(), 'token': token, 'owner': NAME})
            acquired.append(path)
        owned()
        yield owned
    finally:
        for path in reversed(acquired):
            if path.exists() and read_json(path).get('token') == token:
                path.unlink()
