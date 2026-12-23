"""Isolated v1 output-contract experiment. Frozen baseline modules are read-only."""
import copy
import itertools
import json
from pathlib import Path
from jsonschema import Draft202012Validator
from common import ROOT, canonical, digest, file_hash, read_json, read_records, validate_output, answer_metrics
from pilot_core import request_identity
from run_pilot import plans

CONFIG_PATH = ROOT / 'configs/output_contract_v1.json'
GENERATION_FILES = ['common.py', 'pilot_core.py', 'run_pilot.py', 'audit_splits.py',
                    'split_rules.py', 'output_contract_v1.py', 'run_output_contract_v1.py']
HUMAN_FIELDS = ['answer_correct_0_1_or_unknown', 'hausa_acceptable_yes_no_unknown',
                'factual_error_yes_no_unknown', 'citation_support_yes_no_na_unknown',
                'unverifiable_reason', 'reviewer_notes']


def make_schema(provided_ids, evidence_condition):
    ids = list(provided_ids)
    if len(ids) > 3 or len(set(ids)) != len(ids) or any(not isinstance(x, str) or not x for x in ids):
        raise ValueError('Expected at most three distinct nonempty evidence IDs')
    if bool(ids) != bool(evidence_condition):
        raise ValueError('Evidence condition and provided IDs disagree')
    allowed = [list(p) for n in range(1, len(ids) + 1) for p in itertools.permutations(ids, n)]
    def branch(abstain):
        return {'type': 'object', 'properties': {
            'answer': {'type': 'string', 'const': ''} if abstain else {'type': 'string', 'minLength': 1},
            'citations': {'type': 'array', 'const': []} if abstain or not ids else {'type': 'array', 'enum': allowed},
            'abstain': {'type': 'boolean', 'const': abstain}},
            'required': ['answer', 'citations', 'abstain'], 'additionalProperties': False}
    schema = {'anyOf': [branch(True), branch(False)]}
    Draft202012Validator.check_schema(schema)
    return schema


def change_format_only(item):
    updated = copy.deepcopy(item)
    updated['payload']['format'] = make_schema([e['citation_id'] for e in item['evidence']], item['condition'] != 'closed_book')
    before = {k: v for k, v in item['payload'].items() if k != 'format'}
    after = {k: v for k, v in updated['payload'].items() if k != 'format'}
    if before != after or updated['evidence'] != item['evidence']:
        raise ValueError('A non-format part of the request changed')
    updated['baseline_payload_sha256'] = item['payload_sha256']
    updated['payload_sha256'] = digest(updated['payload'])
    return updated


def validate_contract(text, item):
    ids = [e['citation_id'] for e in item['evidence']]
    parsed = validate_output(text, ids, item['condition'] != 'closed_book')
    errors = []
    def unique_object(pairs):
        obj = {}
        for k, v in pairs:
            if k in obj:
                raise ValueError('duplicate_json_key:' + k)
            obj[k] = v
        return obj
    try:
        obj = json.loads(text, object_pairs_hook=unique_object,
                         parse_constant=lambda x: (_ for _ in ()).throw(ValueError('invalid_json_constant:' + x)))
        errors = [e.message for e in Draft202012Validator(item['payload']['format']).iter_errors(obj)]
    except (ValueError, TypeError) as exc:
        errors = [str(exc)]
    return parsed, {'json_schema_valid': not errors, 'json_schema_errors': errors,
                    'contract_valid': not errors and parsed['schema_valid'] and parsed['citation_ids_valid'] is True,
                    'postprocessed': False, 'automatic_repair_calls': 0}


def check_protected(config):
    manifest = read_json(ROOT / config['baseline_manifest'])
    bad = [rel for rel, expected in manifest['frozen_files'].items() if file_hash(ROOT / rel) != expected]
    if bad:
        raise ValueError('Protected baseline drift: ' + ', '.join(bad))
    return {'protected_files_checked': len(manifest['frozen_files']), 'all_unchanged': True,
            'manifest_sha256': file_hash(ROOT / config['baseline_manifest'])}


def build_plan():
    stage = read_json(CONFIG_PATH)
    integrity = check_protected(stage)
    config = read_json(ROOT / stage['baseline_config'])
    if config['minimum_available_ram_gib'] != 1.5 or stage['minimum_available_ram_cold_gib'] < 6.5:
        raise ValueError('RAM safety gates must not be lowered')
    if stage['automatic_repair_calls'] != 0 or stage['only_payload_change'] != 'format':
        raise ValueError('Unregistered intervention')
    sample, original = plans(config)
    state = read_json(ROOT / 'results/pilot_run_status.json')
    baseline = read_records(ROOT / 'results/pilot_generation.jsonl')
    active = set(state['active_request_ids'])
    baseline = [r for r in baseline if r['request_id'] in active and r['status'] == 'completed']
    if state['status'] != 'completed' or len(baseline) != 72 or len({r['request_id'] for r in baseline}) != 72:
        raise ValueError('Expected 72 unique completed frozen baseline requests')
    old = {(r['key'], r['condition']): r for r in baseline}
    code_hashes = {name: file_hash(ROOT / 'scripts' / name) for name in GENERATION_FILES}
    fingerprint = digest({'generation_files': code_hashes, 'stage_config_sha256': file_hash(CONFIG_PATH)})
    request_plan = []
    for item in original:
        b = old[(item['key'], item['condition'])]
        if b['payload_sha256'] != item['payload_sha256'] or b['model_fingerprint'] != state['model_fingerprint']:
            raise ValueError('Frozen baseline identity mismatch')
        expected_old_id = request_identity(item['payload'], state['model_fingerprint'], state['code_fingerprint'])
        if b['request_id'] != expected_old_id:
            raise ValueError('Frozen baseline request ID mismatch')
        p = change_format_only(item)
        p['baseline_request_id'] = b['request_id']
        p['request_id'] = request_identity(p['payload'], state['model_fingerprint'], fingerprint)
        request_plan.append(p)
    if len(request_plan) != 72 or len(sample) != 24 or len({p['request_id'] for p in request_plan}) != 72:
        raise ValueError('Unexpected experiment size')
    document = {'experiment_id': stage['experiment_id'], 'scope': stage['scope'],
                'stage_config': stage, 'generation_config': config, 'code_hashes': code_hashes,
                'code_fingerprint': fingerprint, 'expected_model_fingerprint': state['model_fingerprint'],
                'sample_sha256': digest(sample), 'sample_keys': [r['key'] for r in sample],
                'baseline_integrity': integrity, 'planned_requests': len(request_plan),
                'only_payload_change': 'format', 'requests': request_plan, 'test_evaluations': 0}
    return sample, old, document


def result_directory(document):
    return ROOT / document['stage_config']['results_dir']


def verify_completed(document):
    directory = result_directory(document)
    log = directory / 'generation.jsonl'
    records = read_records(log) if log.exists() else []
    plan = {p['request_id']: p for p in document['requests']}
    sample = {r['key']: r for r in read_records(ROOT / 'data/pilot_dev.jsonl')}
    verified = {}
    for row in records:
        rid = row['request_id']
        if rid in verified or rid not in plan or row.get('status') != 'completed':
            raise ValueError('Duplicate, foreign, or incomplete generation record')
        item = plan[rid]
        for field in ['key', 'condition', 'payload_sha256', 'baseline_request_id']:
            if row[field] != item[field]:
                raise ValueError('Generation identity mismatch: ' + field)
        if row['code_fingerprint'] != document['code_fingerprint'] or row['model_fingerprint'] != document['expected_model_fingerprint']:
            raise ValueError('Generation code/model mismatch')
        raw_path = directory / 'raw' / (rid + '.json')
        if row['raw_sha256'] != file_hash(raw_path):
            raise ValueError('Raw response digest mismatch')
        raw = read_json(raw_path)
        if raw['content'] != row['raw_response'] or raw['final'] != row['ollama_final']:
            raise ValueError('Raw response and record disagree')
        events_path = directory / 'raw' / (rid + '.events.jsonl')
        events = read_records(events_path)
        if file_hash(events_path) != row['events_sha256'] or events != raw['chunks']:
            raise ValueError('Stream event artifact mismatch')
        if not raw['final'].get('done') or not events or events[-1] != raw['final']:
            raise ValueError('Missing final done event')
        if ''.join(e.get('message', {}).get('content', '') for e in events) != raw['content']:
            raise ValueError('Stream content mismatch')
        parsed, contract = validate_contract(raw['content'], item)
        metrics = answer_metrics(parsed['answer'], sample[item['key']]['native_aliases'], parsed['abstain'])
        if parsed != row['parsed'] or contract != row['contract_validation'] or metrics != row['automatic_metrics']:
            raise ValueError('Stored validation or diagnostic scores differ from recomputation')
        if row['generation_calls'] != 1 or row['automatic_repair_calls'] != 0:
            raise ValueError('Unexpected extra generation calls')
        verified[rid] = row
    return verified


def pending_or_failed_attempts(document, verified):
    attempts = result_directory(document) / 'attempts.jsonl'
    rows = read_records(attempts) if attempts.exists() else []
    expected = {p['request_id'] for p in document['requests']}
    started = set()
    for row in rows:
        rid = row['request_id']
        if rid not in expected:
            raise ValueError('Foreign request in attempt ledger')
        if row['event'] == 'started':
            if rid in started:
                raise ValueError('Duplicate model attempt; silent retries forbidden')
            started.add(rid)
    if not set(verified) <= started:
        raise ValueError('Completed result lacks a durable started receipt')
    return sorted(started - set(verified))


def memory_gate(available_gib, loaded_models, document):
    name = document['generation_config']['model']
    if any(m.get('name', m.get('model')) != name for m in loaded_models):
        return {'ok': False, 'reason': 'another_model_loaded', 'available_ram_gib': available_gib}
    warm = bool(loaded_models)
    floor = document['generation_config']['minimum_available_ram_gib']
    required = floor if warm else document['stage_config']['minimum_available_ram_cold_gib']
    return {'ok': available_gib >= required, 'reason': None if available_gib >= required else 'insufficient_available_ram',
            'model_loaded': warm, 'available_ram_gib': available_gib, 'required_available_ram_gib': required,
            'per_request_safety_floor_gib': floor, 'cold_load_gate_gib': document['stage_config']['minimum_available_ram_cold_gib']}
