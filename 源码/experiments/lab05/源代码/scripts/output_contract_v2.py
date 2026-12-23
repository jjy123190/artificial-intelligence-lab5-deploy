"""Decision-first schema-order experiment, isolated from immutable baseline and v1."""
import copy
import hashlib
import json
import requests
from common import ROOT, digest, file_hash, read_json, read_records
import output_contract_v1 as prior

CONFIG_PATH = ROOT / 'configs/output_contract_v2.json'
KEY_ORDER = ['abstain', 'answer', 'citations']
GENERATION_FILES = prior.GENERATION_FILES + [
    'resources.py', 'output_contract_v2.py', 'run_output_contract_v2.py']
HUMAN_FIELDS = prior.HUMAN_FIELDS
validate_contract = prior.validate_contract
memory_gate = prior.memory_gate
result_directory = prior.result_directory


def byte_hash(body):
    return hashlib.sha256(body).hexdigest()


def ordered_document(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def payload_wire_bytes(payload):
    """Use the actual Requests serializer, not canonical sorted-key JSON."""
    request = requests.Request('POST', 'http://127.0.0.1:11434/api/chat', json=payload)
    body = request.prepare().body
    if not isinstance(body, bytes):
        raise ValueError('Expected a prepared UTF-8 JSON byte body')
    return body


def check_protected(stage):
    if file_hash(ROOT / stage['baseline_manifest']) != stage['baseline_manifest_sha256']:
        raise ValueError('Predecessor protection manifest changed')
    return prior.check_protected(stage)


def change_order_only(item):
    updated = copy.deepcopy(item)
    schema = updated['payload']['format']
    for branch in schema['anyOf']:
        properties = branch['properties']
        if list(properties) != ['answer', 'citations', 'abstain']:
            raise ValueError('Unexpected v1 property order')
        branch['properties'] = {name: properties[name] for name in KEY_ORDER}
    if updated['payload'] != item['payload']:
        raise ValueError('Schema values or a non-format request field changed')
    for before, after in zip(item['payload']['format']['anyOf'], schema['anyOf']):
        if before['required'] != after['required']:
            raise ValueError('The required array must remain unchanged')
    old_wire = payload_wire_bytes(item['payload'])
    new_wire = payload_wire_bytes(updated['payload'])
    if old_wire == new_wire:
        raise ValueError('The intended wire-order intervention is absent')
    updated['v1_request_id'] = item['request_id']
    updated['v1_reconstructed_wire_payload_sha256'] = byte_hash(old_wire)
    updated['wire_payload_sha256'] = byte_hash(new_wire)
    updated['payload_sha256'] = digest(updated['payload'])
    if updated['payload_sha256'] != item['payload_sha256']:
        raise ValueError('Expected identical canonical payload values')
    return updated


def ordered_request_id(payload, fingerprint, model_fingerprint):
    return digest({'payload_sha256': digest(payload),
                   'wire_payload_sha256': byte_hash(payload_wire_bytes(payload)),
                   'code_fingerprint': fingerprint, 'model_fingerprint': model_fingerprint})


def build_plan():
    stage = read_json(CONFIG_PATH)
    integrity = check_protected(stage)
    if (stage['only_payload_change'] != 'format.properties_order'
            or stage['output_key_order'] != KEY_ORDER
            or stage['minimum_available_ram_cold_gib'] != 6.5
            or stage['automatic_repair_calls'] != 0
            or stage['require_smoke_valid_empty_abstention'] is not True
            or stage['stop_on_contract_failure'] is not True
            or stage['stop_on_output_order_failure'] is not True):
        raise ValueError('Unregistered v2 intervention or safety policy')
    sample, baseline, old_document = prior.build_plan()
    old_directory = result_directory(old_document)
    if file_hash(old_directory / 'request_plan.json') != stage['expected_v1_plan_sha256']:
        raise ValueError('Frozen v1 request plan changed')
    if ordered_document(read_json(old_directory / 'request_plan.json')) != ordered_document(old_document):
        raise ValueError('Reconstructed v1 differs from its frozen plan, including key order')
    old_completed = prior.verify_completed(old_document)
    if (len(old_completed) != 72
            or prior.pending_or_failed_attempts(old_document, old_completed)
            or read_json(old_directory / 'run_status.json')['status'] != 'completed'):
        raise ValueError('A complete, unambiguous v1 is required')
    if old_document['generation_config']['minimum_available_ram_gib'] != 1.5:
        raise ValueError('Original running RAM floor changed')
    first = old_document['sample_keys'][0]
    refusal_key = next(p['key'] for p in old_document['requests']
                       if baseline[(p['key'], p['condition'])]['parsed']['abstain'])
    expected_smoke = list(dict.fromkeys([first, refusal_key]))
    if stage['smoke_keys'] != expected_smoke or len(expected_smoke) != 2:
        raise ValueError('Predeclared smoke selection changed')
    code_hashes = {name: file_hash(ROOT / 'scripts' / name) for name in GENERATION_FILES}
    fingerprint = digest({'generation_files': code_hashes,
                          'stage_config_sha256': file_hash(CONFIG_PATH)})
    plan = []
    for item in old_document['requests']:
        updated = change_order_only(item)
        updated['request_id'] = ordered_request_id(
            updated['payload'], fingerprint, old_document['expected_model_fingerprint'])
        plan.append(updated)
    if len(plan) != 72 or len({p['request_id'] for p in plan}) != 72:
        raise ValueError('Unexpected or duplicate planned requests')
    document = {
        'experiment_id': stage['experiment_id'], 'scope': stage['scope'],
        'stage_config': stage, 'generation_config': copy.deepcopy(old_document['generation_config']),
        'code_hashes': code_hashes, 'code_fingerprint': fingerprint,
        'expected_model_fingerprint': old_document['expected_model_fingerprint'],
        'sample_sha256': old_document['sample_sha256'], 'sample_keys': old_document['sample_keys'],
        'baseline_integrity': integrity, 'planned_requests': 72,
        'only_payload_change': stage['only_payload_change'], 'requests': plan,
        'smoke_request_ids': [p['request_id'] for p in plan if p['key'] in expected_smoke],
        'v1_code_fingerprint': old_document['code_fingerprint'],
        'v1_plan_sha256': file_hash(old_directory / 'request_plan.json'),
        'test_evaluations': 0}
    if len(document['smoke_request_ids']) != 6:
        raise ValueError('Expected exactly six predeclared smoke requests')
    v1 = {(r['key'], r['condition']): r for r in old_completed.values()}
    return sample, baseline, v1, document


def output_order(text):
    def unique_object(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError('Duplicate JSON key')
            value[key] = item
        return value

    try:
        value = json.loads(text, object_pairs_hook=unique_object,
                           parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
        observed = list(value) if isinstance(value, dict) else []
    except (ValueError, TypeError):
        observed = []
    return {'expected': KEY_ORDER, 'observed': observed, 'matches': observed == KEY_ORDER}


def verify_completed(document):
    verified = prior.verify_completed(document)
    plan = {p['request_id']: p for p in document['requests']}
    directory = result_directory(document)
    for rid, row in verified.items():
        item = plan[rid]
        wire_file = directory / 'requests' / (rid + '.json')
        actual_wire = wire_file.read_bytes()
        if (actual_wire != payload_wire_bytes(item['payload'])
                or byte_hash(actual_wire) != item['wire_payload_sha256']
                or row.get('wire_payload_sha256') != item['wire_payload_sha256']
                or row.get('v1_request_id') != item['v1_request_id']):
            raise ValueError('Prepared request wire order or v1 identity changed')
        if ordered_request_id(item['payload'], document['code_fingerprint'],
                              document['expected_model_fingerprint']) != rid:
            raise ValueError('Order-sensitive request identity mismatch')
        if row.get('output_order') != output_order(row['raw_response']):
            raise ValueError('Stored output key-order diagnostic changed')
    return verified


def attempt_diagnostics(document, completed):
    """Audit durable receipts and partial artifacts, without inferring server delivery.

    A started receipt is written before sending. An interrupted preparation/send
    can therefore have no complete output; neither case permits an implicit retry.
    """
    directory = result_directory(document)
    ledger = directory / 'attempts.jsonl'
    rows = read_records(ledger) if ledger.exists() else []
    plan = {p['request_id']: p for p in document['requests']}
    prior.pending_or_failed_attempts(document, completed)
    started, finished = set(), set()
    for row in rows:
        rid = row['request_id']
        if row['event'] == 'started':
            if any(row.get(field) != plan[rid][field]
                   for field in ['payload_sha256', 'wire_payload_sha256']):
                raise ValueError('Attempt receipt payload identity changed')
            started.add(rid)
        elif row['event'] == 'completed':
            if rid not in started or rid in finished or rid not in completed:
                raise ValueError('Unpaired or duplicate completion receipt')
            record = completed[rid]
            if (row.get('raw_sha256') != record['raw_sha256']
                    or row.get('contract_valid') != record['contract_validation']['contract_valid']
                    or row.get('output_order_matches') != record['output_order']['matches']):
                raise ValueError('Completion receipt and verified output disagree')
            finished.add(rid)
        else:
            raise ValueError('Unknown event in attempt ledger')
    artifact_ids = set()
    for subdirectory, suffixes in [('requests', ['.json']), ('raw', ['.events.jsonl', '.json'])]:
        for path in (directory / subdirectory).glob('*'):
            if not path.is_file():
                continue
            suffix = next((s for s in suffixes if path.name.endswith(s)), None)
            rid = path.name[:-len(suffix)] if suffix else None
            if rid not in plan:
                raise ValueError('Unrecognized request artifact: ' + str(path))
            artifact_ids.add(rid)
    unresolved = (started | artifact_ids | set(completed)) - (set(completed) & finished)
    return {
        'started_generation_attempts': len(started),
        'completed_attempt_receipts': len(finished),
        'verified_completed_responses': len(completed),
        'artifact_request_ids': sorted(artifact_ids),
        'unjournaled_artifact_request_ids': sorted(artifact_ids - started),
        'unresolved_request_ids': sorted(unresolved),
        'zero_generation_attempts_confirmed': not (started or artifact_ids or completed),
        'delivery_note': 'A started receipt does not prove the server received or completed the request.'}


def pending_or_failed_attempts(document, completed):
    return attempt_diagnostics(document, completed)['unresolved_request_ids']


def smoke_coverage(document, completed):
    ids = document['smoke_request_ids']
    rows = [completed[rid] for rid in ids if rid in completed]
    all_present = len(rows) == len(ids)
    all_valid = all(r['contract_validation']['contract_valid'] and
                    r['output_order']['matches'] for r in rows)
    empty_refusals = sum(r['contract_validation']['contract_valid'] and
                         r['output_order']['matches'] and
                         r['parsed']['abstain'] and r['parsed']['answer'] == '' and
                         r['parsed']['citations'] == [] for r in rows)
    return {'planned': len(ids), 'completed': len(rows),
            'all_present': all_present,
            'all_observed_contracts_and_orders_valid': all_valid if rows else None,
            'observed_valid_empty_abstentions': empty_refusals,
            'ready_to_expand': all_present and all_valid and empty_refusals > 0,
            'semantic_correctness_verified': False}
