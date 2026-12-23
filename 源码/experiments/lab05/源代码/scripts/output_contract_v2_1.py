# v2.1 maintenance identity/audit fix; generation bodies are unchanged from v2.
import copy
from pathlib import Path
from common import ROOT, digest, file_hash, read_json
import output_contract_v2 as v2
from model_identity_v2_1 import POLICY, raw_fingerprint, stable_fingerprint, audit_identity, fetch_and_journal

CONFIG_PATH = ROOT / 'configs/output_contract_v2_1.json'
GENERATION_FILES = v2.GENERATION_FILES + ['model_identity_v2_1.py', 'output_contract_v2_1.py', 'run_output_contract_v2_1.py']
KEY_ORDER = v2.KEY_ORDER
HUMAN_FIELDS = v2.HUMAN_FIELDS
check_protected = v2.check_protected
ordered_document = v2.ordered_document
payload_wire_bytes = v2.payload_wire_bytes
byte_hash = v2.byte_hash
validate_contract = v2.validate_contract
output_order = v2.output_order
memory_gate = v2.memory_gate
result_directory = v2.result_directory
attempt_diagnostics = v2.attempt_diagnostics
pending_or_failed_attempts = v2.pending_or_failed_attempts
smoke_coverage = v2.smoke_coverage


def reference_snapshot(document):
    stage = document['stage_config']
    path = ROOT / stage['identity_reference']
    if file_hash(path) != stage['identity_reference_sha256']:
        raise ValueError('Frozen identity reference changed')
    reference = read_json(path)
    if raw_fingerprint(reference) != document['frozen_raw_model_fingerprint']:
        raise ValueError('Historical raw model identity changed')
    return reference


def build_plan():
    stage = read_json(CONFIG_PATH)
    integrity = check_protected(stage)
    sample, baseline, v1, previous = v2.build_plan()
    old_dir = result_directory(previous)
    if (file_hash(old_dir / 'request_plan.json') != stage['expected_v2_plan_sha256']
            or previous['code_fingerprint'] != stage['expected_v2_code_fingerprint']
            or ordered_document(read_json(old_dir / 'request_plan.json')) != ordered_document(previous)):
        raise ValueError('Frozen v2 plan changed')
    old_completed = v2.verify_completed(previous)
    if old_completed or not v2.attempt_diagnostics(previous, old_completed)['zero_generation_attempts_confirmed']:
        raise ValueError('This maintenance handoff requires the frozen zero-generation v2')
    for key in ['only_payload_change','output_key_order','smoke_keys','smoke_selection',
                'require_smoke_valid_empty_abstention','minimum_available_ram_cold_gib',
                'automatic_repair_calls','stop_on_contract_failure','stop_on_output_order_failure']:
        if stage[key] != previous['stage_config'][key]:
            raise ValueError('Changed v2 payload or safety policy: ' + key)
    if stage['identity_policy'] != POLICY or stage['only_change_from_v2'] != 'metadata_identity_and_audit_only':
        raise ValueError('Unregistered identity maintenance policy')
    document = {'experiment_id':stage['experiment_id'], 'scope':stage['scope'], 'stage_config':stage,
                'generation_config':copy.deepcopy(previous['generation_config']),
                'frozen_raw_model_fingerprint':copy.deepcopy(previous['expected_model_fingerprint'])}
    expected = stable_fingerprint(reference_snapshot(document))
    hashes = {name:file_hash(ROOT / 'scripts' / name) for name in GENERATION_FILES}
    fingerprint = digest({'generation_files':hashes, 'stage_config_sha256':file_hash(CONFIG_PATH)})
    plan = []
    for item in previous['requests']:
        updated = copy.deepcopy(item)
        updated['v2_request_id'] = item['request_id']
        updated['request_id'] = v2.ordered_request_id(updated['payload'], fingerprint, expected)
        if (payload_wire_bytes(updated['payload']) != payload_wire_bytes(item['payload'])
                or updated['wire_payload_sha256'] != item['wire_payload_sha256']):
            raise ValueError('Maintenance version changed generation bytes')
        plan.append(updated)
    document.update({'code_hashes':hashes, 'code_fingerprint':fingerprint,
        'expected_model_fingerprint':expected, 'sample_sha256':previous['sample_sha256'],
        'sample_keys':previous['sample_keys'], 'baseline_integrity':integrity,
        'planned_requests':72, 'only_payload_change':previous['only_payload_change'],
        'only_change_from_v2':stage['only_change_from_v2'], 'requests':plan,
        'v1_code_fingerprint':previous['v1_code_fingerprint'], 'v1_plan_sha256':previous['v1_plan_sha256'],
        'v2_code_fingerprint':previous['code_fingerprint'], 'v2_plan_sha256':stage['expected_v2_plan_sha256'],
        'v2_wire_bodies_identical_count':len(plan),
        'smoke_request_ids':[p['request_id'] for p in plan if p['key'] in stage['smoke_keys']],
        'test_evaluations':0})
    if len(plan) != 72 or len({p['request_id'] for p in plan}) != 72 or len(document['smoke_request_ids']) != 6:
        raise ValueError('Unexpected maintenance plan size')
    return sample, baseline, v1, document


def journaled_preflight(session, base, document, invocation):
    artifact = Path(document['stage_config']['logs_dir']) / ('preflight_' + invocation + '.json')
    target = ROOT / artifact
    snapshot = fetch_and_journal(session, base, document['generation_config'], reference_snapshot(document),
                                 document['expected_model_fingerprint'], target)
    return {'fingerprint':snapshot['identity_validation']['live_stable_fingerprint'],
            'raw_fingerprint':snapshot['raw_preflight']['fingerprint'],
            'identity_validation':snapshot['identity_validation'],
            'preflight_artifact':str(artifact), 'preflight_sha256':file_hash(target)}


def verify_completed(document):
    verified = v2.verify_completed(document)
    plan = {item['request_id']:item for item in document['requests']}
    reference = reference_snapshot(document)
    checked = {}
    logs = (ROOT / document['stage_config']['logs_dir']).resolve()
    for rid, row in verified.items():
        if row.get('v2_request_id') != plan[rid]['v2_request_id']:
            raise ValueError('Frozen v2 request linkage changed')
        path = (ROOT / row['preflight_artifact']).resolve()
        if not path.is_relative_to(logs) or path.name != 'preflight_' + row['invocation_id'] + '.json':
            raise ValueError('Preflight evidence path is outside the invocation logs')
        if path not in checked:
            if file_hash(path) != row['preflight_sha256']:
                raise ValueError('Preflight evidence digest changed')
            snapshot = read_json(path)
            if snapshot['status'] != 'accepted' or snapshot['generation_calls'] != 0:
                raise ValueError('Unaccepted metadata preflight evidence')
            audit = audit_identity(snapshot['raw_preflight'], reference, document['expected_model_fingerprint'])
            if not audit['accepted'] or audit != snapshot['identity_validation']:
                raise ValueError('Saved metadata audit cannot be reproduced')
            checked[path] = (file_hash(path), audit, snapshot['raw_preflight']['fingerprint'])
        expected_hash, audit, raw = checked[path]
        if (row['preflight_sha256'] != expected_hash or row['identity_validation'] != audit
                or row['raw_model_fingerprint'] != raw):
            raise ValueError('Generation metadata evidence differs from accepted preflight')
    return verified
