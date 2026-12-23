# Explicit user-authorized resource-policy variant; no payload or result rewriting.
import copy
from common import ROOT, digest, file_hash, read_json
import output_contract_v2_1 as prior
from output_contract_v2 import ordered_request_id

CONFIG_PATH = ROOT / 'configs/output_contract_v2_2.json'
GENERATION_FILES = prior.GENERATION_FILES + ['output_contract_v2_2.py', 'run_output_contract_v2_2.py']
KEY_ORDER = prior.KEY_ORDER
HUMAN_FIELDS = prior.HUMAN_FIELDS
check_protected = prior.check_protected
ordered_document = prior.ordered_document
payload_wire_bytes = prior.payload_wire_bytes
byte_hash = prior.byte_hash
validate_contract = prior.validate_contract
output_order = prior.output_order
memory_gate = prior.memory_gate
result_directory = prior.result_directory
attempt_diagnostics = prior.attempt_diagnostics
pending_or_failed_attempts = prior.pending_or_failed_attempts
smoke_coverage = prior.smoke_coverage
reference_snapshot = prior.reference_snapshot
journaled_preflight = prior.journaled_preflight


def validate_resource_stage(stage, previous):
    allowed = {'experiment_id', 'baseline_manifest', 'baseline_manifest_sha256',
               'results_dir', 'logs_dir', 'minimum_available_ram_cold_gib',
               'expected_v2_1_plan_sha256', 'expected_v2_1_code_fingerprint',
               'only_change_from_v2', 'only_change_from_v2_1', 'resource_policy', 'notes'}
    old_stage = previous['stage_config']
    for key in set(stage) | set(old_stage):
        if key not in allowed and stage.get(key) != old_stage.get(key):
            raise ValueError('Unregistered change outside the resource policy: ' + key)
    policy = stage['resource_policy']
    if (stage['only_change_from_v2_1'] != 'cold_load_ram_gate_only'
            or stage['minimum_available_ram_cold_gib'] != 5.5
            or old_stage['minimum_available_ram_cold_gib'] != 6.5
            or previous['generation_config']['minimum_available_ram_gib'] != 1.5
            or policy['id'] != 'user_authorized_cold_5_5_runtime_1_5_v1'
            or policy['previous_cold_gate_gib'] != 6.5
            or policy['cold_gate_gib'] != 5.5 or policy['runtime_floor_gib'] != 1.5
            or policy['model_parameters_changed'] is not False
            or policy['user_programs_terminated'] is not False
            or policy['implicit_retries'] is not False):
        raise ValueError('Resource policy is outside the registered 5.5/1.5 GiB trial')


def build_plan():
    stage = read_json(CONFIG_PATH)
    integrity = check_protected(stage)
    sample, baseline, v1, previous = prior.build_plan()
    old_dir = result_directory(previous)
    if (file_hash(old_dir / 'request_plan.json') != stage['expected_v2_1_plan_sha256']
            or previous['code_fingerprint'] != stage['expected_v2_1_code_fingerprint']
            or ordered_document(read_json(old_dir / 'request_plan.json')) != ordered_document(previous)):
        raise ValueError('Frozen v2.1 plan changed')
    old_completed = prior.verify_completed(previous)
    if old_completed or not attempt_diagnostics(previous, old_completed)['zero_generation_attempts_confirmed']:
        raise ValueError('Resource-policy handoff requires frozen zero-generation v2.1')
    validate_resource_stage(stage, previous)
    document = copy.deepcopy(previous)
    hashes = {name: file_hash(ROOT / 'scripts' / name) for name in GENERATION_FILES}
    fingerprint = digest({'generation_files': hashes, 'stage_config_sha256': file_hash(CONFIG_PATH)})
    plan = []
    for item in previous['requests']:
        updated = copy.deepcopy(item)
        updated['v2_1_request_id'] = item['request_id']
        updated['request_id'] = ordered_request_id(updated['payload'], fingerprint, previous['expected_model_fingerprint'])
        if (payload_wire_bytes(updated['payload']) != payload_wire_bytes(item['payload'])
                or updated['wire_payload_sha256'] != item['wire_payload_sha256']):
            raise ValueError('Resource policy changed generation bytes')
        plan.append(updated)
    document.update({'experiment_id': stage['experiment_id'], 'scope': stage['scope'],
        'stage_config': stage, 'baseline_integrity': integrity, 'resource_policy': stage['resource_policy'],
        'code_hashes': hashes, 'code_fingerprint': fingerprint, 'requests': plan,
        'only_change_from_v2': stage['only_change_from_v2'],
        'only_change_from_v2_1': stage['only_change_from_v2_1'],
        'v2_1_code_fingerprint': previous['code_fingerprint'],
        'v2_1_plan_sha256': stage['expected_v2_1_plan_sha256'],
        'v2_1_wire_bodies_identical_count': len(plan),
        'smoke_request_ids': [p['request_id'] for p in plan if p['key'] in stage['smoke_keys']]})
    if len(plan) != 72 or len({p['request_id'] for p in plan}) != 72 or len(document['smoke_request_ids']) != 6:
        raise ValueError('Unexpected resource-policy plan size')
    return sample, baseline, v1, document


def verify_completed(document):
    verified = prior.verify_completed(document)
    plan = {item['request_id']: item for item in document['requests']}
    for rid, row in verified.items():
        if row.get('v2_1_request_id') != plan[rid]['v2_1_request_id']:
            raise ValueError('Frozen v2.1 request linkage changed')
        if row.get('resource_policy') != document['resource_policy']:
            raise ValueError('Generation resource policy evidence changed')
        gate = row.get('resource_gate_before', {})
        required = 1.5 if gate.get('model_loaded') else 5.5
        if (gate.get('required_available_ram_gib') != required
                or gate.get('cold_load_gate_gib') != 5.5 or gate.get('per_request_safety_floor_gib') != 1.5
                or not gate.get('ok') or gate.get('available_ram_gib', 0) < gate.get('required_available_ram_gib', 100)):
            raise ValueError('Generation admission gate evidence is inconsistent')
    return verified
