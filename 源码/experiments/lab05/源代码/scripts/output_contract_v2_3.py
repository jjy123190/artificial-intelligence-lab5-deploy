"""Auditable continuation: reuse 17 frozen rows, cold-generate 55 with per-row unload."""
import copy
import math
from common import ROOT, digest, file_hash, read_json, read_records
import output_contract_v2_2 as prior
from output_contract_v2 import ordered_request_id

CONFIG_PATH = ROOT / 'configs/output_contract_v2_3.json'
GENERATION_FILES = prior.GENERATION_FILES + ['output_contract_v2_3.py', 'serial_scheduler_v2_3.py', 'run_output_contract_v2_3.py']
KEY_ORDER, HUMAN_FIELDS = prior.KEY_ORDER, prior.HUMAN_FIELDS
check_protected, ordered_document = prior.check_protected, prior.ordered_document
payload_wire_bytes, byte_hash = prior.payload_wire_bytes, prior.byte_hash
validate_contract, output_order = prior.validate_contract, prior.output_order
memory_gate, result_directory = prior.memory_gate, prior.result_directory
smoke_coverage, reference_snapshot = prior.smoke_coverage, prior.reference_snapshot
journaled_preflight = prior.journaled_preflight


def validate_stage(stage, previous):
    allowed = {'experiment_id', 'baseline_manifest', 'baseline_manifest_sha256', 'results_dir', 'logs_dir',
               'expected_v2_2_plan_sha256', 'expected_v2_2_code_fingerprint', 'inherited_request_ids',
               'only_change_from_v2_2', 'execution_policy', 'notes'}
    old = previous['stage_config']
    for key in set(stage) | set(old):
        if key not in allowed and stage.get(key) != old.get(key):
            raise ValueError('Unregistered non-scheduler change: ' + key)
    policy = stage['execution_policy']
    if (stage['only_change_from_v2_2'] != 'save_then_unload_between_requests_no_generation_payload_changes'
            or policy['id'] != 'save_then_unload_each_request_v1'
            or policy['unload_endpoint'] != '/api/generate'
            or policy['unload_payload'] != {'model': previous['generation_config']['model'], 'keep_alive': 0}
            or policy['admission_stable_samples'] != 3
            or policy['poll_interval_s'] != 1.0
            or policy['admission_timeout_s'] != 90.0
            or policy['unload_request_timeout_s'] != 45.0
            or policy['unload_confirmation_timeout_s'] != 30.0
            or policy['after_runtime_floor_crossing'] != 'save_then_unload_then_stop_no_next_generation'
            or any(policy[k] is not False for k in ['implicit_retries', 'user_programs_terminated', 'generation_payloads_changed'])):
        raise ValueError('Unregistered serial-unload policy')


def inherited_document(document):
    path = ROOT / 'results/output_contract_v2_2/request_plan.json'
    stage = document['stage_config']
    if file_hash(path) != stage['expected_v2_2_plan_sha256']:
        raise ValueError('Frozen v2.2 plan changed')
    old = read_json(path)
    if old['code_fingerprint'] != stage['expected_v2_2_code_fingerprint']:
        raise ValueError('Frozen v2.2 code identity changed')
    return old


def inherited_completed(document):
    old = inherited_document(document)
    verified = prior.verify_completed(old)
    if set(verified) != set(document['stage_config']['inherited_request_ids']):
        raise ValueError('Frozen inherited result set changed')
    if prior.pending_or_failed_attempts(old, verified):
        raise ValueError('Inherited attempts are not closed')
    return verified


def build_plan():
    stage = read_json(CONFIG_PATH)
    integrity = check_protected(stage)
    sample, baseline, v1, old = prior.build_plan()
    stored = inherited_document({'stage_config': stage})
    if ordered_document(old) != ordered_document(stored):
        raise ValueError('Reconstructed predecessor differs from its sealed plan')
    validate_stage(stage, old)
    inherited = inherited_completed({'stage_config': stage})
    expected_ids = [p['request_id'] for p in old['requests'] if p['request_id'] in inherited]
    if stage['inherited_request_ids'] != expected_ids or len(expected_ids) != 17:
        raise ValueError('This handoff must reuse exactly the 17 saved predecessor responses')
    if not smoke_coverage(old, inherited)['ready_to_expand']:
        raise ValueError('The six original smoke requests have not passed')
    hashes = {name: file_hash(ROOT / 'scripts' / name) for name in GENERATION_FILES}
    fingerprint = digest({'generation_files': hashes, 'stage_config_sha256': file_hash(CONFIG_PATH)})
    plan = []
    for item in old['requests']:
        updated = copy.deepcopy(item)
        updated['v2_2_request_id'] = item['request_id']
        inherited_row = item['request_id'] in inherited
        updated['record_source'] = 'inherited_v2_2' if inherited_row else 'serial_v2_3'
        if not inherited_row:
            updated['request_id'] = ordered_request_id(updated['payload'], fingerprint, old['expected_model_fingerprint'])
        if payload_wire_bytes(updated['payload']) != payload_wire_bytes(item['payload']):
            raise ValueError('Scheduler changed generation payload bytes')
        plan.append(updated)
    document = copy.deepcopy(old)
    document.update({'experiment_id': stage['experiment_id'], 'stage_config': stage,
        'code_hashes': hashes, 'code_fingerprint': fingerprint, 'baseline_integrity': integrity,
        'execution_policy': stage['execution_policy'], 'requests': plan,
        'inherited_responses': 17, 'planned_new_generations': 55,
        'v2_2_plan_sha256': stage['expected_v2_2_plan_sha256'],
        'v2_2_code_fingerprint': old['code_fingerprint'], 'v2_2_wire_bodies_identical_count': len(plan),
        'smoke_request_ids': [p['request_id'] for p in plan if p['key'] in stage['smoke_keys']]})
    if len(plan) != 72 or len({p['request_id'] for p in plan}) != 72:
        raise ValueError('Invalid combined request plan')
    return sample, baseline, v1, document


def local_document(document):
    result = dict(document)
    result['requests'] = [p for p in document['requests'] if p['record_source'] == 'serial_v2_3']
    return result


def artifact_path(document, relative, rid, invocation, kind):
    path = (ROOT / relative).resolve()
    folder = (result_directory(document) / 'scheduler').resolve()
    if path.parent != folder or path.name != rid + '.' + invocation + '.' + kind + '.json':
        raise ValueError('Scheduler artifact path is outside its request/invocation')
    return path


def verify_admission(document, rid, row):
    path = artifact_path(document, row['admission_artifact'], rid, row['invocation_id'], 'admission')
    if file_hash(path) != row['admission_sha256']:
        raise ValueError('Admission evidence digest changed')
    evidence = read_json(path)
    count = document['execution_policy']['admission_stable_samples']
    samples = evidence['observations']
    if (evidence['request_id'] != rid or evidence['invocation_id'] != row['invocation_id']
            or evidence['status'] != 'ready' or len(samples) < count
            or evidence['execution_policy_id'] != document['execution_policy']['id']):
        raise ValueError('Invalid admission evidence')
    for point in samples[-count:]:
        recomputed = memory_gate(point['available_ram_gib'], point['allocation']['models'], document)
        if point['gate'] != recomputed or not recomputed['ok'] or recomputed['model_loaded']:
            raise ValueError('Admission lacks consecutive unloaded cold-ready samples')
    if (row['resource_gate_before'] != samples[-1]['gate']
            or row['model_allocation_before'] != samples[-1]['allocation']):
        raise ValueError('Admission snapshot differs from generation record')


def verify_completed(document):
    inherited = inherited_completed(document)
    local = prior.verify_completed(local_document(document))
    plan = {p['request_id']: p for p in document['requests']}
    for rid, row in local.items():
        if (row.get('v2_2_request_id') != plan[rid]['v2_2_request_id']
                or row.get('execution_policy_id') != document['execution_policy']['id']
                or row.get('record_source') != 'serial_v2_3'):
            raise ValueError('New result provenance or execution policy changed')
        verify_admission(document, rid, row)
        available = row['resource_summary']['min_system_ram_available']
        if not isinstance(available, (int, float)) or not math.isfinite(available):
            raise ValueError('Missing finite runtime memory evidence')
        crossed = available < document['generation_config']['minimum_available_ram_gib'] * 1024**3
        if ('sampled_ram_below_safety_floor' in row['runtime_flags']) != crossed:
            raise ValueError('Runtime memory warning was lost or invented')
    if set(inherited) & set(local):
        raise ValueError('Inherited response was regenerated or relabelled')
    return {**inherited, **local}


def cleanup_diagnostics(document, local_completed):
    directory = result_directory(document)
    ledger = directory / 'controls.jsonl'
    rows = read_records(ledger) if ledger.exists() else []
    plan = {p['request_id']: p for p in local_document(document)['requests']}
    started, finished, released = {}, {}, set()
    send_attempts = 0
    for row in rows:
        rid, event = row['request_id'], row['event']
        if rid not in plan:
            raise ValueError('Foreign unload control request')
        if event == 'started':
            if rid in started:
                raise ValueError('Duplicate unload attempt; no silent retries')
            if row['payload'] != document['execution_policy']['unload_payload'] or row['generation_calls'] != 0:
                raise ValueError('Unload control may not generate text or change model')
            started[rid] = row
        elif event == 'finished':
            if rid not in started or rid in finished:
                raise ValueError('Unpaired or duplicate unload completion')
            original = started[rid]
            if row['invocation_id'] != original['invocation_id']:
                raise ValueError('Unload invocation linkage changed')
            path = artifact_path(document, row['artifact'], rid, row['invocation_id'], 'unload')
            if file_hash(path) != row['sha256']:
                raise ValueError('Unload evidence digest changed')
            evidence = read_json(path)
            if (evidence['request_id'] != rid or evidence['invocation_id'] != row['invocation_id']
                    or evidence['payload'] != original['payload'] or evidence['generation_calls'] != 0
                    or evidence['released'] != row['released']
                    or evidence['unload_send_attempts'] not in (0, 1)):
                raise ValueError('Unload receipt and evidence disagree')
            send_attempts += evidence['unload_send_attempts']
            if evidence['released']:
                if evidence['after']['allocation']['models']:
                    raise ValueError('Unload did not confirm an empty allocation')
                if evidence['unload_send_attempts']:
                    reply = evidence['response_json']
                    if (reply.get('done') is not True or reply.get('done_reason') != 'unload'
                            or reply.get('response', '') != '' or reply.get('eval_count', 0) != 0
                            or reply.get('model') != document['generation_config']['model']):
                        raise ValueError('Unload response is not unload-only confirmation')
                elif evidence['before']['allocation']['models']:
                    raise ValueError('Missing unload send for a loaded model')
                released.add(rid)
            finished[rid] = row
        else:
            raise ValueError('Unknown unload control event')
    pending = sorted(set(started) - set(finished))
    failed = sorted(set(finished) - released)
    missing = sorted(set(local_completed) - released)
    return {'started_unload_controls': len(started), 'finished_unload_controls': len(finished),
        'unload_send_attempts': send_attempts, 'confirmed_unloads': len(released),
        'unresolved_control_request_ids': pending, 'failed_unload_request_ids': failed,
        'completed_without_confirmed_unload': missing,
        'cleanup_blockers': sorted(set(pending) | set(failed) | set(missing)),
        'unload_calls_are_generation_calls': False}


def attempt_diagnostics(document, completed):
    inherited_ids = set(document['stage_config']['inherited_request_ids'])
    local = {rid: row for rid, row in completed.items() if rid not in inherited_ids}
    result = prior.attempt_diagnostics(local_document(document), local)
    result.update({'inherited_verified_responses': len(set(completed) & inherited_ids),
                   'cumulative_verified_responses': len(completed), 'local_verified_responses': len(local),
                   'cleanup': cleanup_diagnostics(document, local),
                   'counts_note': 'Generation attempts and cleanup counts are local only; inherited records keep their original receipts.'})
    return result


def pending_or_failed_attempts(document, completed):
    return attempt_diagnostics(document, completed)['unresolved_request_ids']
