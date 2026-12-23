"""Bounded local scheduling: no process killing, swapping policy, or generation retries."""
import math
import time
import psutil
from common import ROOT, file_hash
from output_contract_v2_3 import memory_gate, result_directory
from run_output_contract_v1 import now, exclusive_json, append_record


def reference(path):
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def allocation_snapshot(session, base):
    response = session.get(base + '/api/ps', timeout=5, allow_redirects=False)
    try:
        if not 200 <= response.status_code < 300:
            raise ValueError('Allocation HTTP error or redirect')
        value = response.json()
    finally:
        response.close()
    if not isinstance(value, dict) or not isinstance(value.get('models'), list):
        raise ValueError('Invalid allocation response')
    if any(not isinstance(model, dict) for model in value['models']):
        raise ValueError('Invalid loaded-model metadata')
    available = psutil.virtual_memory().available / 1024**3
    if not math.isfinite(available) or available < 0:
        raise ValueError('Invalid available-memory observation')
    return {'at': now(), 'allocation': value, 'available_ram_gib': available}


def wait_for_admission(session, base, document, invocation, rid, assert_owned):
    policy = document['execution_policy']
    record = {'request_id': rid, 'invocation_id': invocation, 'at': now(),
              'execution_policy_id': policy['id'], 'observations': [], 'status': 'blocked_memory',
              'generation_calls': 0}
    path = result_directory(document) / 'scheduler' / (rid + '.' + invocation + '.admission.json')
    consecutive = 0
    start = time.monotonic()
    maximum = int(policy['admission_timeout_s'] / policy['poll_interval_s']) + 1
    try:
        for index in range(maximum):
            assert_owned()
            point = allocation_snapshot(session, base)
            point['gate'] = memory_gate(point['available_ram_gib'], point['allocation']['models'], document)
            record['observations'].append(point)
            gate = point['gate']
            if gate['reason'] == 'another_model_loaded':
                record['status'] = 'blocked_other_model'
                break
            if gate.get('model_loaded'):
                record['status'] = 'blocked_resident_model'
                break
            consecutive = consecutive + 1 if gate['ok'] else 0
            if consecutive >= policy['admission_stable_samples']:
                record['status'] = 'ready'
                break
            if time.monotonic() - start >= policy['admission_timeout_s'] or index + 1 == maximum:
                break
            time.sleep(policy['poll_interval_s'])
    except Exception as exc:
        record.update({'status': 'blocked_admission_error', 'error': str(exc), 'error_type': type(exc).__name__})
    record.update({'finished_at': now(), 'elapsed_s': time.monotonic() - start,
                   'consecutive_ready_samples': consecutive})
    exclusive_json(path, record)
    return {**record, 'artifact': reference(path), 'sha256': file_hash(path)}


def unload_model(session, base, document, invocation, rid, assert_owned, reason):
    """One unload-only send at most; persist failures and never retry implicitly."""
    policy = document['execution_policy']
    directory = result_directory(document)
    path = directory / 'scheduler' / (rid + '.' + invocation + '.unload.json')
    payload = dict(policy['unload_payload'])
    evidence = {'request_id': rid, 'invocation_id': invocation, 'at': now(), 'reason': reason,
                'execution_policy_id': policy['id'], 'payload': payload,
                'generation_calls': 0, 'unload_send_attempts': 0, 'released': False,
                'before': None, 'after': None, 'response_json': None, 'observations': []}
    append_record(directory / 'controls.jsonl', {'event': 'started', 'request_id': rid,
        'invocation_id': invocation, 'at': now(), 'payload': payload, 'generation_calls': 0})
    start = time.monotonic()
    try:
        assert_owned()
        evidence['before'] = allocation_snapshot(session, base)
        models = evidence['before']['allocation']['models']
        name = document['generation_config']['model']
        digest = document['generation_config']['expected_model_manifest_sha256']
        if any(m.get('name', m.get('model')) != name for m in models):
            raise ValueError('Another model is resident; no control sent to any model')
        if any(m.get('digest') != digest for m in models):
            raise ValueError('Resident target model digest differs; do not unload an unverified model')
        if not models:
            evidence.update({'released': True, 'after': evidence['before'], 'outcome': 'already_unloaded'})
        else:
            assert_owned()
            evidence['unload_send_attempts'] = 1
            response = session.post(base + policy['unload_endpoint'], json=payload,
                                    timeout=(5, policy['unload_request_timeout_s']), allow_redirects=False)
            try:
                evidence['http_status'] = response.status_code
                evidence['response_text'] = response.text
                if not 200 <= response.status_code < 300:
                    raise ValueError('Unload HTTP error or redirect')
                reply = response.json()
                evidence['response_json'] = reply
            finally:
                response.close()
            if (reply.get('model') != name or reply.get('done') is not True
                    or reply.get('done_reason') != 'unload' or reply.get('response', '') != ''
                    or reply.get('eval_count', 0) != 0):
                raise ValueError('Expected unload-only response; no next generation')
            deadline = time.monotonic() + policy['unload_confirmation_timeout_s']
            maximum = int(policy['unload_confirmation_timeout_s'] / policy['poll_interval_s']) + 1
            for index in range(maximum):
                assert_owned()
                point = allocation_snapshot(session, base)
                evidence['observations'].append(point)
                evidence['after'] = point
                if not point['allocation']['models']:
                    evidence.update({'released': True, 'outcome': 'unloaded'})
                    break
                if any(m.get('name', m.get('model')) != name for m in point['allocation']['models']):
                    raise ValueError('Another model appeared while confirming unload')
                if time.monotonic() >= deadline or index + 1 == maximum:
                    break
                time.sleep(policy['poll_interval_s'])
            if not evidence['released']:
                raise TimeoutError('Bounded unload confirmation expired; model still resident')
    except Exception as exc:
        evidence.update({'outcome': 'failed', 'error': str(exc), 'error_type': type(exc).__name__})
    evidence.update({'finished_at': now(), 'elapsed_s': time.monotonic() - start})
    exclusive_json(path, evidence)
    append_record(directory / 'controls.jsonl', {'event': 'finished', 'request_id': rid,
        'invocation_id': invocation, 'at': now(), 'artifact': reference(path),
        'sha256': file_hash(path), 'released': evidence['released']})
    return {**evidence, 'artifact': reference(path), 'sha256': file_hash(path)}
