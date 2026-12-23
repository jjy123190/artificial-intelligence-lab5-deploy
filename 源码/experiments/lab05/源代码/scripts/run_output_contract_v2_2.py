"""Run sealed decision-first v2.2 serially; no repairs, downloads, or service startup."""
import argparse
import os
import sys
import uuid
from contextlib import contextmanager, ExitStack
import psutil
import requests
from common import ROOT, canonical, file_hash, read_json, write_json, answer_metrics
from resources import ResourceSampler
from run_output_contract_v1 import now, append_record, exclusive_json, capture_stream
from output_contract_v2_2 import (
    build_plan, result_directory, verify_completed, pending_or_failed_attempts,
    memory_gate, validate_contract, check_protected, output_order, smoke_coverage,
    ordered_document, payload_wire_bytes, byte_hash, journaled_preflight)


@contextmanager
def run_lock(directory):
    other = [ROOT / 'results/output_contract_v1/running.lock',
             ROOT / 'results/output_contract_v2/running.lock',
             ROOT / 'results/output_contract_v2_1/running.lock']
    coordinator, local = ROOT / 'results/pilot_running.lock', directory / 'running.lock'
    if any(path.exists() for path in other + [coordinator, local]):
        raise RuntimeError('Another experiment lock exists; do not run concurrently')
    token, acquired = uuid.uuid4().hex, []
    try:
        for path in [coordinator, local]:
            exclusive_json(path, {'pid':os.getpid(), 'at':now(), 'token':token,
                                  'owner':'output_contract_v2_2'})
            acquired.append(path)
        ownership = {'token':token, 'locks':acquired, 'other_locks':other}
        assert_owned_locks(ownership)
        yield ownership
    finally:
        for path in reversed(acquired):
            if path.exists() and read_json(path).get('token') == token:
                path.unlink()


def assert_owned_locks(ownership):
    if any(path.exists() for path in ownership['other_locks']):
        raise RuntimeError('Another experiment appeared; no next generation request')
    for path in ownership['locks']:
        if not path.exists() or read_json(path).get('token') != ownership['token']:
            raise RuntimeError('Exclusive coordinator/local lock ownership changed')


def seal_plan(directory, document):
    target = directory / 'request_plan.json'
    if target.exists():
        if ordered_document(read_json(target)) != ordered_document(document):
            raise ValueError('Sealed v2.2 plan or property order changed')
    else:
        exclusive_json(target, document)
        exclusive_json(directory / 'plan_seal.json', {
            'sealed_at': now(), 'request_plan_sha256': file_hash(target),
            'code_fingerprint': document['code_fingerprint'],
            'comparison_includes_object_key_order': True})
    seal = read_json(directory / 'plan_seal.json')
    if (seal['request_plan_sha256'] != file_hash(target)
            or seal['code_fingerprint'] != document['code_fingerprint']):
        raise ValueError('v2.2 plan seal mismatch')


def prepare_and_journal_wire(session, base, item, target):
    prepared = session.prepare_request(requests.Request('POST', base + '/api/chat', json=item['payload']))
    body = prepared.body
    if (not isinstance(body, bytes) or body != payload_wire_bytes(item['payload'])
            or byte_hash(body) != item['wire_payload_sha256']):
        raise ValueError('Prepared HTTP body differs from sealed order-sensitive payload')
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('xb') as handle:
        handle.write(body)
        handle.flush()
        os.fsync(handle.fileno())
    return prepared


class PreparedOnce:
    """Let the immutable v1 stream recorder send exactly the already-audited body."""
    def __init__(self, session, prepared, on_send=None):
        self.session, self.prepared, self.used = session, prepared, False
        self.on_send = on_send

    def post(self, url, *, json, stream, timeout):
        if self.used or url != self.prepared.url or payload_wire_bytes(json) != self.prepared.body:
            raise ValueError('Prepared request changed or was sent twice')
        self.used = True
        if self.on_send is not None:
            self.on_send()
        return self.session.send(self.prepared, stream=stream, timeout=timeout, allow_redirects=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--dry-run', action='store_true')
    mode.add_argument('--smoke', action='store_true', help='Six predeclared development probes; no hidden repairs')
    mode.add_argument('--run', action='store_true', help='Continue only after ordered, valid empty-abstention coverage')
    args = parser.parse_args(argv)
    sample, _, _, document = build_plan()
    directory = result_directory(document)
    config = document['generation_config']
    rowmap = {r['key']: r for r in sample}
    invocation, calls = uuid.uuid4().hex, 0
    with run_lock(directory) as ownership, ExitStack() as cleanup:
        seal_plan(directory, document)
        completed = verify_completed(document)

        def status(state, **extra):
            record = {
                'experiment_id': document['experiment_id'], 'status': state, 'at': now(),
                'invocation_id': invocation, 'planned_requests': 72, 'completed_requests': len(completed),
                'model_calls_this_invocation': calls, 'code_fingerprint': document['code_fingerprint'],
                'model_call_count_definition': 'Client send attempts; server delivery may be unknown after an error',
                'request_plan_sha256': file_hash(directory / 'request_plan.json'),
                'resource_policy': document['resource_policy'],
                'automatic_service_start': False, 'automatic_repair_calls': 0, 'test_evaluations': 0,
                'semantic_answer_review': 'unreviewed', 'hausa_language_review': 'unreviewed',
                'citation_support_review': 'unreviewed',
                'smoke_coverage': smoke_coverage(document, completed), **extra}
            write_json(directory / 'run_status.json', record)
            append_record(directory / 'status_history.jsonl', record)
            print(canonical(record), flush=True)
            return record

        unresolved = pending_or_failed_attempts(document, completed)
        if unresolved:
            status('blocked_unresolved_attempt', unresolved_request_ids=unresolved,
                   error='Inspect attempts, prepared requests and raw events; no implicit retry')
            return 2
        if args.dry_run:
            status('offline_ready' if not completed else 'offline_verified',
                   baseline_integrity=check_protected(document['stage_config']))
            return 0
        if any(not r['contract_validation']['contract_valid'] or not r['output_order']['matches']
               for r in completed.values()):
            status('blocked_prior_output_failure', error='Original output retained; do not repair or discard it')
            return 2
        if args.run and not smoke_coverage(document, completed)['ready_to_expand']:
            status('blocked_smoke_coverage',
                   error='Six smoke outputs and at least one valid empty abstention are required')
            return 2
        active = ([p for p in document['requests'] if p['request_id'] in document['smoke_request_ids']]
                  if args.smoke else document['requests'])
        todo = [p for p in active if p['request_id'] not in completed]
        if not todo:
            ready = smoke_coverage(document, completed)['ready_to_expand']
            status('completed' if len(completed) == 72 else
                   'smoke_passed' if ready else 'blocked_abstention_coverage')
            return 0 if ready else 2
        session = requests.Session()
        cleanup.callback(session.close)
        session.trust_env = False
        base = config['api_base'].rstrip('/')
        try:
            server = journaled_preflight(session, base, document, invocation)
            if server['fingerprint'] != document['expected_model_fingerprint']:
                raise ValueError('Live stable model identity differs from the sealed maintenance plan')
        except Exception as exc:
            status('blocked_preflight', error=str(exc),
                   preflight_artifact=str(ROOT / document['stage_config']['logs_dir'] /
                                          ('preflight_' + invocation + '.json')))
            return 2
        status('preflight_passed', model_fingerprint=server['fingerprint'],
               raw_model_fingerprint=server['raw_fingerprint'],
               identity_validation=server['identity_validation'],
               preflight_artifact=server['preflight_artifact'])
        for item in todo:
            rid = item['request_id']
            try:
                check_protected(document['stage_config'])
                assert_owned_locks(ownership)
                response = session.get(base + '/api/ps', timeout=5, allow_redirects=False)
                try:
                    if not 200 <= response.status_code < 300:
                        raise ValueError('Model allocation HTTP error or redirect')
                    allocation = response.json()
                finally:
                    response.close()
                gate = memory_gate(psutil.virtual_memory().available / 1024**3,
                                   allocation.get('models', []), document)
                if not gate['ok']:
                    status('blocked_memory' if gate['reason'] == 'insufficient_available_ram' else 'blocked_other_model',
                           resource_gate=gate, next_key=item['key'], next_condition=item['condition'])
                    return 2
                wire_path = directory / 'requests' / (rid + '.json')
                prepared = prepare_and_journal_wire(session, base, item, wire_path)
                record = {k: item[k] for k in [
                    'request_id', 'key', 'condition', 'payload_sha256', 'baseline_request_id',
                    'baseline_payload_sha256', 'v1_request_id', 'v2_request_id', 'v2_1_request_id', 'wire_payload_sha256', 'evidence',
                    'gold_evidence_provided', 'gold_answer_substring_visible']}
                record.update({
                    'at': now(), 'experiment_id': document['experiment_id'], 'invocation_id': invocation,
                    'code_fingerprint': document['code_fingerprint'], 'model_fingerprint': server['fingerprint'],
                    'raw_model_fingerprint':server['raw_fingerprint'],
                    'identity_validation':server['identity_validation'],
                    'preflight_artifact':server['preflight_artifact'], 'preflight_sha256':server['preflight_sha256'],
                    'sampling_type': rowmap[item['key']]['sampling_type'], 'resource_gate_before': gate,
                    'resource_policy': document['resource_policy'],
                    'model_allocation_before': allocation, 'wire_artifact': str(wire_path.relative_to(ROOT)),
                    'generation_calls': 1, 'automatic_repair_calls': 0, 'semantic_answer_review': 'unreviewed',
                    'hausa_language_review': 'unreviewed', 'citation_support_review': 'unreviewed'})
                status('running', active_request_id=rid, next_key=item['key'],
                       next_condition=item['condition'], resource_gate=gate)
                append_record(directory / 'attempts.jsonl', {
                    'event': 'started', 'request_id': rid, 'at': now(), 'invocation_id': invocation,
                    'payload_sha256': item['payload_sha256'], 'wire_payload_sha256': item['wire_payload_sha256']})
                def count_send():
                    nonlocal calls
                    calls += 1

                monitor = ResourceSampler(interval=1.0)
                events_path = directory / 'raw' / (rid + '.events.jsonl')
                try:
                    with monitor:
                        raw = capture_stream(PreparedOnce(session, prepared, count_send), base, item['payload'],
                                             config['request_read_timeout_s'], events_path)
                finally:
                    for resource in monitor.samples:
                        append_record(ROOT / document['stage_config']['logs_dir'] / 'resources.jsonl',
                                      {'request_id': rid, **resource})
                raw_path = directory / 'raw' / (rid + '.json')
                exclusive_json(raw_path, raw)
                parsed, contract = validate_contract(raw['content'], item)
                order = output_order(raw['content'])
                metrics = answer_metrics(parsed['answer'], rowmap[item['key']]['native_aliases'], parsed['abstain'])
                final, resources, flags = raw['final'], monitor.summary(), []
                if final.get('done_reason') == 'length':
                    flags.append('generation_token_limit_reached')
                if final.get('prompt_eval_count', 0) >= config['options']['num_ctx'] - config['options']['num_predict'] - 64:
                    flags.append('near_context_budget')
                floor_crossed = resources['min_system_ram_available'] < config['minimum_available_ram_gib'] * 1024**3
                if floor_crossed:
                    flags.append('sampled_ram_below_safety_floor')
                record.update({
                    'status': 'completed', 'raw_response': raw['content'], 'parsed': parsed,
                    'contract_validation': contract, 'output_order': order, 'automatic_metrics': metrics,
                    'raw_artifact': str(raw_path.relative_to(ROOT)), 'raw_sha256': file_hash(raw_path),
                    'events_sha256': file_hash(events_path), 'ollama_final': final,
                    'client_wall_s': raw['client_wall_s'], 'first_any_text_s': raw['first_any_text_s'],
                    'first_visible_content_s': raw['first_visible_content_s'],
                    'thinking_characters': len(raw['thinking']), 'resource_summary': resources,
                    'runtime_flags': flags})
                append_record(directory / 'generation.jsonl', record)
                completed[rid] = record
                append_record(directory / 'attempts.jsonl', {
                    'event': 'completed', 'request_id': rid, 'at': now(), 'raw_sha256': record['raw_sha256'],
                    'contract_valid': contract['contract_valid'], 'output_order_matches': order['matches']})
                status('running', last_completed_request_id=rid,
                       last_contract_valid=contract['contract_valid'], last_output_order_matches=order['matches'])
                if not contract['contract_valid'] or not order['matches']:
                    status('blocked_output_failure', failed_request_id=rid,
                           error='Contract or intended key order failed; raw response retained, not repaired')
                    return 2
                if floor_crossed:
                    status('blocked_memory', failed_request_id=rid, resource_summary=resources,
                           error='RAM crossed the unchanged 1.5 GiB floor; no next request sent')
                    return 2
            except Exception as exc:
                append_record(directory / 'errors.jsonl', {
                    'request_id': rid, 'at': now(), 'error': str(exc), 'type': type(exc).__name__,
                    'invocation_id': invocation})
                status('blocked_error', failed_request_id=rid, error=str(exc), partial_artifacts_retained=True)
                return 2
        verified = verify_completed(document)
        if pending_or_failed_attempts(document, verified):
            status('blocked_unresolved_attempt', error='Incomplete attempt ledger; no implicit retry')
            return 2
        ready = smoke_coverage(document, verified)['ready_to_expand']
        status('completed' if len(verified) == 72 else
               'smoke_passed' if ready else 'blocked_abstention_coverage',
               verified_completed_requests=len(verified),
               baseline_integrity=check_protected(document['stage_config']))
        return 0 if ready else 2


if __name__ == '__main__':
    sys.exit(main())
