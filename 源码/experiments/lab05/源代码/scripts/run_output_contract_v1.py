"""Serial, journaled, format-only v1 run; never starts services or touches baseline outputs."""
import argparse
import datetime
import json
import os
import sys
import time
import uuid
from contextlib import contextmanager
import psutil
import requests
from common import ROOT, canonical, digest, file_hash, read_json, write_json, answer_metrics
from resources import ResourceSampler
from run_pilot import preflight
from output_contract_v1 import (build_plan, result_directory, verify_completed, pending_or_failed_attempts,
                                memory_gate, validate_contract, check_protected)


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def append_record(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as f:
        f.write(canonical(record) + '\n')
        f.flush()
        os.fsync(f.fileno())


def exclusive_json(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as f:
        f.write(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
        f.flush()
        os.fsync(f.fileno())


@contextmanager
def run_lock(directory):
    if (ROOT / 'results/pilot_running.lock').exists():
        raise RuntimeError('Frozen baseline run lock exists; do not launch concurrently')
    directory.mkdir(parents=True, exist_ok=True)
    lock = directory / 'running.lock'
    token = uuid.uuid4().hex
    exclusive_json(lock, {'pid': os.getpid(), 'at': now(), 'token': token})
    try:
        yield
    finally:
        if lock.exists() and read_json(lock).get('token') == token:
            lock.unlink()


def seal_plan(directory, document):
    target = directory / 'request_plan.json'
    if target.exists():
        if digest(read_json(target)) != digest(document):
            raise ValueError('Sealed v1 plan drift; do not mix versions or overwrite results')
    else:
        exclusive_json(target, document)
        exclusive_json(directory / 'plan_seal.json', {'sealed_at': now(), 'request_plan_sha256': file_hash(target),
                                                     'code_fingerprint': document['code_fingerprint']})
    seal = read_json(directory / 'plan_seal.json')
    if seal['request_plan_sha256'] != file_hash(target):
        raise ValueError('Plan seal mismatch')


def capture_stream(session, base, payload, timeout_s, event_path):
    start = time.perf_counter()
    events, contents, thinking = [], [], []
    first_any = first_visible = final = None
    event_path.parent.mkdir(parents=True, exist_ok=True)
    with event_path.open('x', encoding='utf-8') as journal:
        try:
            with session.post(base + '/api/chat', json=payload, stream=True, timeout=(10, timeout_s)) as response:
                if not response.ok:
                    raise RuntimeError('HTTP ' + str(response.status_code) + ': ' + response.text[:8000])
                for line in response.iter_lines(chunk_size=1):
                    if not line:
                        continue
                    event = json.loads(line)
                    journal.write(canonical(event) + '\n')
                    journal.flush()
                    if 'error' in event:
                        raise RuntimeError(str(event['error']))
                    events.append(event)
                    message = event.get('message', {})
                    content = message.get('content', '')
                    thought = message.get('thinking', '')
                    elapsed = time.perf_counter() - start
                    if (content or thought) and first_any is None:
                        first_any = elapsed
                    if content and first_visible is None:
                        first_visible = elapsed
                    contents.append(content)
                    thinking.append(thought)
                    if event.get('done'):
                        final = event
        finally:
            journal.flush()
            os.fsync(journal.fileno())
    if final is None:
        raise RuntimeError('Stream ended without done=true; partial event journal retained')
    return {'content': ''.join(contents), 'thinking': ''.join(thinking), 'chunks': events, 'final': final,
            'client_wall_s': time.perf_counter() - start, 'first_any_text_s': first_any,
            'first_visible_content_s': first_visible}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--dry-run', action='store_true', help='Seal all 72 requests offline, no API calls')
    mode.add_argument('--smoke', action='store_true', help='First locked question, three conditions, no repairs')
    mode.add_argument('--run', action='store_true', help='Resume the 72 only after all smoke outputs pass')
    args = parser.parse_args()
    sample, _, document = build_plan()
    directory = result_directory(document)
    config = document['generation_config']
    rowmap = {r['key']: r for r in sample}
    invocation = uuid.uuid4().hex
    calls = 0
    with run_lock(directory):
        seal_plan(directory, document)
        completed = verify_completed(document)
        ambiguous = pending_or_failed_attempts(document, completed)
        def status(state, **extra):
            result = {'experiment_id': document['experiment_id'], 'status': state, 'at': now(),
                      'invocation_id': invocation, 'planned_requests': 72, 'completed_requests': len(completed),
                      'model_calls_this_invocation': calls, 'code_fingerprint': document['code_fingerprint'],
                      'request_plan_sha256': file_hash(directory / 'request_plan.json'),
                      'automatic_service_start': False, 'automatic_repair_calls': 0, 'test_evaluations': 0,
                      'semantic_answer_review': 'unreviewed', 'hausa_language_review': 'unreviewed',
                      'citation_support_review': 'unreviewed', **extra}
            write_json(directory / 'run_status.json', result)
            append_record(directory / 'status_history.jsonl', result)
            print(canonical(result), flush=True)
            return result
        if ambiguous:
            status('blocked_unresolved_attempt', unresolved_request_ids=ambiguous,
                   error='A prior call may have executed; inspect raw/attempts before any retry. No implicit retry.')
            return 2
        if args.dry_run:
            status('offline_ready' if not completed else 'offline_verified', baseline_integrity=check_protected(document['stage_config']))
            return 0
        smoke_keys = set(document['sample_keys'][:document['stage_config']['smoke_questions']])
        smoke = [p for p in document['requests'] if p['key'] in smoke_keys]
        smoke_passed = all(p['request_id'] in completed and completed[p['request_id']]['contract_validation']['contract_valid'] for p in smoke)
        if args.run and not smoke_passed:
            status('blocked_smoke_required', error='Run --smoke first; all three outputs must pass unchanged validators')
            return 2
        if any(not r['contract_validation']['contract_valid'] for r in completed.values()):
            status('blocked_contract_failure', error='Completed raw output violates contract; retained, not repaired or discarded')
            return 2
        active = smoke if args.smoke else document['requests']
        todo = [p for p in active if p['request_id'] not in completed]
        if not todo:
            status('completed' if len(completed) == 72 else 'smoke_passed', model_calls_this_invocation=0)
            return 0
        session = requests.Session()
        session.trust_env = False
        base = config['api_base'].rstrip('/')
        try:
            server = preflight(session, base, config)
            if server['fingerprint'] != document['expected_model_fingerprint']:
                raise ValueError('Live Ollama/model fingerprint differs from frozen baseline')
            exclusive_json(ROOT / document['stage_config']['logs_dir'] / ('preflight_' + invocation + '.json'), server)
        except Exception as exc:
            status('blocked_preflight', error=str(exc))
            return 2
        status('preflight_passed', model_fingerprint=server['fingerprint'])
        for item in todo:
            rid = item['request_id']
            try:
                check_protected(document['stage_config'])
                response = session.get(base + '/api/ps', timeout=5)
                response.raise_for_status()
                allocation_before = response.json()
                gate = memory_gate(psutil.virtual_memory().available / 1024**3, allocation_before.get('models', []), document)
                if not gate['ok']:
                    status('blocked_memory' if gate['reason'] == 'insufficient_available_ram' else 'blocked_other_model',
                           resource_gate=gate, next_key=item['key'], next_condition=item['condition'])
                    return 2
                monitor = ResourceSampler(interval=1.0)
                record = {k: item[k] for k in ['request_id', 'key', 'condition', 'payload_sha256',
                          'baseline_request_id', 'baseline_payload_sha256', 'evidence',
                          'gold_evidence_provided', 'gold_answer_substring_visible']}
                record.update({'at': now(), 'experiment_id': document['experiment_id'], 'invocation_id': invocation,
                               'code_fingerprint': document['code_fingerprint'], 'model_fingerprint': server['fingerprint'],
                               'sampling_type': rowmap[item['key']]['sampling_type'], 'resource_gate_before': gate,
                               'model_allocation_before': allocation_before, 'generation_calls': 1,
                               'automatic_repair_calls': 0, 'semantic_answer_review': 'unreviewed',
                               'hausa_language_review': 'unreviewed', 'citation_support_review': 'unreviewed'})
                status('running', active_request_id=rid, next_key=item['key'], next_condition=item['condition'], resource_gate=gate)
                append_record(directory / 'attempts.jsonl', {'event': 'started', 'request_id': rid, 'at': now(),
                              'invocation_id': invocation, 'payload_sha256': item['payload_sha256']})
                calls += 1
                events_path = directory / 'raw' / (rid + '.events.jsonl')
                try:
                    with monitor:
                        raw = capture_stream(session, base, item['payload'], config['request_read_timeout_s'], events_path)
                finally:
                    for sample_row in monitor.samples:
                        append_record(ROOT / document['stage_config']['logs_dir'] / 'resources.jsonl',
                                      {'request_id': rid, **sample_row})
                raw_path = directory / 'raw' / (rid + '.json')
                exclusive_json(raw_path, raw)
                parsed, contract = validate_contract(raw['content'], item)
                metrics = answer_metrics(parsed['answer'], rowmap[item['key']]['native_aliases'], parsed['abstain'])
                final = raw['final']
                flags = []
                if final.get('done_reason') == 'length':
                    flags.append('generation_token_limit_reached')
                if final.get('prompt_eval_count', 0) >= config['options']['num_ctx'] - config['options']['num_predict'] - 64:
                    flags.append('near_context_budget')
                resource_summary = monitor.summary()
                floor_crossed = resource_summary['min_system_ram_available'] < config['minimum_available_ram_gib'] * 1024**3
                if floor_crossed:
                    flags.append('sampled_ram_below_safety_floor')
                record.update({'status': 'completed', 'raw_response': raw['content'], 'parsed': parsed,
                               'contract_validation': contract, 'automatic_metrics': metrics,
                               'raw_artifact': str(raw_path.relative_to(ROOT)), 'raw_sha256': file_hash(raw_path),
                               'events_sha256': file_hash(events_path), 'ollama_final': final,
                               'client_wall_s': raw['client_wall_s'], 'first_any_text_s': raw['first_any_text_s'],
                               'first_visible_content_s': raw['first_visible_content_s'], 'thinking_characters': len(raw['thinking']),
                               'resource_summary': resource_summary, 'runtime_flags': flags})
                append_record(directory / 'generation.jsonl', record)
                completed[rid] = record
                append_record(directory / 'attempts.jsonl', {'event': 'completed', 'request_id': rid, 'at': now(),
                              'raw_sha256': record['raw_sha256'], 'contract_valid': contract['contract_valid']})
                status('running', last_completed_request_id=rid, last_contract_valid=contract['contract_valid'])
                if not contract['contract_valid']:
                    status('blocked_contract_failure', failed_request_id=rid,
                           error='Raw output retained; grammar support is not assumed and no repair is applied')
                    return 2
                if floor_crossed:
                    status('blocked_memory', failed_request_id=rid, resource_summary=resource_summary,
                           error='Sampled RAM crossed the unchanged 1.5 GiB floor; no next request sent')
                    return 2
            except Exception as exc:
                append_record(directory / 'errors.jsonl', {'request_id': rid, 'at': now(), 'error': str(exc),
                              'type': type(exc).__name__, 'invocation_id': invocation})
                status('blocked_error', failed_request_id=rid, error=str(exc), partial_stream_retained=True)
                return 2
        verified = verify_completed(document)
        status('completed' if len(verified) == 72 else 'smoke_passed',
               verified_completed_requests=len(verified), baseline_integrity=check_protected(document['stage_config']))
        return 0


if __name__ == '__main__':
    sys.exit(main())
