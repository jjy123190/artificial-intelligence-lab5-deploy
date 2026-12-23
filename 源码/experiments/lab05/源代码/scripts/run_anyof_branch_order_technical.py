"""Run at most twelve sealed local technical observations; never start Ollama."""
from __future__ import annotations
import argparse
import json
import math
import os
import sys
import time
import uuid
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
import requests
from common import ROOT, canonical, digest, file_hash, read_json, write_json
from resources import ResourceSampler
from run_output_contract_v1 import now, append_record, exclusive_json
from run_output_contract_v2_2 import prepare_and_journal_wire, PreparedOnce
from output_contract_v2 import validate_contract, output_order
from output_contract_v2_1 import journaled_preflight
from serial_scheduler_v2_3 import allocation_snapshot, wait_for_admission, unload_model
from anyof_branch_order_technical import (NAME, OUT, LOG, QA, PREP, checked, require,
    read_optional, wire, sha, build, verify, check_hashes)


def reference(root, path):
    return path.resolve().relative_to(root.resolve()).as_posix()


@contextmanager
def run_lock(root=ROOT):
    directory = root / OUT
    coordinator, local = root / 'results/pilot_running.lock', directory / 'running.lock'
    token, acquired = uuid.uuid4().hex, []
    def foreign():
        return [p for p in (root / 'results').rglob('running.lock') if p != local]
    def owned():
        require(not foreign(), 'Another experiment lock appeared; no next request')
        for path in acquired:
            require(path.exists() and read_json(path).get('token') == token, 'Lock ownership changed')
    require(not foreign() and not coordinator.exists() and not local.exists(), 'Experiment lock exists; do not clear or bypass it')
    try:
        for path in (coordinator, local):
            exclusive_json(path, {'pid': os.getpid(), 'at': now(), 'token': token, 'owner': NAME})
            acquired.append(path)
        owned()
        yield owned
    finally:
        for path in reversed(acquired):
            if path.exists():
                try:
                    same_owner = read_json(path).get('token') == token
                except (OSError, ValueError):
                    same_owner = False
                if same_owner:
                    path.unlink()


def capture_exact_stream(client, base, payload, timeout_s, byte_path, event_path):
    """Preserve response-body bytes (including malformed/incomplete data) before parsing."""
    start = time.perf_counter()
    events, contents, thinking, buffer = [], [], [], b''
    final = first_any = first_visible = None
    byte_path.parent.mkdir(parents=True, exist_ok=True)
    with byte_path.open('xb') as raw, event_path.open('x', encoding='utf-8') as journal:
        def consume(line):
            nonlocal final, first_any, first_visible
            if not line.strip():
                return
            event = json.loads(line, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
            journal.write(canonical(event) + '\n')
            journal.flush()
            require(isinstance(event, dict), 'Stream event is not an object')
            require(final is None, 'Unexpected event after done=true')
            if 'error' in event:
                raise RuntimeError(str(event['error']))
            message = event.get('message', {})
            require(isinstance(message, dict), 'Stream message is not an object')
            content, thought = message.get('content', ''), message.get('thinking', '')
            require(isinstance(content, str) and isinstance(thought, str), 'Invalid stream text')
            elapsed = time.perf_counter() - start
            if (content or thought) and first_any is None:
                first_any = elapsed
            if content and first_visible is None:
                first_visible = elapsed
            events.append(event)
            contents.append(content)
            thinking.append(thought)
            if event.get('done') is True:
                final = event
        try:
            with client.post(base + '/api/chat', json=payload, stream=True, timeout=(10, timeout_s)) as response:
                ok = 200 <= response.status_code < 300
                for chunk in response.iter_content(chunk_size=1):
                    if not chunk:
                        continue
                    require(isinstance(chunk, bytes), 'Expected raw response bytes')
                    raw.write(chunk)
                    buffer += chunk
                    if not ok:
                        continue
                    while b'\n' in buffer:
                        line, buffer = buffer.split(b'\n', 1)
                        raw.flush()
                        consume(line)
                if not ok:
                    raise RuntimeError('HTTP error or redirect: ' + str(response.status_code))
                if buffer:
                    consume(buffer)
        finally:
            for handle in (raw, journal):
                handle.flush()
                os.fsync(handle.fileno())
    require(final is not None, 'Stream ended without done=true; retain partial bytes; no retry')
    require(final.get('model') == payload['model'], 'Final stream model name mismatch')
    return {'content': ''.join(contents), 'thinking': ''.join(thinking), 'chunks': events,
            'final': final, 'client_wall_s': time.perf_counter() - start,
            'first_any_text_s': first_any, 'first_visible_content_s': first_visible}


def audit_history(document, root=ROOT):
    directory = root / OUT
    items = {r['request_id']: r for r in document['requests']}
    generation = read_optional(directory / 'generation.jsonl')
    attempts = read_optional(directory / 'attempts.jsonl')
    controls = read_optional(directory / 'controls.jsonl')
    require(len(generation) <= 12, 'More than twelve completed observations')
    groups = {kind: [r for r in attempts if r['event'] == kind] for kind in ('started', 'send_attempted', 'completed')}
    require(all(r['event'] in groups for r in attempts), 'Unknown attempt event')
    for kind, rows in groups.items():
        counts = Counter(r['request_id'] for r in rows)
        require(all(rid in items and count == 1 for rid, count in counts.items()), 'Duplicate or unplanned ' + kind)
    starts = [r['request_id'] for r in groups['started']]
    require(starts == [r['request_id'] for r in document['requests'][:len(starts)]], 'Started schedule is not the sealed prefix')
    sends = {r['request_id'] for r in groups['send_attempted']}
    finishes = {r['request_id'] for r in groups['completed']}
    require(sends <= set(starts) and finishes <= sends, 'Orphan send/completion receipt')
    blockers, completed = [], {}
    for row in generation:
        rid = row['request_id']
        require(rid in items and rid not in completed, 'Duplicate or unplanned result')
        item = items[rid]
        require(rid in sends, 'Historical response cannot serve as a new result')
        for field in ('key', 'condition', 'arm', 'sequence', 'wire_payload_sha256'):
            require(row[field] == item[field], 'Result identity differs: ' + field)
        require(row['code_fingerprint'] == document['code_fingerprint'] and
                row['model_fingerprint'] == document['expected_model_fingerprint'], 'Result identity changed')
        require(row['semantic_answer_review'] == row['citation_support_review'] == row['hausa_language_review'] == 'unreviewed', 'Human judgments must not be invented')
        for path_field, hash_field in (('wire_artifact', 'wire_payload_sha256'), ('raw_artifact', 'raw_sha256'),
                ('events_artifact', 'events_sha256'), ('stream_artifact', 'stream_sha256'),
                ('resource_artifact', 'resource_sha256'), ('admission_artifact', 'admission_sha256'),
                ('preflight_artifact', 'preflight_sha256'), ('response_artifact', 'response_sha256')):
            require(file_hash(checked(root, row[path_field])) == row[hash_field], 'Response evidence changed: ' + path_field)
        require(checked(root, row['wire_artifact']).read_bytes() == wire(item['payload']), 'Sent wire differs from plan')
        saved_response = read_json(checked(root, row['response_artifact']))
        require(saved_response == {k: v for k, v in row.items() if k not in ('response_artifact', 'response_sha256')}, 'Saved response/index mismatch')
        raw = read_json(checked(root, row['raw_artifact']))
        require(raw['content'] == row['raw_response'], 'Raw response changed')
        stream_events = [json.loads(line) for line in checked(root, row['stream_artifact']).read_bytes().splitlines() if line.strip()]
        saved_events = read_optional(checked(root, row['events_artifact']))
        require(stream_events == raw['chunks'] == saved_events, 'Stream/event aggregate mismatch')
        require(''.join(e.get('message', {}).get('content', '') for e in stream_events) == raw['content'], 'Stream text mismatch')
        require(raw['final'] == stream_events[-1] and raw['final'].get('done') is True and
                raw['final'].get('model') == document['generation_config']['model'], 'Incomplete stream final')
        parsed, contract = validate_contract(raw['content'], item)
        order = output_order(raw['content'])
        require(parsed == row['parsed'] and contract == row['contract_validation'] and order == row['output_order'], 'Output diagnostics changed')
        preflight = read_json(checked(root, row['preflight_artifact']))
        require(preflight['status'] == 'accepted' and preflight['identity_validation']['accepted'] is True and
                preflight['identity_validation']['live_stable_fingerprint'] == document['expected_model_fingerprint'], 'Unverified model identity')
        admission = read_json(checked(root, row['admission_artifact']))
        tail = admission['observations'][-3:]
        require(admission['status'] == 'ready' and len(tail) == 3 and
                all(not p['allocation']['models'] and p['available_ram_gib'] >= 5.5 and p['gate']['ok'] for p in tail), 'Cold admission not demonstrated')
        resources = read_json(checked(root, row['resource_artifact']))
        samples = resources['samples']
        require(samples and all(isinstance(s['system_ram_available'], (float, int)) and
                math.isfinite(s['system_ram_available']) for s in samples), 'Missing/invalid runtime telemetry')
        require(resources['summary'] == row['resource_summary'] and
                min(s['system_ram_available'] for s in samples) == row['resource_summary']['min_system_ram_available'], 'Resource minimum mismatch')
        floor_crossed = row['resource_summary']['min_system_ram_available'] < 1.5 * 1024**3
        require(('sampled_ram_below_safety_floor' in row['runtime_flags']) == floor_crossed, 'Hidden resource-floor crossing')
        if floor_crossed:
            blockers.append({'request_id': rid, 'reason': 'prior_runtime_floor_crossing_requires_explicit_new_recovery'})
        if not contract['contract_valid'] or not order['matches']:
            blockers.append({'request_id': rid, 'reason': 'prior_output_failure_no_repair'})
        completed[rid] = row
    require(all(r.get('request_id') in starts and r.get('event') in ('started', 'finished') for r in controls), 'Unexpected control receipt')
    for rid in starts:
        if rid not in completed or rid not in finishes:
            blockers.append({'request_id': rid, 'reason': 'unresolved_attempt_no_implicit_retry'})
        started_controls = [r for r in controls if r.get('request_id') == rid and r.get('event') == 'started']
        finished_controls = [r for r in controls if r.get('request_id') == rid and r.get('event') == 'finished']
        if len(started_controls) != 1 or len(finished_controls) != 1:
            blockers.append({'request_id': rid, 'reason': 'missing_or_duplicate_unload_receipt'})
            continue
        control = finished_controls[0]
        release_path = checked(root, control['artifact'])
        require(file_hash(release_path) == control['sha256'], 'Unload receipt changed')
        release = read_json(release_path)
        require(release['payload'] == document['execution_policy']['unload_payload'] and
                release['generation_calls'] == 0 and release['unload_send_attempts'] in (0, 1), 'Unexpected unload control')
        if not control['released'] or not release['released'] or release.get('after', {}).get('allocation', {}).get('models') != []:
            blockers.append({'request_id': rid, 'reason': 'unload_not_verified'})
    for folder in ('requests', 'raw', 'responses'):
        for path in (directory / folder).glob('*'):
            rid = path.name.split('.')[0]
            if rid not in starts:
                blockers.append({'request_id': rid, 'reason': 'orphan_partial_artifact_no_implicit_retry'})
    return completed, {'started_requests': len(starts), 'generation_send_attempts': len(sends),
                       'completed_requests': len(completed), 'maximum_requests': 12, 'blockers': blockers}


def perform_one(session, base, document, item, server, invocation, owned, root=ROOT):
    """Save the in-flight result even after a floor crossing, unload once, then stop."""
    directory = root / OUT
    rid = item['request_id']
    needs_unload, release, error, row, saved = False, None, None, None, False
    sends = 0
    admission = wait_for_admission(session, base, document, invocation, rid, owned)
    if admission['status'] != 'ready':
        return admission['status'], {'admission': admission, 'generation_send_attempts': 0}
    try:
        owned()
        wire_path = directory / 'requests' / (rid + '.json')
        prepared = prepare_and_journal_wire(session, base, item, wire_path)
        require(wire_path.read_bytes() == checked(root, item['wire_payload_path']).read_bytes(), 'Prepared body differs from held source')
        append_record(directory / 'attempts.jsonl', {'event': 'started', 'request_id': rid,
            'at': now(), 'invocation_id': invocation, 'wire_payload_sha256': item['wire_payload_sha256']})
        needs_unload = True
        def on_send():
            nonlocal sends
            owned()
            require(sends == 0, 'Exactly one send allowed')
            append_record(directory / 'attempts.jsonl', {'event': 'send_attempted', 'request_id': rid,
                'at': now(), 'invocation_id': invocation, 'delivery': 'not_proven_by_client_send_receipt'})
            sends += 1
        monitor = ResourceSampler(interval=1.0)
        raw_path = directory / 'raw' / (rid + '.json')
        byte_path = directory / 'raw' / (rid + '.stream.bin')
        event_path = directory / 'raw' / (rid + '.events.jsonl')
        resource_path = directory / 'raw' / (rid + '.resources.json')
        try:
            with monitor:
                raw = capture_exact_stream(PreparedOnce(session, prepared, on_send), base, item['payload'],
                    document['generation_config']['request_read_timeout_s'], byte_path, event_path)
        finally:
            exclusive_json(resource_path, {'samples': monitor.samples, 'summary': monitor.summary()})
        exclusive_json(raw_path, raw)
        parsed, contract = validate_contract(raw['content'], item)
        order, resources = output_order(raw['content']), monitor.summary()
        minimum = resources['min_system_ram_available']
        require(isinstance(minimum, (float, int)) and math.isfinite(minimum), 'Missing runtime telemetry')
        flags = []
        if minimum < 1.5 * 1024**3:
            flags.append('sampled_ram_below_safety_floor')
        if raw['final'].get('done_reason') == 'length':
            flags.append('generation_token_limit_reached')
        options = document['generation_config']['options']
        if raw['final'].get('prompt_eval_count', 0) >= options['num_ctx'] - options['num_predict'] - 64:
            flags.append('near_context_budget')
        row = {key: item[key] for key in ('request_id', 'sequence', 'pair_id', 'key', 'condition', 'arm',
            'preparation_request_id', 'source_request_id', 'wire_payload_sha256')}
        row.update({'at': now(), 'experiment_id': NAME, 'invocation_id': invocation, 'status': 'completed',
            'code_fingerprint': document['code_fingerprint'], 'model_fingerprint': server['fingerprint'],
            'raw_model_fingerprint': server['raw_fingerprint'], 'identity_validation': server['identity_validation'],
            'preflight_artifact': server['preflight_artifact'], 'preflight_sha256': server['preflight_sha256'],
            'wire_artifact': reference(root, wire_path),
            'raw_artifact': reference(root, raw_path), 'raw_sha256': file_hash(raw_path),
            'stream_artifact': reference(root, byte_path), 'stream_sha256': file_hash(byte_path),
            'events_artifact': reference(root, event_path), 'events_sha256': file_hash(event_path),
            'resource_artifact': reference(root, resource_path), 'resource_sha256': file_hash(resource_path),
            'admission_artifact': admission['artifact'], 'admission_sha256': admission['sha256'],
            'raw_response': raw['content'], 'parsed': parsed, 'contract_validation': contract,
            'output_order': order, 'resource_summary': resources, 'runtime_flags': flags,
            'client_wall_s': raw['client_wall_s'], 'ollama_final': raw['final'],
            'generation_send_attempts': sends, 'automatic_repair_calls': 0,
            'semantic_answer_review': 'unreviewed', 'citation_support_review': 'unreviewed',
            'hausa_language_review': 'unreviewed', 'abstention_appropriateness_review': 'unreviewed'})
        response_path = directory / 'responses' / (rid + '.json')
        exclusive_json(response_path, row)
        row.update({'response_artifact': reference(root, response_path), 'response_sha256': file_hash(response_path)})
        append_record(directory / 'generation.jsonl', row)
        saved = True
        append_record(directory / 'attempts.jsonl', {'event': 'completed', 'request_id': rid,
            'at': now(), 'invocation_id': invocation, 'raw_sha256': row['raw_sha256']})
    except (Exception, KeyboardInterrupt) as exc:
        error = {'error': str(exc), 'error_type': type(exc).__name__}
        append_record(directory / 'errors.jsonl', {'request_id': rid, 'at': now(), 'invocation_id': invocation, **error})
    finally:
        if needs_unload:
            release = unload_model(session, base, document, invocation, rid, owned,
                'after_saved_response' if saved else 'after_failed_attempt')
    details = {'request_id': rid, 'generation_send_attempts': sends,
               'response_saved': saved, 'release': release, 'error': error}
    if error is not None:
        return 'blocked_error', details
    if release is None or not release['released']:
        return 'blocked_unload', details
    if not row['contract_validation']['contract_valid'] or not row['output_order']['matches']:
        return 'blocked_output_failure', details
    if 'sampled_ram_below_safety_floor' in row['runtime_flags']:
        return 'blocked_memory', details
    return 'released', details


def test_gate(document, root=ROOT):
    path = root / QA / 'unit_tests.json'
    gate = read_json(path)
    require(gate['tests_run'] > 0 and gate['passed'] is True and gate['failures'] == gate['errors'] == gate['skipped'] == 0 and
            gate['tested_code_fingerprint'] == document['code_fingerprint'] and gate['network_blocked'] is True,
            'Current sealed code must have passed offline tests before execution')
    require(file_hash(checked(root, gate['log_path'])) == gate['log_sha256'], 'Test log changed')


def execute(document, one=False, preflight_only=False, root=ROOT):
    directory, invocation = root / OUT, uuid.uuid4().hex
    test_gate(document, root)
    sent = 0
    def status(state, **details):
        record = {'at': now(), 'experiment_id': NAME, 'status': state, 'invocation_id': invocation,
            'scope': document['scope'], 'generation_send_attempts_this_invocation': sent,
            'maximum_generation_requests': 12, 'preflight_only': preflight_only,
            'original_pack_released': False, 'human_review_completed': False, 'human_fields_written': 0,
            'semantic_quality_conclusion': 'not_evaluated', 'automatic_service_start': False,
            'automatic_retries': 0, 'training_runs': 0, 'formal_test_evaluations': 0, **details}
        write_json(directory / 'run_status.json', record)
        append_record(directory / 'status_history.jsonl', record)
        print(canonical(record), flush=True)
        return record
    with run_lock(root) as owned:
        completed, audit = audit_history(document, root)
        if audit['blockers']:
            status('blocked_prior_attempt', history=audit)
            return 2
        todo = [r for r in document['requests'] if r['request_id'] not in completed]
        if not todo and not preflight_only:
            status('completed', history=audit)
            return 0
        with requests.Session() as session:
            session.trust_env = False
            require(all(a.max_retries.total == 0 for a in session.adapters.values()), 'HTTP retries are forbidden')
            base = document['generation_config']['api_base'].rstrip('/')
            try:
                server = journaled_preflight(session, base, document, invocation)
                require(server['fingerprint'] == document['expected_model_fingerprint'], 'Live model identity differs')
                allocation = allocation_snapshot(session, base)
            except Exception as exc:
                status('blocked_preflight', error=str(exc), error_type=type(exc).__name__,
                    preflight_artifact=(LOG / ('preflight_' + invocation + '.json')).as_posix(),
                    history=audit, no_generation_attempted=True)
                return 2
            if preflight_only:
                status('metadata_preflight_passed_not_admission', model_fingerprint=server['fingerprint'],
                    allocation=allocation, history=audit, no_generation_attempted=True)
                return 0
            status('preflight_passed', model_fingerprint=server['fingerprint'], history=audit)
            for item in (todo[:1] if one else todo):
                check_hashes(root, read_json(root / OUT / 'protected_inputs.json')['sha256'])
                owned()
                state, details = perform_one(session, base, document, item, server, invocation, owned, root)
                sent += details.get('generation_send_attempts', 0)
                completed, audit = audit_history(document, root)
                status(state, history=audit, **details)
                if state != 'released' or audit['blockers']:
                    return 2
            status('completed' if len(completed) == 12 else 'paused_after_one', history=audit)
            return 0


def report(document, root=ROOT):
    completed, audit = audit_history(document, root)
    pairs = []
    for selection in document['selection']:
        items = [r for r in document['requests'] if r['pair_id'] == selection['pair_id']]
        observations = {r['arm']: completed[r['request_id']] for r in items if r['request_id'] in completed}
        row = {'key': selection['key'], 'condition': selection['condition'], 'arm_order': selection['arm_order'],
               'human_confirmation_status': 'pending', 'complete_pair': set(observations) == {'A', 'B'}}
        for arm, result in observations.items():
            row[arm] = {k: result[k] for k in ('request_id', 'raw_response', 'parsed', 'contract_validation', 'output_order')}
        if row['complete_pair']:
            a, b = observations['A'], observations['B']
            old = next(i['historical_raw_response'] for i in items if i['arm'] == 'A')
            row.update({'abstain_changed': a['parsed']['abstain'] != b['parsed']['abstain'],
                        'raw_response_changed': a['raw_response'] != b['raw_response'],
                        'fresh_A_differs_from_history': a['raw_response'] != old,
                        'historical_raw_response': old})
        pairs.append(row)
    return {'at': now(), 'scope': document['scope'], 'history': audit, 'pairs': pairs,
            'completed_pairs': sum(p['complete_pair'] for p in pairs),
            'schema_valid_outputs': sum(r['contract_validation']['contract_valid'] for r in completed.values()),
            'ordered_outputs': sum(r['output_order']['matches'] for r in completed.values()),
            'semantic_quality_conclusion': 'not_evaluated', 'human_review_completed': False,
            'original_pack_released': False, 'limitations': document['limitations']}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    for name in ('prepare', 'verify', 'preflight', 'one', 'run', 'report'):
        modes.add_argument('--' + name, action='store_true')
    args = parser.parse_args(argv)
    if args.prepare:
        document = build()
        print(canonical({'status': 'prepared_not_executed', 'planned_requests': len(document['requests']),
            'generation_send_attempts': 0, 'original_pack_released': False}))
        return 0
    document, integrity = verify()
    if args.verify:
        _, activity = audit_history(document)
        print(canonical({'status': 'offline_verified', **integrity, 'activity': activity}))
        return 0 if not activity['blockers'] else 2
    if args.report:
        summary = report(document)
        target = ROOT / OUT / 'reports' / (uuid.uuid4().hex + '.json')
        exclusive_json(target, {**summary, 'integrity': integrity})
        print(canonical({'report': reference(ROOT, target), 'completed_requests': summary['history']['completed_requests'],
                         'completed_pairs': summary['completed_pairs']}))
        return 0
    return execute(document, one=args.one, preflight_only=args.preflight)


if __name__ == '__main__':
    sys.exit(main())
