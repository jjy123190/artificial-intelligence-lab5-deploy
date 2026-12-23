"""Independent technical-only derivative. Never releases or rewrites the held pack."""
from __future__ import annotations
import copy
import hashlib
import json
from pathlib import Path
from common import ROOT, canonical, digest, file_hash, read_json, read_records
from run_output_contract_v1 import exclusive_json, now
import prepare_anyof_probe as preparation

NAME = 'anyof_branch_order_technical_20261217'
OUT = Path('results') / NAME
LOG = Path('logs') / NAME
QA = Path('qa') / NAME
CONFIG = Path('configs/anyof_branch_order_technical.json')
PREP = Path('results/anyof_branch_order_probe_20261217')
SOURCE = Path('results/output_contract_v2_3_resume/request_plan.json')
AUTHORED = (CONFIG, Path('scripts/anyof_branch_order_technical.py'),
            Path('scripts/run_anyof_branch_order_technical.py'),
            Path('tests/test_anyof_branch_order_technical.py'))
EXPECTED_SOURCE = 'd359c57c65183da93909cbed2ac67207197d9cb5066425ab56fed50e88e68a40'
EXPECTED_PREP = '527298b468725bb95f28cf78a709159ce4eaa9a188667fb13cb764b0c5c7c9c8'


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def wire(payload):
    return json.dumps(payload, ensure_ascii=True, allow_nan=False).encode('utf-8')


def checked(root, relative):
    path = (root / relative).resolve()
    require(path.is_relative_to(root.resolve()), 'Path escapes experiment root')
    return path


def read_optional(path):
    return read_records(path) if path.exists() else []


def check_hashes(root, hashes):
    for relative, expected in hashes.items():
        require(file_hash(checked(root, relative)) == expected, 'Protected file changed: ' + relative)
    return len(hashes)


def load_inputs(root=ROOT):
    require(file_hash(root / SOURCE) == EXPECTED_SOURCE, 'Source plan changed')
    require(file_hash(root / PREP / 'request_plan.json') == EXPECTED_PREP, 'Preparation plan changed')
    preparation.verify(root)
    source = read_json(root / SOURCE)
    parent = read_json(root / PREP / 'request_plan.json')
    config = read_json(root / CONFIG)
    require(config['source_plan_sha256'] == EXPECTED_SOURCE and
            config['preparation_plan_sha256'] == EXPECTED_PREP, 'Lineage changed')
    require(parent['execution_allowed'] is False and
            read_json(root / PREP / 'gate_status.json')['ready_for_generation'] is False,
            'Original held pack must remain held')
    require(config['experiment_id'] == NAME and config['scope'] == 'output_behavior_only_not_semantic_evaluation',
            'Wrong technical scope')
    require(config['technical_execution_allowed'] is True and
            config['semantic_quality_release_allowed'] is False and
            config['independent_human_review_completed'] is False, 'No semantic release or invented human completion')
    require(config['maximum_new_generation_requests'] == 12 and config['repetitions_per_arm'] == 1 and
            config['only_payload_change'] == 'format.anyOf.branch_order', 'Bounded design changed')
    require(config['automatic_retries'] == 0 and config['automatic_service_start'] is False and
            config['automatic_expansion'] is False, 'Automation policy changed')
    return config, source, parent


def code_hashes(root, source):
    values = {'scripts/' + name: file_hash(root / 'scripts' / name) for name in source['code_hashes']}
    for name, expected in source['code_hashes'].items():
        require(values['scripts/' + name] == expected, 'Frozen generation source changed: ' + name)
    for relative in (*AUTHORED, Path('scripts/prepare_anyof_probe.py')):
        values[relative.as_posix()] = file_hash(root / relative)
    return dict(sorted(values.items()))


def historical_rows(root=ROOT):
    values = {}
    for folder in ('output_contract_v2_2', 'output_contract_v2_3', 'output_contract_v2_3_resume'):
        relative = Path('results') / folder / 'generation.jsonl'
        for row in read_records(root / relative):
            require(row['request_id'] not in values, 'Duplicate historical result')
            values[row['request_id']] = (row, relative.as_posix())
    require(len(values) == 72, 'Historical results must remain the completed fixed 72')
    return values


def make_plan(config, source, parent, hashes, history):
    source_by_id = {r['request_id']: r for r in source['requests']}
    requests = []
    for old in parent['requests']:
        original = source_by_id[old['source_request_id']]
        record, record_path = history[old['source_request_id']]
        require(record['wire_payload_sha256'] == original['wire_payload_sha256'], 'Historical wire mismatch')
        item = copy.deepcopy(old)
        item['preparation_request_id'] = item.pop('request_id')
        item['request_id'] = sha(wire([NAME, item['preparation_request_id'], item['sequence'], item['wire_payload_sha256']]))
        item['payload_sha256'] = digest(item['payload'])
        item['evidence'] = copy.deepcopy(original['evidence'])
        item['historical_result_path'] = record_path
        item['historical_result_record_sha256'] = digest(record)
        item['historical_raw_response'] = record['raw_response']
        require(sha(wire(item['payload'])) == item['wire_payload_sha256'], 'Wire mismatch')
        requests.append(item)
    require(len(requests) == 12 and [r['sequence'] for r in requests] == list(range(1, 13)), 'Invalid schedule')
    ids = {r['request_id'] for r in requests}
    old_ids = set(source_by_id) | {r['request_id'] for r in parent['requests']}
    require(len(ids) == 12 and not ids & old_ids, 'Fresh identities required')
    for pair in parent['selected_pairs']:
        arms = {r['arm']: r for r in requests if r['pair_id'] == pair['pair_id']}
        require(set(arms) == {'A', 'B'}, 'One fresh request per arm required')
        preparation.assert_single_factor(arms['A']['payload'], arms['B']['payload'])
        require(wire(arms['A']['payload']) == wire(source_by_id[pair['source_request_id']]['payload']), 'A must be exact source body')
    require(source['resource_policy']['cold_gate_gib'] == 5.5 and
            source['resource_policy']['runtime_floor_gib'] == 1.5 and
            source['execution_policy']['admission_stable_samples'] == 3, 'Resource policy changed')
    return {
        'schema_version': 1, 'experiment_id': NAME, 'scope': config['scope'], 'stage_config': {
            'results_dir': OUT.as_posix(), 'logs_dir': LOG.as_posix(),
            'minimum_available_ram_cold_gib': 5.5,
            'identity_reference': source['stage_config']['identity_reference'],
            'identity_reference_sha256': source['stage_config']['identity_reference_sha256']},
        'source_plan_path': SOURCE.as_posix(), 'source_plan_sha256': EXPECTED_SOURCE,
        'held_preparation_plan_path': (PREP / 'request_plan.json').as_posix(),
        'held_preparation_plan_sha256': EXPECTED_PREP, 'original_pack_released': False,
        'scope_revision': config['scope_revision'], 'technical_execution_allowed': True,
        'semantic_quality_release_allowed': False, 'independent_human_review_completed': False,
        'generation_config': copy.deepcopy(source['generation_config']),
        'expected_model_fingerprint': copy.deepcopy(source['expected_model_fingerprint']),
        'frozen_raw_model_fingerprint': copy.deepcopy(source['frozen_raw_model_fingerprint']),
        'resource_policy': copy.deepcopy(source['resource_policy']),
        'execution_policy': copy.deepcopy(source['execution_policy']),
        'code_hashes': hashes, 'code_fingerprint': digest(hashes),
        'planned_requests': 12, 'maximum_new_generation_requests': 12,
        'requests': requests, 'selection': copy.deepcopy(parent['selected_pairs']),
        'automatic_expansion': False, 'automatic_retries': 0, 'automatic_service_start': False,
        'human_fields_written': 0, 'training_runs': 0, 'formal_test_evaluations': 0,
        'limitations': ['Targeted post-hoc Dev diagnostic, not representative evaluation.',
                       'Fixed AB/BA order, not randomization; one observation per arm.',
                       'No human correctness, language, citation-support or abstention-appropriateness scores.',
                       'Lower abstention does not demonstrate improved quality or a sole causal mechanism.']}


def capture_protected(root):
    integrity = read_json(root / PREP / 'source_integrity.json')
    hashes = dict(integrity['sha256'])
    check_hashes(root, hashes)
    own = {p.as_posix() for p in AUTHORED}
    excluded_dirs = (OUT, LOG, QA)
    for name in ('scripts', 'configs', 'tests', 'results', 'logs', 'qa', 'annotations'):
        for path in (root / name).rglob('*'):
            if not path.is_file() or '__pycache__' in path.parts or path.suffix in {'.pyc', '.lock'}:
                continue
            relative = path.relative_to(root)
            if relative.as_posix() in own or any(relative.is_relative_to(d) for d in excluded_dirs):
                continue
            value = file_hash(path)
            require(relative.as_posix() not in hashes or hashes[relative.as_posix()] == value, 'Conflicting protected hash')
            hashes[relative.as_posix()] = value
    return dict(sorted(hashes.items()))


def build(root=ROOT):
    require(not (root / OUT).exists(), 'Refuse to overwrite an existing technical stage')
    config, source, parent = load_inputs(root)
    hashes = code_hashes(root, source)
    plan = make_plan(config, source, parent, hashes, historical_rows(root))
    protection = capture_protected(root)
    (root / OUT).mkdir(parents=True, exist_ok=False)
    exclusive_json(root / OUT / 'protected_inputs.json', {'at': now(), 'sha256': protection,
        'heldout_handling': 'Inherited file hashes only; test labels are never parsed.'})
    exclusive_json(root / OUT / 'request_plan.json', plan)
    exclusive_json(root / OUT / 'plan_seal.json', {'at': now(),
        'request_plan_sha256': file_hash(root / OUT / 'request_plan.json'),
        'protected_inputs_sha256': file_hash(root / OUT / 'protected_inputs.json'),
        'code_fingerprint': plan['code_fingerprint'], 'maximum_new_generation_requests': 12,
        'original_pack_released': False, 'human_review_complete': False})
    text = '''# 独立 anyOf 技术诊断\n\n原待人工核验包保持封存，本目录不解除它的 gate。这里仅观察字段/分支输出行为，不能发布语义效果结论。用户说“下一步”不是人工复核完成声明。\n\n6组固定Dev题，每组A/B各一次，最多12次；A为新生成同期对照，B只反转anyOf顺序。保持5.5GiB连续3次冷启动门槛、1.5GiB运行采样线、逐条保存后卸载并确认。遇不确定发送、输出错误、触线、卸载失败即停止，不自动重试或清除锁。\n\n--verify完全离线；--preflight仅查询元数据，不加载模型；--one最多下一条；--run最多剩余封存请求。执行器不会启动服务、下载模型、训练或评估测试集。原人工作业表不改。\n'''
    with (root / OUT / 'README.md').open('x', encoding='utf-8') as handle:
        handle.write(text)
    return plan


def verify(root=ROOT):
    config, source, parent = load_inputs(root)
    seal = read_json(root / OUT / 'plan_seal.json')
    require(file_hash(root / OUT / 'request_plan.json') == seal['request_plan_sha256'], 'Technical plan seal changed')
    require(file_hash(root / OUT / 'protected_inputs.json') == seal['protected_inputs_sha256'], 'Protection seal changed')
    count = check_hashes(root, read_json(root / OUT / 'protected_inputs.json')['sha256'])
    plan = read_json(root / OUT / 'request_plan.json')
    rebuilt = make_plan(config, source, parent, code_hashes(root, source), historical_rows(root))
    require(wire(plan) == wire(rebuilt), 'Plan no longer equals exact ordered reconstruction')
    require(plan['code_fingerprint'] == seal['code_fingerprint'], 'Technical code seal changed')
    for item in plan['requests']:
        require(checked(root, item['wire_payload_path']).read_bytes() == wire(item['payload']), 'Parent wire body changed')
    return plan, {'protected_files_unchanged': count, 'planned_requests': 12,
                  'original_pack_released': False, 'human_review_completed': False,
                  'human_fields_written': 0, 'held_preparation_plan_sha256': EXPECTED_PREP,
                  'technical_plan_sha256': seal['request_plan_sha256'], 'code_fingerprint': plan['code_fingerprint']}
