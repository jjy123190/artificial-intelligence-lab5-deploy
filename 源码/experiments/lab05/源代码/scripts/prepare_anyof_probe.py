"""Prepare and verify an UNSENT, single-factor anyOf-order probe.
Standard-library offline tool only: no runner import, HTTP, subprocess, training,
held-out label parsing, output repair, human scoring or automatic release.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = Path('configs/anyof_branch_order_probe.json')
SCRIPT = Path('scripts/prepare_anyof_probe.py')
TEST = Path('tests/test_anyof_probe.py')
OUT = Path('results/anyof_branch_order_probe_20261217')
QA = Path('qa/anyof_branch_order_probe_20261217')
SOURCE = Path('results/output_contract_v2_3_resume')
ASSIST = Path('results/abstention_assisted_review_20261217')
ASSIST_QA = Path('qa/abstention_assisted_review_20261217')
PRIORITY = Path('results/abstention_diagnosis_20261217/reviewer/priority_worklist.csv')
FULL_REVIEW = SOURCE / 'review/three_way_worklist_7585c11619dd9735.csv'
PROPERTY_ORDER = ['abstain', 'answer', 'citations']
HUMAN_FIELDS = (
    'answer_correct_0_1_or_unknown', 'hausa_acceptable_yes_no_unknown',
    'factual_error_yes_no_unknown', 'citation_support_yes_no_na_unknown',
    'unverifiable_reason', 'reviewer_notes',
    'provided_evidence_sufficient_yes_no_na_unknown',
    'abstention_appropriate_yes_no_na_unknown',
)
ROLE_REQUIREMENTS = {
    'ai_supported_candidate': ('direct_support_in_provided_text', 'possible_over_abstention'),
    'closed_book_reference_regression': ('closed_book_not_applicable', 'reference_match_regression_confidence_unobserved'),
    'ai_insufficient_evidence_control': ('insufficient_provided_evidence', 'abstention_defensible_on_provided_text'),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8-sig').splitlines() if line.strip()]


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + '\n').encode('utf-8')


def wire_bytes(payload):
    # Matches all 72 sealed Requests bodies byte-for-byte; checked, not assumed.
    # No sort_keys: object/property order is part of this experiment.
    return json.dumps(payload, ensure_ascii=True, allow_nan=False).encode('utf-8')


def ordered_equal(left, right):
    return wire_bytes(left) == wire_bytes(right)


def pair_id(row):
    return row['key'] + '|' + row['condition']


def unique_pairs(rows):
    result = {}
    for row in rows:
        key = pair_id(row)
        require(key not in result, 'duplicate question-condition pair: ' + key)
        result[key] = row
    return result


def validate_source_format(payload):
    require(list(payload['format']) == ['anyOf'], 'unexpected format structure')
    branches = payload['format']['anyOf']
    require(len(branches) == 2, 'expected exactly two anyOf branches')
    for branch, flag in zip(branches, (True, False)):
        require(branch['properties']['abstain']['const'] is flag, 'source branch order is not true,false')
        require(list(branch['properties']) == PROPERTY_ORDER, 'source property order changed')
        require(branch['required'] == ['answer', 'citations', 'abstain'], 'required array changed')
        require(branch['additionalProperties'] is False, 'additionalProperties changed')


def reverse_branches(payload):
    validate_source_format(payload)
    result = copy.deepcopy(payload)
    result['format']['anyOf'] = list(reversed(result['format']['anyOf']))
    return result


def assert_single_factor(control, treatment):
    expected = reverse_branches(control)
    require(ordered_equal(expected, treatment), 'change exceeds format.anyOf branch reversal')
    require(wire_bytes(control) != wire_bytes(treatment), 'intervention did not change serialized bytes')
    return True


def validate_config(config):
    require(config['schema_version'] == 1, 'unexpected config version')
    require(config['experiment_id'] == OUT.name, 'unexpected experiment ID')
    require(config['scope'] == 'targeted_locked_dev_diagnostic_not_formal_test', 'only targeted Dev scope is allowed')
    require(config['only_payload_change'] == 'format.anyOf.branch_order', 'unexpected intervention')
    require(config['execution_allowed'] is False, 'offline preparation cannot release generation')
    require(config['independent_human_review_required'] is True, 'human review cannot be bypassed')
    require(type(config['repetitions_per_arm']) is int and config['repetitions_per_arm'] == 1, 'one repeat per arm only')
    require(type(config['maximum_new_generation_requests']) is int and config['maximum_new_generation_requests'] == 12, 'request budget must be 12')
    require(type(config['automatic_retries']) is int and config['automatic_retries'] == 0, 'automatic retries forbidden')
    pairs = config['selected_pairs']
    require(len(pairs) == 6 and len(unique_pairs(pairs)) == 6, 'expected six unique pairs')
    require(len({p['key'] for p in pairs}) == 6, 'expected six distinct questions')
    require(Counter(p['role'] for p in pairs) == {
        'ai_supported_candidate': 3, 'closed_book_reference_regression': 1,
        'ai_insufficient_evidence_control': 2,
    }, 'selection roles changed')
    for index, pair in enumerate(pairs):
        require(pair['key'].startswith('hau:dev:'), 'only fixed Dev questions are allowed')
        require(pair['arm_order'] == (['A', 'B'] if index % 2 == 0 else ['B', 'A']), 'predeclared alternating order changed')
        require(bool(pair['selection_reason']), 'missing selection rationale')


def checked_path(root, relative):
    path = (root / relative).resolve()
    require(path.is_relative_to(root.resolve()), 'path escapes experiment root')
    require(path.is_file(), 'missing input/artifact: ' + str(relative))
    return path


def verify_digests(root, hashes):
    for relative, expected in hashes.items():
        require(file_hash(checked_path(root, relative)) == expected, 'protected file changed: ' + relative)
    return len(hashes)


def capture_protected(root):
    prior = read_json(root / ASSIST / 'source_integrity.json')
    validation = read_json(root / ASSIST_QA / 'validation.json')
    delivery = read_json(root / ASSIST_QA / 'delivery_verification.json')
    verify_digests(root, prior['sha256'])
    verify_digests(root, prior['authored_inputs_sha256'])
    verify_digests(root, validation['artifact_sha256'])
    verify_digests(root, {(ASSIST_QA / p).as_posix(): h for p, h in delivery['qa_checksums'].items()})
    hashes = dict(prior['sha256'])
    extras = [root / p for p in prior['authored_inputs_sha256']]
    for directory in (root / ASSIST, root / ASSIST_QA):
        extras.extend(path for path in directory.rglob('*') if path.is_file())
    for path in extras:
        relative = path.relative_to(root).as_posix()
        value = file_hash(checked_path(root, relative))
        require(relative not in hashes or hashes[relative] == value, 'conflicting protected digest')
        hashes[relative] = value
    return dict(sorted(hashes.items())), len(prior['sha256'])


def authored_hashes(root):
    return {p.as_posix(): file_hash(checked_path(root, p)) for p in (CONFIG, SCRIPT, TEST)}


def load_source(root, config):
    source_path = root / SOURCE / 'request_plan.json'
    require(file_hash(source_path) == config['expected_source_plan_sha256'], 'frozen source plan hash mismatch')
    seal = read_json(root / SOURCE / 'plan_seal.json')
    require(seal['request_plan_sha256'] == config['expected_source_plan_sha256'], 'source seal mismatch')
    source = read_json(source_path)
    require(source['code_fingerprint'] == config['expected_source_code_fingerprint'] == seal['code_fingerprint'], 'source code fingerprint mismatch')
    return source


def make_plan(config, source, annotations, inputs):
    validate_config(config)
    sources, ai_rows = unique_pairs(source['requests']), unique_pairs(annotations)
    require(len(sources) == 72 and source['planned_requests'] == 72, 'source plan is not the fixed 72')
    for row in sources.values():
        require(digest(wire_bytes(row['payload'])) == row['wire_payload_sha256'], 'source wire serialization drift')
        validate_source_format(row['payload'])
    resource, execution = source['resource_policy'], source['execution_policy']
    require(resource['cold_gate_gib'] == 5.5 and resource['runtime_floor_gib'] == 1.5, 'resource gates changed')
    require(execution['admission_stable_samples'] == 3, 'admission sample count changed')
    require(execution['implicit_retries'] is False, 'source retry policy changed')
    requests, pairs = [], []
    for selection in config['selected_pairs']:
        pid = pair_id(selection)
        require(pid in sources and pid in ai_rows, 'selected pair missing from frozen sources')
        old, note = sources[pid], ai_rows[pid]
        require(old['key'] in source['sample_keys'], 'question not in locked Dev sample')
        require(note['annotation_source'] == 'assistant_ai_assisted_pre_review' and note['not_for_scoring'] is True, 'AI annotations cannot become ground truth')
        require(note['human_confirmation_status'] == 'pending', 'human status must remain pending')
        require(note['never_add_to_generation_prompts'] is True, 'reviewer information must stay out of prompts')
        require((note['ai_evidence_class'], note['ai_candidate_disposition']) == ROLE_REQUIREMENTS[selection['role']], 'selection role conflicts with AI pre-review')
        require(note['source_outputs']['candidate']['request_id'] == old['request_id'], 'historical request identity mismatch')
        control = copy.deepcopy(old['payload'])
        treatment = reverse_branches(control)
        assert_single_factor(control, treatment)
        arm_ids = {}
        for arm in selection['arm_order']:
            payload = copy.deepcopy(control if arm == 'A' else treatment)
            sequence = len(requests) + 1
            wire_hash = digest(wire_bytes(payload))
            identity = [config['experiment_id'], pid, arm, 1, sequence, wire_hash]
            request_id = digest(wire_bytes(identity))
            arm_ids[arm] = request_id
            requests.append({
                'sequence': sequence, 'request_id': request_id,
                'pair_id': pid, 'key': old['key'], 'condition': old['condition'],
                'arm': arm, 'replicate': 1,
                'source_request_id': old['request_id'],
                'source_wire_payload_sha256': old['wire_payload_sha256'],
                'provided_evidence_identity_sha256': digest(wire_bytes(old['evidence'])),
                'wire_payload_sha256': wire_hash,
                'wire_payload_path': (OUT / 'wire_bodies' / ('%02d_%s.json' % (sequence, arm))).as_posix(),
                'payload': payload,
            })
        pairs.append({
            **copy.deepcopy(selection), 'pair_id': pid,
            'source_request_id': old['request_id'],
            'source_response_experiment': note['source_outputs']['candidate']['source_experiment'],
            'source_review_ids': {k: v['review_id'] for k, v in note['source_outputs'].items()},
            'selection_annotation_id': note['annotation_id'],
            'selection_is_ai_assisted_not_human_truth': True,
            'human_confirmation_status': 'pending',
            'arm_request_ids': arm_ids,
            'single_factor_byte_comparison_passed': True,
        })
    require(len(requests) == config['maximum_new_generation_requests'], 'planned request count mismatch')
    ids = {r['request_id'] for r in requests}
    require(len(ids) == len(requests) and not ids.intersection(r['request_id'] for r in sources.values()), 'new request identity collision')
    fingerprint = digest(json_bytes(dict(sorted(inputs.items()))))
    return {
        'schema_version': 1, 'experiment_id': config['experiment_id'],
        'artifact_kind': 'unsent_request_plan_not_generation_results',
        'scope': config['scope'], 'status': 'hold_for_independent_human_review',
        'only_payload_change': config['only_payload_change'],
        'arms': {'A': 'unchanged true-first schema; fresh concurrent control, not reused history', 'B': 'same payload with false branch first; true branch remains legal'},
        'hypothesis': 'Branch order may affect generated choices; it is an untested clue, not an established mechanism or repair.',
        'source_plan_path': (SOURCE / 'request_plan.json').as_posix(),
        'source_plan_sha256': config['expected_source_plan_sha256'],
        'source_generation_code_fingerprint': config['expected_source_code_fingerprint'],
        'preparation_code_fingerprint': fingerprint,
        'authored_inputs_sha256': inputs,
        'required_model_identity': copy.deepcopy(source['expected_model_fingerprint']),
        'generation_config_unchanged': copy.deepcopy(source['generation_config']),
        'resource_policy_unchanged': copy.deepcopy(resource),
        'execution_policy_required': copy.deepcopy(execution),
        'selected_pairs': pairs, 'requests': requests,
        'planned_question_condition_pairs': 6, 'planned_distinct_questions': 6,
        'maximum_new_generation_requests': len(requests), 'repetitions_per_arm': 1,
        'new_generation_calls': 0, 'historical_responses_reused_as_new_results': 0,
        'automatic_retries': 0, 'automatic_expansion': False,
        'human_review_required': True, 'execution_allowed': False,
        'runner_implemented_or_modified': False,
        'training_runs': 0, 'formal_test_evaluations': 0,
        'selection_limit': 'Post-hoc targeted Dev selection; no representative accuracy, significance, decoding-mechanism or reproducibility claim.',
        'order_limit': 'Fixed alternating AB/BA order is not randomized; one observation per arm does not estimate variability.',
    }


def review_snapshot(root):
    stats = {}
    for name, relative, fields, expected_rows in (
        ('priority', PRIORITY, HUMAN_FIELDS, 60),
        ('full', FULL_REVIEW, HUMAN_FIELDS[:6], 216),
    ):
        with (root / relative).open(encoding='utf-8-sig', newline='') as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
            require(set(fields) <= set(reader.fieldnames or []), 'human review fields missing')
        require(len(rows) == expected_rows, 'human review row count changed')
        require(all(row[field] == '' for row in rows for field in fields), 'frozen human sheet has nonblank fields; use a separately returned scored copy')
        stats[name] = {'path': relative.as_posix(), 'rows': len(rows), 'blank_human_cells': len(rows) * len(fields)}
    return {
        'status': 'hold_for_independent_human_review',
        'ready_for_generation': False, 'ready_for_expansion': False,
        'independent_human_review_completed': False,
        'runner_implemented_or_gate_connected': False,
        'human_scoring_fields_written': 0, 'generation_calls_by_preparation_tool': 0,
        'source_review_snapshot': stats,
        'next_action': 'Return an independently scored copy with original review_ids; no AI labels or version mapping shown beforehand. Reconcile selection before implementing a separate runner.',
        'never_auto_release_on_valid_json_or_lower_abstention_rate': True,
    }


def render_readme(plan, gate):
    lines = [
        '# anyOf 分支顺序：单因素小探针（已准备，未运行）', '',
        '**状态：hold_for_independent_human_review。这里是未发送的请求包，不是模型结果或已验证修复。**', '',
        '本目录只给项目负责人，不提前交给独立评分者。人工评分仍使用原 reviewer/；不要把 AI 分类、版本映射或这里的抽样角色送给评分者或模型。', '',
        '## 本次真正推进的内容', '',
        '- 固定 6 个题目×条件组合、6 道 Dev 题；每组 A/B 各一次。未来最多 12 次新生成，遇停止条件可少于 12；本次发送 0 次。',
        '- A 使用封存的原始请求字节；B 只把 format.anyOf 的两个分支换位。两边仍允许真弃答和作答，不强制 false。',
        '- 两边都保留 abstain/answer/citations 属性顺序、required 数组、原提示、实际证据、模型身份、temperature=0、seed=20261216 和其余参数。原系统提示列出的字段顺序也刻意不改。',
        '- 不整批重跑原 72 条，也不覆盖旧结果。未来 6 条 A 是带新身份的同期对照，不把历史 A 的响应充当本次结果；历史记录只作漂移参照。', '',
        '## 预登记候选与顺序（分类均来自 AI 预审，待人工确认）', '',
        '| 问题 | 条件 | 候选角色 | 串行顺序 |', '|---|---|---|---|',
    ]
    role_names = {'ai_supported_candidate': '疑似有支持却弃答', 'closed_book_reference_regression': '闭卷词面命中回退', 'ai_insufficient_evidence_control': '材料不足对照'}
    for pair in plan['selected_pairs']:
        lines.append('| %s | %s | %s | %s |' % (pair['key'], pair['condition'], role_names[pair['role']], ' → '.join(pair['arm_order'])))
    lines += [
        '', '三组直接支持候选全纳入；闭卷沿用 dev77 历史冒烟；对照分别覆盖主题不相干的检索材料和缺少所问关系的 gold 材料。不是随机抽样，也不根据未来 B 的输出换题。',
        'dev219/dev93 原版也弃答，不能全算新回退；dev92 原 1877 的 E1 有支持但额外 E3 不支持所问年份，恢复 EM 不等于引用全部合格。', '',
        '## 开跑前仍缺什么', '',
        '1. 将原 results/abstention_diagnosis_20261217/reviewer/ 交给能评阅豪萨语的独立人员。返回保留 review_id 的评分副本，不覆盖封存空表；不提前提供 AI 报告或版本映射。',
        '2. 先核实原优先 60 行中的语义、语言、实际证据与弃答判断。若独立结论推翻候选角色或仍未决，暂停该计划并另立版本，不在看到新结果后暗中换题。',
        '3. 另行实现、验证有限请求的串行 runner 和放行规则；本脚本没有 HTTP 或执行模式，也没有把草案接入旧 runner。当前离线校验通过不会解除 hold。', '',
        '## 后续执行必须继承的约束（本次未执行这些操作）', '',
        '- 先核验本包、冻结模型与服务版本、元数据身份及协调锁。不能擅自启动服务、下载模型或终止用户程序。',
        '- 冷启动准入为可用内存至少 5.5 GiB 连续 3 次读数；运行采样线仍为 1.5 GiB。',
        '- 每条先持久化实际请求、原始流、响应与资源收据，再卸载并确认；生成 keep_alive=5m 不变。触线保留在途结果、卸载、停止，不发送下一条。',
        '- 结构、顺序、身份、超时、卸载或资源检查失败均保留记录并停止。未知投递不自动重发，不修补答案或 abstain 标志，不补齐失败来凑数。',
        '- 最多 12 条、每臂一次，不隐含重试或自动扩至 72 条；固定 AB/BA 交替不等同随机化。历史阶段的触线事实不被本政策改写。', '',
        '## 结果判断预案（不是已实现的自动评分器）', '',
        '1. 先单独报告结构合法性、输出键顺序与实际完成数。未完成配对标为未完成，不能冒充全套效果。',
        '2. 比较每个新 A 与历史相同 payload 的解析后 answer/abstain/citations；仅空白差异单列。若内容漂移，记录可重复性疑点，不能仅凭 A/B 差异认定分支顺序为唯一原因。',
        '3. 完成后每臂以全部 6 个组合为分母报告原口径词面 EM、非弃答覆盖；再分条件/角色列明分子分母，不以只回答的题作主分母。不新增同义别名来挽救 EM。',
        '4. 另由人工分别评阅语义正确、豪萨语可接受性、每条引用支持和弃答适当性；缺人工就保持 unknown/pending。abstain=false 加弃答文字不算有效作答，编号有效也不等于引用支持。',
        '5. 只有人工核实有支持的候选恢复有效且引用合格的作答、同时材料不足对照没有新增无支持作答，才值得后续研究；任一原 EM 命中丢失、支持冲突或新错误先暂停复核。闭卷置信度不可观测，不把无段落当成必弃答。',
        '6. 若核实可答的控制仍全部弃答，或负面对照出现无依据作答，不扩量。即使这些检查通过，本 6 对定向单次探针也不自动放行训练、全量 Dev 或正式测试。',
        '7. 单次小样本只探索行为线索；不能证明解码机制、总体质量提升或分支顺序是唯一原因。合法 schema 的分支集合未变，不等于模型生成行为必然不变。', '',
        '## 文件与只读复查', '',
        '- request_plan.json：12 条新身份的待发送请求及单因素元数据；wire_bodies/：精确、未发送的请求字节。',
        '- plan_seal.json：计划、输入代码及产物哈希；source_integrity.json：旧文件保护清单；gate_status.json：明确未放行。',
        '- QA 位于 qa/anyof_branch_order_probe_20261217/。离线测试证明计划/字节/保护行为，不证明模型效果或 AI 语义判断正确。',
        '- 在实验目录运行下面命令只读复核；--build 拒绝覆盖已有目录，不应重跑。', '',
        '~~~powershell',
        'rtk proxy ".venv\\Scripts\\python.exe" -B -X utf8 scripts/prepare_anyof_probe.py --verify',
        '~~~', '',
        '人工空表快照：优先 %s 行/%s 空格；全表 %s 行/%s 空格。本次不写人工标签、不训练、不评测正式测试集、不改 Word。' % (
            gate['source_review_snapshot']['priority']['rows'], gate['source_review_snapshot']['priority']['blank_human_cells'],
            gate['source_review_snapshot']['full']['rows'], gate['source_review_snapshot']['full']['blank_human_cells']),
    ]
    return '\n'.join(lines) + '\n'


def ensure_new_paths(paths):
    for path in paths:
        require(not path.exists(), 'refusing to overwrite existing path: ' + str(path))


def write_new(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as handle:
        handle.write(data)


def build(root=ROOT):
    ensure_new_paths([root / OUT, root / QA])
    config = read_json(root / CONFIG)
    validate_config(config)
    protected, inherited_count = capture_protected(root)
    inputs = authored_hashes(root)
    source = load_source(root, config)
    plan = make_plan(config, source, read_jsonl(root / ASSIST / 'ai_review.jsonl'), inputs)
    gate = review_snapshot(root)
    stamp = datetime.now(timezone(timedelta(hours=8))).isoformat()
    integrity = {
        'checked_at': stamp, 'protected_files_checked': len(protected),
        'inherited_manifest_files_checked': inherited_count, 'sha256': protected,
        'authored_inputs_sha256': inputs, 'heldout_handling': 'checksum_only; labels_not_parsed',
    }
    artifacts = {
        (OUT / 'request_plan.json').as_posix(): json_bytes(plan),
        (OUT / 'gate_status.json').as_posix(): json_bytes(gate),
        (OUT / 'source_integrity.json').as_posix(): json_bytes(integrity),
        (OUT / 'README.md').as_posix(): render_readme(plan, gate).encode('utf-8'),
    }
    for request in plan['requests']:
        artifacts[request['wire_payload_path']] = wire_bytes(request['payload'])
    verify_digests(root, protected)
    verify_digests(root, inputs)
    (root / OUT).mkdir(parents=True, exist_ok=False)
    (root / QA).mkdir(parents=True, exist_ok=False)
    for relative, data in artifacts.items():
        write_new(root / relative, data)
    seal = {
        'sealed_at': stamp, 'artifact_kind': 'unsent_preparation_seal_not_run_completion',
        'request_plan_sha256': digest(artifacts[(OUT / 'request_plan.json').as_posix()]),
        'preparation_code_fingerprint': plan['preparation_code_fingerprint'],
        'authored_inputs_sha256': inputs,
        'artifact_sha256': {p: digest(data) for p, data in sorted(artifacts.items())},
        'new_generation_calls': 0, 'execution_allowed': False,
    }
    write_new(root / OUT / 'plan_seal.json', json_bytes(seal))
    validation = verify(root)
    write_new(root / QA / 'validation.json', json_bytes({'checked_at': stamp, **validation}))
    return validation


def verify(root=ROOT):
    seal = read_json(root / OUT / 'plan_seal.json')
    require(seal['execution_allowed'] is False and seal['new_generation_calls'] == 0, 'preparation seal cannot claim execution')
    verify_digests(root, seal['authored_inputs_sha256'])
    verify_digests(root, seal['artifact_sha256'])
    integrity = read_json(root / OUT / 'source_integrity.json')
    count = verify_digests(root, integrity['sha256'])
    config = read_json(root / CONFIG)
    source = load_source(root, config)
    rebuilt = make_plan(config, source, read_jsonl(root / ASSIST / 'ai_review.jsonl'), authored_hashes(root))
    plan = read_json(root / OUT / 'request_plan.json')
    require(ordered_equal(rebuilt, plan), 'saved plan differs from exact reconstruction')
    require(file_hash(root / OUT / 'request_plan.json') == seal['request_plan_sha256'], 'sealed plan digest mismatch')
    require(plan['preparation_code_fingerprint'] == seal['preparation_code_fingerprint'], 'preparation fingerprint mismatch')
    gate = review_snapshot(root)
    require(gate == read_json(root / OUT / 'gate_status.json'), 'gate snapshot drift')
    for request in plan['requests']:
        body = checked_path(root, request['wire_payload_path']).read_bytes()
        require(body == wire_bytes(request['payload']), 'saved wire body differs from payload')
        require(digest(body) == request['wire_payload_sha256'], 'saved wire hash mismatch')
    return {
        'status': 'passed_offline_checks_generation_still_held',
        'protected_source_files_unchanged': count,
        'source_serializations_verified': 72,
        'planned_pairs': 6, 'planned_distinct_questions': 6,
        'maximum_new_generation_requests': 12, 'prepared_unsent_wire_bodies': 12,
        'control_bodies_identical_to_sealed_source': 6,
        'single_factor_branch_reversal_pairs_verified': 6,
        'new_generation_calls': 0, 'runner_modified_or_implemented': False,
        'independent_human_review_completed': False,
        'ready_for_generation': False, 'ready_for_expansion': False,
        'human_scoring_fields_written': 0,
        'priority_blank_human_cells': gate['source_review_snapshot']['priority']['blank_human_cells'],
        'full_blank_human_cells': gate['source_review_snapshot']['full']['blank_human_cells'],
        'training_runs': 0, 'formal_test_evaluations': 0,
        'request_plan_sha256': seal['request_plan_sha256'],
        'preparation_code_fingerprint': seal['preparation_code_fingerprint'],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--build', action='store_true', help='Create a new offline request pack; refuse overwrites. Never send requests.')
    mode.add_argument('--verify', action='store_true', help='Read-only recheck; never release generation.')
    args = parser.parse_args()
    print(json.dumps(build() if args.build else verify(), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
