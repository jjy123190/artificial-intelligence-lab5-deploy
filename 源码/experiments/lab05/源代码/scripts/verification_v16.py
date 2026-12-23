"""V16 label-free replay: fixed v15 initial answers, repaired support head and one real correction.
Only new output directories are written. Dev answer references are never loaded here.
"""
from __future__ import annotations
import argparse, contextlib, copy, json, re, unicodedata
from pathlib import Path
import numpy as np
from common import ROOT, read_json, read_records, file_hash, digest
from translation_v15 import put_json, put_rows
import qa_v15 as runner
import support_repair_v16 as support
from verification_v15 import literal_answer, numeric_tokens
from release_contract_v15 import check_contract
OUT=ROOT/'results/qa_v16_20261218'
SOURCE=ROOT/'results/qa_v15_20261218'
CHECK_ARMS={'D_crosslingual','E_R5_MT'}
POLICY={
 'version':'v16_repaired_support_fixed_initial_replay',
 'initials':'exact saved v15 D/E responses, same retrieval and automatic question translations',
 'support':'mean of the three fixed Train-only v16 heads; threshold selected on cleaned isolated calibration only',
 'nonboolean':'support pass, valid provided citation, literal signed answer, question-type and bounded bidirectional count binding',
 'boolean':'same new support threshold plus original explicit predicate and polarity guard',
 'count_binding':'at most five words on either side, bounded by clause/coordinator and nearest other number; no hand-written synonyms',
 'acceptance_order':'keep checked initial; otherwise check one new correction; otherwise empty canonical refusal',
 'max_corrections_per_initial':1,
 'correction_evidence':'exact same v15 top3 and evidence spans',
 'generation':'identical fixed Gemma fingerprint, decoding, prompt template and output schema',
 'human_fact_judgment':False,'reference_answers_in_decisions':False,'test_qa_accessed':False,
 'limitations':['weak calibration is not human fact validation','Dev has been exposed; no independent-test claim','lexical guards can reject valid paraphrases','same initial replay isolates the revised verification package, not each individual change']}

@contextlib.contextmanager
def runner_directory(directory):
    old=(runner.OUT,runner.NAME);runner.OUT=directory;runner.NAME=directory.name
    try:yield
    finally:runner.OUT,runner.NAME=old

def source_initial():
    with runner_directory(SOURCE):
        plan=runner.load_plan('initial');rows=runner.saved_rows(plan)
    if len(rows)!=plan['planned_requests']:raise ValueError('Frozen initial phase incomplete')
    return plan,rows

def source_corrections():
    with runner_directory(OUT):
        plan=runner.load_plan('correction');rows=runner.saved_rows(plan)
    return plan,rows

def normalize_text(text):
    return ' '.join(unicodedata.normalize('NFKC',text).casefold().replace('−','-').replace('–','-').split())

NUMBER=re.compile(r'(?<!\w)[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?')
BOUNDARY=re.compile(r'(?<!\d)[.!?](?!\d)|[;\n]|\b(?:and|but|whereas|while|versus)\b',re.I)

def bounded_count_binding(translation,answer,evidence):
    from answer_release_v10 import stem,words,FUNCTION_WORDS
    m=re.search(r'how many\s+(.+?)(?:\s+(?:are|is|were|was|do|does|did|have|has|can|in|of|on)\b|[?]|$)',translation,re.I)
    if not m:return {'applies':False,'pass':True,'reason':'not_explicit_how_many'}
    objects={stem(w) for w in words(m.group(1)) if w not in FUNCTION_WORDS and not w.isdigit()}
    if not objects:return {'applies':True,'pass':False,'reason':'count_object_is_unspecified'}
    if not numeric_tokens(answer):return {'applies':False,'pass':True,'reason':'non_numeric_answer_keeps_literal_guard'}
    text=normalize_text(evidence);a=normalize_text(answer);matches=[]
    for hit in re.finditer(r'(?<!\w)'+re.escape(a)+r'(?!\w)',text):
        left=text[:hit.start()];right=text[hit.end():]
        boundaries=list(BOUNDARY.finditer(left))+list(NUMBER.finditer(left))
        if boundaries:left=left[max(b.end() for b in boundaries):]
        boundaries=list(BOUNDARY.finditer(right))+list(NUMBER.finditer(right))
        if boundaries:right=right[:min(b.start() for b in boundaries)]
        local=' '.join(re.findall(r'\w+',left)[-5:]+re.findall(r'\w+',right)[:5])
        bound=objects&{stem(w) for w in words(local)}
        matches.append({'local_text':local,'matched_objects':sorted(bound)})
        if bound:return {'applies':True,'pass':True,'reason':'count_object_bound_near_number','matches':matches}
    return {'applies':True,'pass':False,'reason':'number_not_attached_to_counted_object','matches':matches}

def type_guards(question,translation,answer,evidence):
    from answer_evidence_v13 import english_type
    reasons=[];ty=english_type(translation)
    if re.search(r'\b(?:wace|wane|wani)\s+shekara\b',question,re.I):ty='year'
    if ty=='year' and not re.fullmatch(r'\d{4}',answer.strip()):reasons.append('year_question_requires_only_a_four_digit_year')
    if ty=='month' and not re.fullmatch(r'January|February|March|April|May|June|July|August|September|October|November|December',answer.strip(),re.I):reasons.append('month_question_requires_only_a_month')
    binding=bounded_count_binding(translation,answer,evidence) if ty=='quantity' else None
    if binding and not binding['pass']:reasons.append(binding['reason'])
    return reasons,binding

def assess(item,row,score):
    p=row['parsed'];reasons=[];details={}
    if p.get('abstain') is True:return {'accepted':False,'reasons':['explicit_abstention'],'scores':score,'details':details}
    valid,errors=check_contract(p,item)
    if not row['contract_validation']['contract_valid'] or not valid:
        reasons.append('invalid_contract_or_missing_citation');details['contract_errors']=errors
    if not score or not score['support_pass']:reasons.append('support_below_clean_calibration_threshold')
    if score and not score['calibration_gate_passed']:reasons.append('calibration_gate_not_passed')
    answer=p.get('answer_en','').strip();translation=item['question_translation'];evidence=p.get('evidence_quote','')
    if answer.casefold() in {'yes','no'}:
        from answer_release_v10 import binary_clause_guard
        details['boolean']=binary_clause_guard(translation,answer,evidence)
        if not details['boolean']['pass']:reasons.append('binary_predicate_and_polarity_not_explicit')
        ha=p.get('answer','').strip().casefold().replace('’',"'")
        if (ha=='eh' and answer.casefold()=='no') or (ha=="a'a" and answer.casefold()=='yes'):reasons.append('bilingual_polarity_conflict')
    else:
        if not literal_answer(answer,evidence):reasons.append('answer_or_signed_number_not_in_evidence')
        guards,binding=type_guards(item['question'],translation,answer,evidence);reasons.extend(guards)
        if binding:details['count_binding']=binding
    return {'accepted':not reasons,'reasons':list(dict.fromkeys(reasons)),'scores':score,'details':details}

def canonical_final(parsed,item,abstain=False):
    p=copy.deepcopy(parsed)
    if abstain:p.update(answer='',answer_en='',abstain=True,citations=[],evidence_id='ABSTAIN',evidence_quote='')
    valid,reasons=check_contract(p,item)
    if not valid:raise ValueError('Invalid final output: '+', '.join(reasons))
    p['schema_valid']=True;p['citation_ids_valid']=True
    return p

def validate():
    manifest=read_json(OUT/'input_manifest.json')
    for rel,h in manifest['sha256'].items():
        if file_hash(ROOT/rel)!=h:raise ValueError('Frozen v16 replay input changed: '+rel)
    return manifest

def prepare():
    cfg=read_json(support.OUT/'model_config.json');support.validate_inputs()
    if not cfg['deployment_gate_passed']:raise ValueError('Support candidate did not pass its predeclared calibration gate')
    plan,rows=source_initial();items=[i for i in plan['requests'] if i['arm'] in CHECK_ARMS]
    if len({i['request_id'] for i in items})!=len(items):raise ValueError('Duplicate initial replay id')
    inputs=[Path(__file__),ROOT/'scripts/localize_v16.py',ROOT/'scripts/evaluate_v16.py',ROOT/'tests/test_verification_v16.py',ROOT/'scripts/qa_v15.py',ROOT/'scripts/release_contract_v15.py',ROOT/'scripts/support_repair_v16.py',ROOT/'scripts/localize_v15.py',ROOT/'scripts/verification_v15.py',ROOT/'scripts/answer_release_v10.py',ROOT/'scripts/answer_evidence_v13.py',ROOT/'scripts/translation_v15.py',support.OUT/'model_config.json',support.OUT/'model_seal.json',support.OUT/'calibration_predictions.jsonl',SOURCE/'plan_initial.json',SOURCE/'plan_initial_seal.json',SOURCE/'initial_generation.jsonl',SOURCE/'initial_execution_audit.json',SOURCE/'localization/outputs.jsonl',SOURCE/'localization/seal.json',SOURCE/'localization/translations.jsonl']+[ROOT/p for p in cfg['model_files']]
    put_json(OUT/'policy.json',POLICY)
    put_json(OUT/'input_manifest.json',{'sha256':{p.relative_to(ROOT).as_posix():file_hash(p) for p in inputs},'replayed_initial_requests':len(items),'normal':sum(not i['negative_control'] for i in items),'controls':sum(i['negative_control'] for i in items),'new_initial_calls':0,'source_generation_calls_reused':len(items),'test_qa_read':False,'reference_answers_read':False})
    put_json(OUT/'replay_initial.json',{'source':str(SOURCE.relative_to(ROOT)),'items':items,'selection':'all D/E initials, no score-based filtering'})
    prepare_scores('initial')
    print(json.dumps({'frozen_replay':len(items),'new_initial_generation_calls':0,'calibration_gate_passed':True}),flush=True)

def phase_data(phase):
    validate()
    if phase=='initial':
        plan,rows=source_initial();ids={i['request_id'] for i in read_json(OUT/'replay_initial.json')['items']}
        return [i for i in plan['requests'] if i['request_id'] in ids],rows
    plan,rows=source_corrections()
    if len(rows)!=plan['planned_requests']:raise ValueError('Correction phase incomplete')
    return plan['requests'],rows

def prepare_scores(phase):
    items,rows=phase_data(phase);cases=[]
    for item in items:
        p=rows[item['request_id']]['parsed']
        if p.get('abstain') is False and p.get('answer_en') and p.get('evidence_quote'):
            cases.append({'id':item['request_id'],'key':item['key'],'question':item['question'],'question_en':item['question_translation'],'question_en_source':'frozen_NLLB_v15_question_translation','answer_en':p['answer_en'],'evidence':p['evidence_quote'],'negative_control':item['negative_control'],'candidate_stage':phase})
    d=OUT/('support_'+phase);put_rows(d/'inputs.jsonl',cases)
    put_json(d/'config.json',{'policy_sha256':file_hash(OUT/'policy.json'),'cases_sha256':file_hash(d/'inputs.jsonl'),'model_seal_sha256':file_hash(support.OUT/'model_seal.json'),'phase':phase,'candidates':len(cases),'question_English_source':'fixed_NLLB_no_reference_English'})

def score(phase):
    items,rows=phase_data(phase);d=OUT/('support_'+phase);cfg=read_json(d/'config.json');cases=read_records(d/'inputs.jsonl')
    if cfg['cases_sha256']!=file_hash(d/'inputs.jsonl') or cfg['model_seal_sha256']!=file_hash(support.OUT/'model_seal.json') or cfg['policy_sha256']!=file_hash(OUT/'policy.json'):raise ValueError('Support scoring input drift')
    m,v=support.encode_cases(cases,d,[support.OUT/'encoding',OUT/'support_initial']);scores=support.predict(cases,m,v)
    put_rows(d/'scores.jsonl',scores);byid={r['id']:r for r in scores};decisions=[]
    for item in items:decisions.append({'request_id':item['request_id'],'key':item['key'],'cohort':item['cohort'],'arm':item['arm'],'negative_control':item['negative_control'],**assess(item,rows[item['request_id']],byid.get(item['request_id']))})
    put_rows(d/'assessments.jsonl',decisions)
    put_json(d/'seal.json',{'scores_sha256':file_hash(d/'scores.jsonl'),'assessments_sha256':file_hash(d/'assessments.jsonl'),'inputs_sha256':file_hash(d/'inputs.jsonl')})
    print(json.dumps({'phase':phase,'candidates':len(cases),'accepted':sum(r['accepted'] for r in decisions),'rejected':sum(not r['accepted'] for r in decisions)}),flush=True)

def checks(phase):
    d=OUT/('support_'+phase);seal=read_json(d/'seal.json')
    for n in ['scores','assessments','inputs']:
        if file_hash(d/(n+'.jsonl'))!=seal[n+'_sha256']:raise ValueError('Frozen check artifact changed')
    return {r['request_id']:r for r in read_records(d/'assessments.jsonl')}

def corrections():
    items,rows=phase_data('initial');decisions=checks('initial');parent,_=source_initial();planned=[]
    with runner_directory(OUT):
        for item in items:
            check=decisions[item['request_id']]
            if check['accepted']:continue
            nxt=copy.deepcopy(item);nxt['pipeline_parent_request_id']=item['request_id'];nxt['trigger_reasons']=check['reasons']
            planned.append(runner.seal_item(nxt,parent['generation_config'],len(planned)+1,'correction',{'answer_en':rows[item['request_id']]['parsed']['answer_en'],'reasons':check['reasons']}))
    plan={k:copy.deepcopy(v) for k,v in parent.items() if k not in {'requests','planned_requests','phase','created_at'}}
    plan.update(experiment_id=OUT.name,stage_config={'results_dir':OUT.relative_to(ROOT).as_posix()},phase='correction',requests=planned,planned_requests=len(planned),created_at=__import__('run_output_contract_v1').now())
    plan['input_sha256'].update(read_json(OUT/'input_manifest.json')['sha256'])
    for p in [OUT/'input_manifest.json',OUT/'policy.json',OUT/'replay_initial.json',OUT/'support_initial/assessments.jsonl',OUT/'support_initial/scores.jsonl',OUT/'support_initial/seal.json']:plan['input_sha256'][p.relative_to(ROOT).as_posix()]=file_hash(p)
    put_json(OUT/'plan_correction.json',plan);put_json(OUT/'plan_correction_seal.json',{'sha256':file_hash(OUT/'plan_correction.json')})
    print(json.dumps({'new_explicit_corrections':len(planned),'maximum_per_initial':1,'same_evidence':True,'generation_not_started':True}),flush=True)

def run():
    validate()
    with runner_directory(OUT):runner.run('correction')

def finalize():
    items,first=phase_data('initial');plan,second=source_corrections()
    with runner_directory(OUT):audit=runner.verify_execution(plan)
    byid={i['request_id']:i for i in items};children={};a=checks('initial');b=checks('correction')
    if set(a)!=set(byid) or set(b)!={i['request_id'] for i in plan['requests']}:raise ValueError('Missing or unexpected assessments')
    for item in plan['requests']:
        parent=item['pipeline_parent_request_id']
        if parent not in byid or parent in children or a[parent]['accepted']:raise ValueError('Invalid correction parent')
        original=byid[parent]
        if any(item[k]!=original[k] for k in ['question','question_translation','arm','cohort','negative_control','evidence','evidence_spans']):raise ValueError('Correction changed frozen context')
        children[parent]=item
    if set(children)!={rid for rid,c in a.items() if not c['accepted']}:raise ValueError('Every rejected initial needs exactly one explicit correction')
    decisions=[]
    for item in items:
        rid=item['request_id'];child=children.get(rid);p=first[rid]['parsed'];selected=rid
        if a[rid]['accepted']:decision='retain_checked_initial'
        elif child and b[child['request_id']]['accepted']:p=second[child['request_id']]['parsed'];selected=child['request_id'];decision='accept_single_checked_correction'
        else:selected=None;decision='abstain_no_checked_candidate'
        p=canonical_final(p,item,abstain=selected is None)
        decisions.append({'key':item['key'],'question':item['question'],'arm':item['arm'],'cohort':item['cohort'],'negative_control':item['negative_control'],'initial_request_id':rid,'selected_request_id':selected,'decision':decision,'final':p,'correction_calls':int(child is not None),'initial_assessment':a[rid],'correction_assessment':b[child['request_id']] if child else None,'human_semantic_accuracy':None,'human_hallucination_label':'','human_hausa_quality_label':''})
    put_rows(OUT/'decisions.jsonl',decisions)
    seal={'sha256':file_hash(OUT/'decisions.jsonl'),'policy':POLICY,'reused_initials':len(items),'new_generation_calls':len(second),'generation_execution_audit':audit,'reference_answers_opened_for_decisions':False,'test_qa_evaluations':0,'valid_final_contracts':len(decisions)}
    put_json(OUT/'decision_seal.json',seal)
    print(json.dumps({'sealed_decisions':len(decisions),'answered':sum(not r['final']['abstain'] for r in decisions),'controls_abstained':sum(r['negative_control'] and r['final']['abstain'] for r in decisions),'new_generation_calls':len(second)}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','prepare_scores','score','corrections','run','finalize']);p.add_argument('--phase',choices=['initial','correction'],default='initial');a=p.parse_args()
    if a.action in {'prepare_scores','score'}:globals()[a.action](a.phase)
    else:globals()[a.action]()
