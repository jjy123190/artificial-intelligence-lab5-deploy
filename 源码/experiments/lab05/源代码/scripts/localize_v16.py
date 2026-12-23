"""Uniform frozen answer-language policy for v16; preserve v15 baselines and raw answers."""
from __future__ import annotations
import argparse,copy,json
from pathlib import Path
from common import ROOT,read_json,read_records,file_hash,digest
from translation_v15 import Translator,SPEC,put_json,put_rows,append
from localize_v15 import direct_form,guarded_translation,POLICY
from release_contract_v15 import check_contract
import verification_v16 as v16
from resources import ResourceSampler
OUT=v16.OUT;DIR=OUT/'localization';OLD=v16.SOURCE/'localization'

def prepare():
    v16.validate()
    if file_hash(OUT/'decisions.jsonl')!=read_json(OUT/'decision_seal.json')['sha256']:raise ValueError('V16 decisions changed')
    if file_hash(OLD/'outputs.jsonl')!=read_json(OLD/'seal.json')['sha256']:raise ValueError('V15 localization outputs changed')
    decisions={r['initial_request_id']:r for r in read_records(OUT/'decisions.jsonl')};items=[]
    for old in read_records(OLD/'outputs.jsonl'):
        item={k:copy.deepcopy(v) for k,v in old.items() if k not in {'raw_Hausa_answer','localized_Hausa_answer','localization'}}
        if item['arm'] in {'F_D_checked','G_R5_checked'}:
            d=decisions[item['initial_request_id']];item.update(record_id=digest({'version':'v16','initial':item['initial_request_id'],'arm':item['arm']}),parsed=copy.deepcopy(d['final']),contract_valid=True,selected_request_id=d['selected_request_id'],correction_calls=d['correction_calls'],generation_calls=1+d['correction_calls'],decision=d['decision'],origin='v16_repaired_verifier')
        else:item['origin']='exact_frozen_v15_baseline_reused'
        items.append(item)
    tasks={}
    for item in items:
        p=item['parsed']
        if direct_form(p)[0] is None:
            key=digest({'English':p['answer_en'].strip()});tasks[key]={'id':key,'source':p['answer_en'].strip()}
    inputs=[Path(__file__),ROOT/'scripts/localize_v15.py',OUT/'decisions.jsonl',OUT/'decision_seal.json',OLD/'outputs.jsonl',OLD/'translations.jsonl']
    put_rows(DIR/'items.jsonl',items);put_rows(DIR/'tasks.jsonl',sorted(tasks.values(),key=lambda r:r['id']))
    inputs.extend([DIR/'items.jsonl',DIR/'tasks.jsonl'])
    put_json(DIR/'plan.json',{'policy':POLICY,'items':len(items),'unique_translation_tasks':len(tasks),'input_sha256':{p.relative_to(ROOT).as_posix():file_hash(p) for p in inputs},'reference_labels_opened':False,'raw_Hausa_is_default_display':True})
    print(json.dumps({'items':len(items),'unique_translation_tasks':len(tasks),'same_policy_as_v15':True}),flush=True)

def validate():
    v16.validate();plan=read_json(DIR/'plan.json')
    for rel,h in plan['input_sha256'].items():
        if file_hash(ROOT/rel)!=h:raise ValueError('Frozen localization input drift: '+rel)
    return plan

def translate():
    from fact_support_v1 import no_other_model
    no_other_model();validate();tasks=read_records(DIR/'tasks.jsonl');journal=DIR/'translations.jsonl';saved=read_records(journal) if journal.exists() else []
    byid={r['id']:r for r in saved};taskmap={r['id']:r for r in tasks}
    if len(byid)!=len(saved) or any(k not in taskmap or r['source']!=taskmap[k]['source'] for k,r in byid.items()):raise ValueError('Translation journal mismatch')
    old={r['id']:r for r in read_records(OLD/'translations.jsonl')}
    for t in tasks:
        if t['id'] in byid:continue
        previous=old.get(t['id'])
        if previous:
            if previous['source']!=t['source']:raise ValueError('Translation cache collision')
            r={**previous,'origin':'exact_v15_translation_cache'};append(journal,r);byid[t['id']]=r
    todo=[t for t in tasks if t['id'] not in byid]
    if todo:
        translator=Translator()
        with ResourceSampler(gpu=False,interval=2) as monitor:
            for start in range(0,len(todo),SPEC['batch_size']):
                batch=todo[start:start+SPEC['batch_size']];forward=translator.translate([r['source'] for r in batch],'eng_Latn','hau_Latn');backward=translator.translate([r['translation'] for r in forward],'hau_Latn','eng_Latn')
                for t,f,b in zip(batch,forward,backward,strict=True):
                    r={**t,'forward':f,'backtranslation':b,'origin':'same_fixed_local_NLLB'};append(journal,r);byid[t['id']]=r
                print(json.dumps({'saved':len(byid),'total':len(tasks)}),flush=True)
        put_json(DIR/'resources.json',monitor.summary());del translator
    if not tasks:put_rows(journal,[])
    put_json(DIR/'translation_audit.json',{'tasks':len(tasks),'cached':sum(r['origin']=='exact_v15_translation_cache' for r in byid.values()),'new_local_translations':sum(r['origin']=='same_fixed_local_NLLB' for r in byid.values()),'downloads':0,'journal_sha256':file_hash(journal)})

def finalize():
    validate();items=read_records(DIR/'items.jsonl');tasks=read_records(DIR/'tasks.jsonl');translations=read_records(DIR/'translations.jsonl');byid={r['id']:r for r in translations}
    if len(byid)!=len(translations) or set(byid)!={r['id'] for r in tasks}:raise ValueError('Incomplete localization')
    if file_hash(DIR/'translations.jsonl')!=read_json(DIR/'translation_audit.json')['journal_sha256']:raise ValueError('Translation journal changed')
    plan,_=v16.source_initial();requests={r['request_id']:r for r in plan['requests']};rows=[]
    for item in items:
        p=item['parsed'];t=byid.get(digest({'English':p.get('answer_en','').strip()}));result=guarded_translation(p,t['forward'] if t else {},t['backtranslation'] if t else {})
        request=requests[item['initial_request_id']];raw_ok,raw_reasons=check_contract(p,request);localized=copy.deepcopy(p);localized['answer']=result['answer'];local_ok,local_reasons=check_contract(localized,request)
        if item['arm'] in {'F_D_checked','G_R5_checked'} and not raw_ok:raise ValueError('New checked output must have a valid contract')
        response={'answer_en':p.get('answer_en',''),'answer':p.get('answer',''),'abstain':p.get('abstain')}
        if item['original_arm']=='A_native':response={'question_translation':p['question_translation'],**response}
        else:response['evidence_id']=p.get('evidence_id','ABSTAIN')
        rows.append({**item,'source_contract_flag':item['contract_valid'],'raw_Hausa_answer':p.get('answer',''),'localized_Hausa_answer':result['answer'],'localization':result,'contract_valid':raw_ok,'effective_raw_contract_valid':raw_ok,'effective_localized_contract_valid':local_ok,'contract_reasons':raw_reasons,'localized_contract_reasons':local_reasons,'canonical_response':response,'default_answer_form':'raw_Hausa'})
    put_rows(DIR/'outputs.jsonl',rows)
    seal={'sha256':file_hash(DIR/'outputs.jsonl'),'rows':len(rows),'raw_Hausa_preserved':True,'reference_answers_opened_for_selection':False,'changed':sum(r['localization']['changed'] for r in rows),'translation_guard_accepted':sum(r['localization']['translation_accepted'] for r in rows),'checked_contracts_valid':sum(r['contract_valid'] for r in rows if r['arm'] in {'F_D_checked','G_R5_checked'})}
    put_json(DIR/'seal.json',seal);print(json.dumps(seal),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','translate','finalize']);a=p.parse_args();globals()[a.action]()
