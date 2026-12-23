"""Predeclared equal answer-language treatment, with no reference labels in any choice."""
from __future__ import annotations
import argparse,copy,json,re,unicodedata
from collections import Counter
from pathlib import Path
from common import ROOT,read_json,read_records,file_hash,digest,normalize_answer
from translation_v15 import Translator,SPEC,put_json,put_rows,append
from qa_v15 import OUT,load_plan,saved_rows,verify_execution
from verification_v15 import numeric_tokens
from resources import ResourceSampler
DIR=OUT/'localization'
POLICY={'version':'v15_same_answer_localization_all_arms','source':'generated English short answer only','raw_Hausa_retained':True,'abstentions_unchanged':True,'pure_numbers':'copy English digits/signs','boolean':'yes -> Eh, no -> A\'a; preserve conflicting raw polarity for review','other_answers':'fixed NLLB English to Hausa and automatic backtranslation','acceptance':'nonempty, no output cap, same signed numeric multiset, equal canonical English backtranslation','date_rule':'English named-month dates may change word order but not date components','fallback':'original model Hausa answer','reference_labels_used':False,'human_translation_correctness':None,'application':'every arm uses the same policy; raw and localized are both reported'}
MONTHS='January February March April May June July August September October November December'.lower().split()

def english_signature(text):
    s=unicodedata.normalize('NFKC',text).strip().casefold(); s=re.sub(r'[,]+',' ',s); s=' '.join(s.split())
    mon='('+'|'.join(MONTHS)+')'
    a=re.fullmatch(r'(\d{1,2})\s+'+mon+r'\s+(\d{4})',s)
    b=re.fullmatch(mon+r'\s+(\d{1,2})\s+(\d{4})',s)
    if a:return ('date',int(a.group(3)),MONTHS.index(a.group(2))+1,int(a.group(1)))
    if b:return ('date',int(b.group(3)),MONTHS.index(b.group(1))+1,int(b.group(2)))
    return ('text',normalize_answer(s))

def direct_form(p):
    if p['abstain'] is True or not p.get('answer_en','').strip():return '', 'abstention_or_empty'
    en=p['answer_en'].strip(); ha=p.get('answer','').strip().casefold().replace('’',"'")
    if en.casefold() in {'yes','no'}:
        if (en.casefold()=='yes' and ha=="a'a") or (en.casefold()=='no' and ha=='eh'):return p.get('answer',''),'bilingual_polarity_conflict_preserved'
        return ('Eh' if en.casefold()=='yes' else "A'a"),'fixed_boolean_form'
    if re.fullmatch(r'[+−-]?\d+(?:[.,]\d+)*(?:\s*%)?',en):return en,'copy_numeric_form'
    return None,None

def guarded_translation(parsed,forward,back):
    direct,reason=direct_form(parsed)
    if direct is not None:return {'answer':direct,'changed':direct!=parsed.get('answer',''),'method':reason,'translation_accepted':False,'reasons':[]}
    reasons=[]; source=parsed['answer_en']; target=forward['translation']; reverse=back['translation']
    if not target.strip() or not reverse.strip():reasons.append('empty_translation')
    if forward.get('hit_output_limit') or back.get('hit_output_limit'):reasons.append('translation_output_limit')
    if Counter(numeric_tokens(source))!=Counter(numeric_tokens(target)):reasons.append('signed_numbers_changed_in_Hausa_translation')
    if Counter(numeric_tokens(source))!=Counter(numeric_tokens(reverse)):reasons.append('signed_numbers_changed_in_backtranslation')
    if english_signature(source)!=english_signature(reverse):reasons.append('English_backtranslation_changed_content')
    accepted=not reasons; result=target if accepted else parsed.get('answer','')
    return {'answer':result,'changed':result!=parsed.get('answer',''),'method':'fixed_NLLB_roundtrip_guard' if accepted else 'preserve_original_Hausa','translation_accepted':accepted,'reasons':reasons,'forward':forward,'backtranslation':back,'automatic_guard_is_not_human_verification':True}

def prepare():
    initial=load_plan('initial'); correction=load_plan('correction'); verify_execution(initial);verify_execution(correction)
    if file_hash(OUT/'decisions.jsonl')!=read_json(OUT/'decision_seal.json')['sha256']:raise ValueError('Final decisions changed')
    first=saved_rows(initial); decisions={r['initial_request_id']:r for r in read_records(OUT/'decisions.jsonl')}; items=[]
    for item in initial['requests']:
        rid=item['request_id']; d=decisions[rid]; row=first[rid]
        base={k:item[k] for k in ['key','question','cohort','negative_control']}
        base.update(initial_request_id=rid,original_arm=item['arm'],evidence=item['evidence'],question_translation=row['parsed']['question_translation'])
        items.append({**base,'record_id':digest({'initial':rid,'variant':'raw_initial'}),'arm':item['arm'],'parsed':copy.deepcopy(row['parsed']),'contract_valid':row['contract_validation']['contract_valid'],'selected_request_id':rid,'correction_calls':0,'generation_calls':1,'decision':'raw_initial'})
        if item['arm'] in {'D_crosslingual','E_R5_MT'}:
            arm='F_D_checked' if item['arm']=='D_crosslingual' else 'G_R5_checked'
            items.append({**base,'record_id':digest({'initial':rid,'variant':arm}),'arm':arm,'parsed':copy.deepcopy(d['final']),'contract_valid':d['final'].get('schema_valid',False),'selected_request_id':d['selected_request_id'],'correction_calls':d['correction_calls'],'generation_calls':1+d['correction_calls'],'decision':d['decision']})
    tasks={}
    for item in items:
        p=item['parsed']
        if direct_form(p)[0] is None:
            key=digest({'English':p['answer_en'].strip()});tasks[key]={'id':key,'source':p['answer_en'].strip()}
    inputs=[Path(__file__),OUT/'decisions.jsonl',OUT/'decision_seal.json',OUT/'initial_generation.jsonl',OUT/'correction_generation.jsonl',ROOT/'scripts/evaluate_v15.py',ROOT/'tests/test_v15_localization.py']
    put_rows(DIR/'items.jsonl',items);put_rows(DIR/'tasks.jsonl',sorted(tasks.values(),key=lambda r:r['id']))
    put_json(DIR/'plan.json',{'policy':POLICY,'items':len(items),'unique_translation_tasks':len(tasks),'input_sha256':{p.relative_to(ROOT).as_posix():file_hash(p) for p in inputs},'reference_labels_opened_for_selection':False})
    print(json.dumps({'items':len(items),'unique_translation_tasks':len(tasks),'raw_and_uniform_localization_both_reported':True}),flush=True)

def validate():
    plan=read_json(DIR/'plan.json')
    for name,h in plan['input_sha256'].items():
        if file_hash(ROOT/name)!=h:raise ValueError('Frozen localization input changed: '+name)
    return plan

def translate():
    from fact_support_v1 import no_other_model
    no_other_model();validate();tasks=read_records(DIR/'tasks.jsonl'); journal=DIR/'translations.jsonl'; saved=read_records(journal) if journal.exists() else []; byid={r['id']:r for r in saved}
    if len(saved)!=len(byid):raise ValueError('Duplicate saved translations')
    taskmap={r['id']:r for r in tasks}
    if any(r['id'] not in taskmap or r['source']!=taskmap[r['id']]['source'] for r in saved):raise ValueError('Translation task changed')
    todo=[r for r in tasks if r['id'] not in byid]
    if not todo:print('All answer translations saved');return
    t=Translator()
    with ResourceSampler(gpu=False,interval=2) as monitor:
        for i in range(0,len(todo),SPEC['batch_size']):
            batch=todo[i:i+SPEC['batch_size']]; forwards=t.translate([r['source'] for r in batch],'eng_Latn','hau_Latn'); backwards=t.translate([r['translation'] for r in forwards],'hau_Latn','eng_Latn')
            for item,f,b in zip(batch,forwards,backwards,strict=True):append(journal,{**item,'forward':f,'backtranslation':b})
            print(json.dumps({'localized_unique_answers':len(saved)+min(i+SPEC['batch_size'],len(todo)),'total':len(tasks)}),flush=True)
    put_json(DIR/'resources.json',monitor.summary())

def finalize():
    validate();items=read_records(DIR/'items.jsonl'); tasks=read_records(DIR/'tasks.jsonl'); translations=read_records(DIR/'translations.jsonl') if (DIR/'translations.jsonl').exists() else [];byid={r['id']:r for r in translations}
    if len(byid)!=len(translations) or set(byid)!={r['id'] for r in tasks}:raise ValueError('Incomplete answer localization')
    rows=[]
    for item in items:
        p=item['parsed']; key=digest({'English':p.get('answer_en','').strip()});t=byid.get(key)
        out=guarded_translation(p,t['forward'] if t else {},t['backtranslation'] if t else {})
        if p['abstain'] is True and out['answer']:raise ValueError('Localization changed an abstention')
        rows.append({**item,'raw_Hausa_answer':p.get('answer',''),'localized_Hausa_answer':out['answer'],'localization':out})
    put_rows(DIR/'outputs.jsonl',rows);put_json(DIR/'seal.json',{'sha256':file_hash(DIR/'outputs.jsonl'),'rows':len(rows),'raw_Hausa_preserved':True,'reference_answers_opened_for_selection':False,'changed':sum(r['localization']['changed'] for r in rows),'translation_guard_accepted':sum(r['localization']['translation_accepted'] for r in rows)})
    print(json.dumps(read_json(DIR/'seal.json')),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','translate','finalize']);a=p.parse_args();globals()[a.action]()
