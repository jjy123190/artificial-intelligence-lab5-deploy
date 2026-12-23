"""Recheck a saved one-correction batch without making any generation requests."""
from __future__ import annotations
import os
os.environ['MKL_THREADING_LAYER']='SEQUENTIAL'
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
import argparse, copy, json, re, unicodedata
from pathlib import Path
from common import ROOT, read_json, read_records, file_hash, answer_metrics
from run_output_contract_v1 import exclusive_json
from answer_corrected_v7 import OUT, load_plan, saved_responses, audit_attempts, answer_occurs, require, word_hints
from fact_support_v1 import OUT as VERIFIER, no_other_model, texts_for, features, network
CHECK=OUT/'final_recheck'

def save_json(path,value):
    if path.exists():
        require(read_json(path)==value,'Immutable artifact differs: '+str(path))
    else:exclusive_json(path,value)

def save_rows(path,rows):
    if path.exists():require(read_records(path)==rows,'Immutable rows differ: '+str(path))
    else:
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('x',encoding='utf-8',newline='\n') as f:
            for r in rows:f.write(json.dumps(r,ensure_ascii=False,sort_keys=True)+'\n')

def present(parsed):
    p=copy.deepcopy(parsed);changes=[]
    if p['abstain'] is not False:return p,changes
    en=p.get('answer_en','').strip();tr=p['question_translation'].casefold()
    months=set('january february march april may june july august september october november december'.split())
    name_words=en.split();entity_question=bool(re.search(r'\b(who|where|city|country|person|language|name|capital|place)\b',tr))
    is_name=bool(name_words) and len(name_words)<=5 and all(w[0].isupper() or w.casefold() in {'of','the','de','van','von'} for w in name_words) and not any(w.casefold() in months for w in name_words) and not re.search(r'\d',en)
    if entity_question and is_name and answer_occurs(en,p['evidence_quote']) and p['answer']!=en:
        changes.append({'rule':'preserve_evidence_proper_name_spelling','before':p['answer'],'after':en});p['answer']=en
    pattern=r'^\s*([−+-]?\d+(?:\.\d+)?)\s*°([CF])\s*\(\s*([−+-]?\d+(?:\.\d+)?)\s*°([CF])\s*\)\s*$'
    for field in ['answer','answer_en']:
        raw=p.get(field,'');m=re.fullmatch(pattern,raw)
        if m and m[2]!=m[4] and not re.search(r'\b(both|convert|conversion)\b',tr):
            a=float(m[1].replace('−','-'));b=float(m[3].replace('−','-'));converted=a*1.8+32 if m[2]=='C' else (a-32)/1.8
            if abs(converted-b)<=.06:
                new=m[1]+' °'+m[2];changes.append({'rule':'remove_redundant_verified_temperature_conversion','field':field,'before':raw,'after':new});p[field]=new
    return p,changes

def prepare():
    plan=load_plan();saved=saved_responses(plan);audit=audit_attempts(plan,saved)
    require(len(saved)==plan['planned_requests'],'Generation batch is incomplete')
    parent=read_records(ROOT/'results/answer_grounded_v6_20261218/generation.jsonl')
    parents={r['key']:r for r in parent if not r['negative_control']}
    corrections={r['key']:r for r in saved.values() if not r['negative_control']}
    questions={r['key']:r['question'] for r in read_records(ROOT/'data/pilot_dev.jsonl')}
    rows=[];cases=[]
    for d in plan['decisions']:
        key=d['key'];initial=parents[key];chosen=corrections.get(key,initial)
        require((key in corrections)==(d['action']=='correct_once'),'Decision/correction mismatch')
        p,changes=present(chosen['parsed'])
        r={'key':key,'question':questions[key],'initial_request_id':initial['request_id'],'selected_request_id':chosen['request_id'],'correction_calls':int(key in corrections),'trigger_reasons':d['reasons'],'initial':initial['parsed'],'selected_raw':chosen['parsed'],'selected_contract':chosen['contract_validation'],'normalized':p,'presentation_changes':changes,'initial_metrics':initial['automatic_metrics'],'selected_raw_metrics':chosen['automatic_metrics'],'initial_wall_s':initial['client_wall_s'],'correction_wall_s':chosen['client_wall_s'] if key in corrections else 0.,'human_review':'pending'}
        if p['abstain'] is False and p.get('answer_en') and p['evidence_quote']:
            c={'id':chosen['request_id'],'key':key,'question':questions[key],'answer_en':p['answer_en'],'evidence':p['evidence_quote']};cases.append(c)
        rows.append(r)
    controls=[{'key':r['key'],'request_id':r['request_id'],'raw':r['raw_protocol_fields'],'parsed':r['parsed'],'contract':r['contract_validation'],'control_valid_refusal':r['parsed']['abstain'] is True and r['contract_validation']['contract_valid']} for r in saved.values() if r['negative_control']]
    cfg={'version':'post_correction_recheck_v1','max_corrections':1,'threshold':read_json(VERIFIER/'model_config.json')['selected']['threshold'],'verifier_sha256':file_hash(VERIFIER/'model.safetensors'),'input_sha256':{'generation':file_hash(OUT/'generation.jsonl'),'plan':file_hash(OUT/'plan.json'),'initial':file_hash(ROOT/'results/answer_grounded_v6_20261218/generation.jsonl')},'final_policy':['retain_raw_outputs','apply_declared_presentation_rules','reject_invalid_contract','reject_missing_high_confidence_train_word_hint','reject_nonboolean_answer_not_contiguously_in_evidence','reject_support_probability_below_frozen_Dev_threshold','no_second_correction'],'human_fact_accuracy':None,'test_evaluations':0,'generation_audit':audit}
    save_json(CHECK/'policy.json',cfg);save_rows(CHECK/'candidates.jsonl',rows);save_rows(CHECK/'support_inputs.jsonl',cases);save_rows(CHECK/'controls.jsonl',controls)
    print(json.dumps({'prepared':len(rows),'support_cases':len(cases),'audit':audit}),flush=True)

def encode():
    no_other_model()
    require(not (CHECK/'embedding_manifest.json').exists(),'Encoding already exists; use infer')
    import numpy as np
    import torch
    from transformers import AutoTokenizer,AutoModel
    cases=read_records(CHECK/'support_inputs.jsonl');texts=sorted({t for c in cases for t in texts_for(c)})
    old=read_json(VERIFIER/'embedding_manifest.json');oldvec=np.load(VERIFIER/'embeddings.npy',allow_pickle=False)
    require(file_hash(VERIFIER/'embeddings.npy')==old['files']['embeddings.npy'],'Frozen embedding changed')
    lookup={t:i for i,t in enumerate(old['texts'])};missing=[t for t in texts if t not in lookup];mapped={t:oldvec[lookup[t]].copy() for t in texts if t in lookup}
    if missing:
        cfg=read_json(ROOT/'configs/reranker_v1.json');model_dir=ROOT/cfg['encoder']['model_dir'];lock=read_json(ROOT/'configs/e5_model_lock.json');snap=read_json(ROOT/'results/e5_download.json')
        require(snap['complete'] and snap['revision']==lock['revision'],'Encoder lock mismatch')
        for rec in snap['files']:require(file_hash(model_dir/rec['file'])==rec['sha256'],'Encoder drift')
        torch.set_num_threads(4)
        tokenizer=AutoTokenizer.from_pretrained(model_dir,local_files_only=True,trust_remote_code=False)
        model=AutoModel.from_pretrained(model_dir,local_files_only=True,trust_remote_code=False,use_safetensors=True).eval().to('cpu')
        for p in model.parameters():p.requires_grad_(False)
        for start in range(0,len(missing),8):
            batch=tokenizer(missing[start:start+8],max_length=256,truncation=True,padding=True,return_tensors='pt')
            with torch.inference_mode():
                h=model(**batch).last_hidden_state;m=batch['attention_mask'].unsqueeze(-1);v=torch.nn.functional.normalize((h*m).sum(1)/m.sum(1).clamp(min=1),p=2,dim=1).numpy().astype(np.float32)
            for t,arr in zip(missing[start:start+8],v):mapped[t]=arr
        del model,tokenizer
    vectors=np.asarray([mapped[t] for t in texts],dtype=np.float32)
    with (CHECK/'embeddings.npy').open('xb') as f:np.save(f,vectors,allow_pickle=False)
    save_json(CHECK/'embedding_manifest.json',{'texts':texts,'newly_encoded':len(missing),'reused':len(texts)-len(missing),'sha256':file_hash(CHECK/'embeddings.npy'),'inputs_sha256':file_hash(CHECK/'support_inputs.jsonl'),'original_cache_unchanged':file_hash(VERIFIER/'embeddings.npy')==old['files']['embeddings.npy']})
    print(json.dumps({'encoded':len(missing),'reused':len(texts)-len(missing),'next':'encoder process exits before verifier inference'}),flush=True)

def infer():
    no_other_model()
    import numpy as np
    import torch
    from safetensors.torch import load_file
    cfg=read_json(CHECK/'policy.json');require(file_hash(VERIFIER/'model.safetensors')==cfg['verifier_sha256'],'Verifier changed')
    m=read_json(CHECK/'embedding_manifest.json');require(file_hash(CHECK/'embeddings.npy')==m['sha256'],'Encoding changed')
    cases=read_records(CHECK/'support_inputs.jsonl');vec=np.load(CHECK/'embeddings.npy',allow_pickle=False)
    torch.set_num_threads(4);state=load_file(str(VERIFIER/'model.safetensors'),device='cpu');model=network(state['mean'],state['scale']);model.load_state_dict(state);model.eval()
    with torch.inference_mode():probs=torch.sigmoid(model(torch.tensor(features(cases,m,vec)))).numpy()
    rows=[{'id':c['id'],'key':c['key'],'support_probability':float(p),'threshold':cfg['threshold'],'model_support_pass':bool(p>=cfg['threshold']),'assessment':'weak_model_score_not_human_fact_verification'} for c,p in zip(cases,probs)]
    save_rows(CHECK/'support_scores.jsonl',rows);print(json.dumps(rows,ensure_ascii=False),flush=True)

def finalize():
    cfg=read_json(CHECK/'policy.json');rows=read_records(CHECK/'candidates.jsonl');scores={r['id']:r for r in read_records(CHECK/'support_scores.jsonl')}
    labels={r['key']:r for r in read_records(ROOT/'data/pilot_dev.jsonl')};controls=read_records(CHECK/'controls.jsonl');result=[]
    for r in rows:
        p=copy.deepcopy(r['normalized']);reasons=[];score=scores.get(r['selected_request_id'])
        if p['abstain'] is False:
            if not r['selected_contract']['contract_valid']:reasons.append('invalid_output_contract')
            if any(not re.search(r'(?<!\w)'+re.escape(h['English'])+r'(?!\w)',p['question_translation'].casefold()) for h in word_hints(r['question'])):reasons.append('omitted_high_confidence_training_word_hint')
            if p.get('answer_en','').casefold() not in {'yes','no'} and not answer_occurs(p.get('answer_en',''),p['evidence_quote']):reasons.append('answer_not_in_evidence')
            if score is None or not score['model_support_pass']:reasons.append('low_or_missing_support_score')
        elif p['abstain'] is not True:reasons.append('invalid_abstention_or_evidence_id')
        if reasons:p.update({'answer':'','answer_en':'','abstain':True,'citations':[],'evidence_id':'ABSTAIN','evidence_quote':''})
        aliases=labels[r['key']]['native_aliases'];r.update({'support':score,'final_rejection_reasons':reasons,'final':p,'final_automatic_metrics':answer_metrics(p['answer'],aliases,p['abstain'] is True),'total_generation_calls':1+r['correction_calls'],'final_contract_valid':p['abstain'] is True or r['selected_contract']['contract_valid']})
        require(r['correction_calls']<=1,'Correction budget exceeded');result.append(r)
    def metrics(field):
        return {'n':len(result),'em_count':sum(r[field]['em'] or 0 for r in result),'em':sum(r[field]['em'] or 0 for r in result)/len(result),'token_f1':sum(r[field]['token_f1'] or 0 for r in result)/len(result)}
    summary={'status':'completed_with_weak_model_final_recheck','initial_v6':metrics('initial_metrics'),'selected_raw_after_correction':metrics('selected_raw_metrics'),'final_after_presentation_and_recheck':metrics('final_automatic_metrics'),'refusals':sum(r['final']['abstain'] is True for r in result),'presentation_changed':sum(bool(r['presentation_changes']) for r in result),'corrected_questions':sum(r['correction_calls'] for r in result),'controls':{'n':len(controls),'valid_refusals':sum(r['control_valid_refusal'] for r in controls)},'generation_audit':cfg['generation_audit'],'test_evaluations':0,'semantic_accuracy':None,'hallucination_rate':None,'human_review':'pending','development_only':True,'limitations':['The calibration data are synthetic and not human adjudicated.','A matching document ID does not prove answer support.','EM is lexical agreement, not factual accuracy.','Development rows and thresholds were reused.']}
    save_rows(CHECK/'final_answers.jsonl',result);save_json(CHECK/'summary.json',summary)
    print(json.dumps(summary,ensure_ascii=False),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','encode','infer','finalize']);a=p.parse_args();globals()[a.stage]()
if __name__=='__main__':main()
