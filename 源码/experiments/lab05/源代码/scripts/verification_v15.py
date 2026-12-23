"""Frozen factual support checks and a single bounded correction; labels only enter reporting."""
from __future__ import annotations
import os
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',USE_TF='0',MKL_THREADING_LAYER='SEQUENTIAL')
import argparse,copy,json,re,unicodedata
from pathlib import Path
import numpy as np
from common import ROOT,read_json,read_records,file_hash,digest
from translation_v15 import put_json,put_rows
from qa_v15 import OUT,load_plan,saved_rows,seal_item
OLD=ROOT/'results/fact_support_v1_20261218';NEW=ROOT/'results/fact_support_bilingual_v2_20261218'
CHECK_ARMS={'D_crosslingual','E_R5_MT'}
POLICY={'version':'v15_frozen_support_plus_literal_evidence','support_thresholds':'frozen_v1_and_bilingual_v2','nonboolean':'at least one frozen verifier plus literal answer span, sign preservation and answer-type guards','boolean':'both frozen verifiers plus explicit same-clause predicate and polarity','max_corrections_per_initial':1,'correction_evidence':'identical initial top3; no new documents','acceptance_order':'retain accepted initial; else accept one checked correction; else abstain','human_fact_judgment':False,'reference_answers_in_decisions':False}

def numeric_tokens(text):
    s=unicodedata.normalize('NFKC',text).replace('−','-').replace('–','-')
    return [m.group(0).replace(',','') for m in re.finditer(r'(?<!\w)[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?',s)]

def literal_answer(answer,evidence):
    def norm(x):return ' '.join(unicodedata.normalize('NFKC',x).casefold().replace('−','-').replace('–','-').split())
    a=norm(answer);e=norm(evidence)
    return bool(a) and bool(re.search(r'(?<!\w)'+re.escape(a)+r'(?!\w)',e)) and set(numeric_tokens(answer))<=set(numeric_tokens(evidence))

def guards(question,translation,answer,evidence):
    from answer_evidence_v13 import english_type
    reasons=[];ty=english_type(translation)
    if re.search(r'\b(?:wace|wane|wani)\s+shekara\b',question,re.I):ty='year'
    if ty=='year' and not re.fullmatch(r'\d{4}',answer.strip()):reasons.append('year_question_requires_only_a_four_digit_year')
    if ty=='month' and not re.fullmatch(r'January|February|March|April|May|June|July|August|September|October|November|December',answer.strip(),re.I):reasons.append('month_question_requires_only_a_month')
    if ty=='quantity':
        # Counts must retain their local unit/object. This uses the question, never a gold answer.
        m=re.search(r'how many\s+(.+?)(?:\s+(?:are|is|were|was|do|does|did|have|has|can|in|of|on)\b|[?]|$)',translation,re.I)
        if m:
            from answer_release_v10 import stem,words,FUNCTION_WORDS
            objects={stem(w) for w in words(m.group(1)) if w not in FUNCTION_WORDS and not w.isdigit()}
            if not objects:reasons.append('count_object_is_unspecified')
            elif numeric_tokens(answer):
                found=False
                for n in re.finditer(r'(?<!\w)'+re.escape(answer.strip())+r'(?!\w)',evidence,re.I):
                    local=' '.join(re.findall(r'\w+',evidence[n.end():])[:5]);found=found or bool(objects&{stem(w) for w in words(local)})
                if not found:reasons.append('number_not_attached_to_counted_object')
    return reasons

def assess(item,row,score):
    p=row['parsed'];reasons=[]
    if p['abstain'] is True:return {'accepted':False,'reasons':['explicit_abstention'],'scores':score}
    if not row['contract_validation']['contract_valid'] or not p['citation_ids_valid'] or not p['evidence_quote']:reasons.append('invalid_contract_or_missing_citation')
    if score is None:reasons.append('missing_support_score')
    answer=p.get('answer_en','');binary=answer.strip().casefold() in {'yes','no'}
    if binary:
        from answer_release_v10 import binary_clause_guard
        if not score or not score['both_support_pass']:reasons.append('both_support_branches_required_for_binary')
        if not binary_clause_guard(p['question_translation'],answer,p['evidence_quote'])['pass']:reasons.append('binary_predicate_and_polarity_not_explicit')
        ha=p.get('answer','').strip().casefold().replace('’',"'")
        if (ha=='eh' and answer.casefold()=='no') or (ha=="a'a" and answer.casefold()=='yes'):reasons.append('bilingual_polarity_conflict')
    else:
        if not score or not score['either_support_pass']:reasons.append('both_support_scores_below_frozen_thresholds')
        if not literal_answer(answer,p['evidence_quote']):reasons.append('answer_or_signed_number_not_in_evidence')
        reasons.extend(guards(item['question'],p['question_translation'],answer,p['evidence_quote']))
    return {'accepted':not reasons,'reasons':list(dict.fromkeys(reasons)),'scores':score}

def prepare(phase):
    plan=load_plan(phase);saved=saved_rows(plan)
    if len(saved)!=plan['planned_requests']:raise ValueError('Generation phase incomplete')
    cases=[]
    for item in plan['requests']:
        row=saved[item['request_id']];p=row['parsed']
        if item['arm'] in CHECK_ARMS and p['abstain'] is False and p['answer_en'] and p['evidence_quote']:
            cases.append({'id':item['request_id'],'key':item['key'],'question':item['question'],'question_en':p['question_translation'],'answer_en':p['answer_en'],'evidence':p['evidence_quote'],'negative_control':item['negative_control'],'candidate_stage':phase})
    directory=OUT/('support_'+phase);put_rows(directory/'inputs.jsonl',cases)
    inputs=[Path(__file__),OUT/('plan_'+phase+'.json'),OUT/(phase+'_generation.jsonl'),OLD/'model.safetensors',OLD/'model_config.json',NEW/'model.safetensors',NEW/'model_config.json']
    put_json(directory/'config.json',{'policy':POLICY,'input_sha256':{p.relative_to(ROOT).as_posix():file_hash(p) for p in inputs},'cases':len(cases),'new_training':False});print(json.dumps({'phase':phase,'candidates_to_check':len(cases)}),flush=True)

def validate(phase):
    directory=OUT/('support_'+phase);cfg=read_json(directory/'config.json')
    for name,h in cfg['input_sha256'].items():
        if file_hash(ROOT/name)!=h:raise ValueError('Check input changed: '+name)
    return directory

def encode(phase):
    from fact_support_v1 import texts_for,no_other_model
    no_other_model();directory=validate(phase)
    if (directory/'embedding_manifest.json').exists():raise ValueError('Frozen encoding already exists')
    cases=read_records(directory/'inputs.jsonl');texts=sorted({t for c in cases for t in texts_for(c)+['query: '+c['question_en']]})
    import torch
    from transformers import AutoTokenizer,AutoModel
    torch.set_num_threads(4);modeldir=ROOT/'models/multilingual-e5-small';snapshot=read_json(ROOT/'results/e5_download.json')
    for r in snapshot['files']:
        if file_hash(modeldir/r['file'])!=r['sha256']:raise ValueError('E5 changed')
    if texts:
        tokenizer=AutoTokenizer.from_pretrained(modeldir,local_files_only=True,trust_remote_code=False);model=AutoModel.from_pretrained(modeldir,local_files_only=True,trust_remote_code=False,use_safetensors=True).eval();vectors=[]
        for i in range(0,len(texts),8):
            b=tokenizer(texts[i:i+8],max_length=256,truncation=True,padding=True,return_tensors='pt')
            with torch.inference_mode():h=model(**b).last_hidden_state;m=b['attention_mask'].unsqueeze(-1);v=torch.nn.functional.normalize((h*m).sum(1)/m.sum(1).clamp(min=1),p=2,dim=1)
            vectors.append(v.numpy().astype(np.float32))
        vectors=np.concatenate(vectors)
    else:vectors=np.empty((0,384),dtype=np.float32)
    with (directory/'embeddings.npy').open('xb') as f:np.save(f,vectors,allow_pickle=False)
    put_json(directory/'embedding_manifest.json',{'texts':texts,'sha256':file_hash(directory/'embeddings.npy'),'max_tokens':256,'encoder_revision':snapshot['revision'],'inputs_sha256':file_hash(directory/'inputs.jsonl')});print(json.dumps({'phase':phase,'encoded':len(texts)}),flush=True)

def infer(phase):
    from fact_support_v1 import features,network,no_other_model
    from fact_support_bilingual_v2 import bilingual_features
    from safetensors.torch import load_file
    import torch
    no_other_model();directory=validate(phase);torch.set_num_threads(4);m=read_json(directory/'embedding_manifest.json')
    if file_hash(directory/'embeddings.npy')!=m['sha256']:raise ValueError('Embedding integrity failed')
    cases=read_records(directory/'inputs.jsonl');v=np.load(directory/'embeddings.npy',allow_pickle=False);probs=[];thresholds=[]
    for modeldir,feature in [(OLD,features),(NEW,bilingual_features)]:
        state=load_file(str(modeldir/'model.safetensors'),device='cpu');net=network(state['mean'],state['scale']);net.load_state_dict(state);net.eval()
        with torch.inference_mode():p=torch.sigmoid(net(torch.tensor(feature(cases,m,v)))).numpy() if cases else np.asarray([])
        probs.append(p);thresholds.append(read_json(modeldir/'model_config.json')['selected']['threshold'])
    scores=[]
    for c,a,b in zip(cases,*probs,strict=True):
        pa=float(a)>=thresholds[0];pb=float(b)>=thresholds[1];scores.append({'id':c['id'],'native_probability':float(a),'bilingual_probability':float(b),'native_threshold':thresholds[0],'bilingual_threshold':thresholds[1],'either_support_pass':pa or pb,'both_support_pass':pa and pb,'assessment':'weak_model_support_not_human_fact'})
    put_rows(directory/'scores.jsonl',scores);plan=load_plan(phase);saved=saved_rows(plan);scoremap={r['id']:r for r in scores};decisions=[]
    for item in plan['requests']:
        if item['arm'] in CHECK_ARMS:decisions.append({'request_id':item['request_id'],'key':item['key'],'arm':item['arm'],'negative_control':item['negative_control'],**assess(item,saved[item['request_id']],scoremap.get(item['request_id']))})
    put_rows(directory/'assessments.jsonl',decisions);print(json.dumps({'phase':phase,'scored':len(scores),'accepted':sum(r['accepted'] for r in decisions),'rejected':sum(not r['accepted'] for r in decisions)}),flush=True)

def corrections():
    initial=load_plan('initial');saved=saved_rows(initial);checks={r['request_id']:r for r in read_records(OUT/'support_initial/assessments.jsonl')};items=[]
    for item in initial['requests']:
        check=checks.get(item['request_id'])
        if check is None or check['accepted']:continue
        nxt=copy.deepcopy(item);nxt['pipeline_parent_request_id']=item['request_id'];nxt['trigger_reasons']=check['reasons'];items.append(seal_item(nxt,initial['generation_config'],len(items)+1,'correction',{'answer_en':saved[item['request_id']]['parsed']['answer_en'],'reasons':check['reasons']}))
    plan={k:copy.deepcopy(v) for k,v in initial.items() if k not in ['requests','planned_requests','phase','created_at']};plan.update({'phase':'correction','requests':items,'planned_requests':len(items),'created_at':__import__('run_output_contract_v1').now()})
    for p in [Path(__file__),OUT/'support_initial/assessments.jsonl',OUT/'initial_generation.jsonl']:plan['input_sha256'][p.relative_to(ROOT).as_posix()]=file_hash(p)
    put_json(OUT/'plan_correction.json',plan);put_json(OUT/'plan_correction_seal.json',{'sha256':file_hash(OUT/'plan_correction.json')});print(json.dumps({'explicit_single_corrections':len(items),'same_top3':True,'gold_labels_used':False}),flush=True)

def finalize():
    initial=load_plan('initial');first=saved_rows(initial);correction=load_plan('correction');second=saved_rows(correction);checks={}
    from qa_v15 import verify_execution
    verify_execution(initial);verify_execution(correction)
    if len(first)!=initial['planned_requests'] or len(second)!=correction['planned_requests']:raise ValueError('Cannot finalize an incomplete phase')
    initial_by_id={r['request_id']:r for r in initial['requests']}
    for phase in ['initial','correction']:
        checks.update({r['request_id']:r for r in read_records(OUT/('support_'+phase)/'assessments.jsonl')})
    children={}
    for item in correction['requests']:
        parent=item['pipeline_parent_request_id']
        if parent in children:raise ValueError('More than one correction for a parent')
        if parent not in initial_by_id:raise ValueError('Unknown correction parent')
        if item['evidence']!=initial_by_id[parent]['evidence'] or item['evidence_spans']!=initial_by_id[parent]['evidence_spans']:raise ValueError('Correction changed its evidence')
        children[parent]=item
    decisions=[]
    for item in initial['requests']:
        row=first[item['request_id']];p=copy.deepcopy(row['parsed']);decision='raw_initial';selected=item['request_id'];check=checks.get(item['request_id']);child=children.get(item['request_id'])
        if item['arm'] in CHECK_ARMS:
            if check['accepted']:decision='retain_checked_initial'
            elif child and checks[child['request_id']]['accepted']:p=copy.deepcopy(second[child['request_id']]['parsed']);selected=child['request_id'];decision='accept_single_checked_correction'
            else:p.update(answer='',answer_en='',abstain=True,citations=[],evidence_id='ABSTAIN',evidence_quote='');selected=None;decision='abstain_no_checked_candidate'
        decisions.append({'key':item['key'],'question':item['question'],'arm':item['arm'],'cohort':item['cohort'],'negative_control':item['negative_control'],'initial_request_id':item['request_id'],'selected_request_id':selected,'decision':decision,'final':p,'correction_calls':int(child is not None),'initial_assessment':check,'correction_assessment':checks.get(child['request_id']) if child else None,'human_semantic_accuracy':None,'human_hallucination_label':'','human_hausa_quality_label':''})
    put_rows(OUT/'decisions.jsonl',decisions);put_json(OUT/'decision_seal.json',{'sha256':file_hash(OUT/'decisions.jsonl'),'reference_answers_opened_for_decisions':False,'rules':POLICY,'generation_calls':len(first)+len(second)});print(json.dumps({'decisions_saved_before_evaluation':len(decisions),'generation_calls':len(first)+len(second),'controls_refused':sum(r['negative_control'] and r['final']['abstain'] is True for r in decisions),'checked_answers':sum(r['arm'] in CHECK_ARMS and r['final']['abstain'] is False for r in decisions)}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','encode','infer','corrections','finalize']);p.add_argument('--phase',choices=['initial','correction'],default='initial');a=p.parse_args()
    if a.action in {'corrections','finalize'}:globals()[a.action]()
    else:globals()[a.action](a.phase)
