"""Weakly supervised Q+A+evidence support verifier; BCE plus contrastive margin.
All parameter updates use Train. Dev synthetic cases calibrate thresholds, not human accuracy.
"""
from __future__ import annotations
import os
os.environ['MKL_THREADING_LAYER']='SEQUENTIAL'
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1';os.environ['TOKENIZERS_PARALLELISM']='false'
import argparse, json, re, hashlib, math, csv, urllib.request
from collections import Counter
from pathlib import Path
import numpy as np
from common import ROOT, read_json, read_records, write_json, write_jsonl, file_hash, normalize_answer, digest, question_type
NAME='fact_support_v1_20261218';OUT=ROOT/'results'/NAME

def no_other_model():
    if (ROOT/'results/pilot_running.lock').exists():raise RuntimeError('A generation experiment is active')
    if json.load(urllib.request.urlopen('http://127.0.0.1:11434/api/ps',timeout=5))['models']:raise RuntimeError('A model is resident')

def terms(s):return set(re.findall(r'[^\W_]+',normalize_answer(s)))

def snippets(text,maxchars=480):
    from answer_span_v4 import split_evidence
    return [s['text'] for s in split_evidence([{'text':text,'doc_id':'local','citation_id':'E1'}],maxchars)]

def gold_span(r):
    answer=r['answer_pivot'][0];chunks=snippets(r['gold_context_original'])
    hits=[s for s in chunks if normalize_answer(answer) in normalize_answer(s)]
    if hits:return hits[0]
    qt=terms(r['question']);return max(chunks,key=lambda s:len(qt&terms(s)))

def prepare():
    if OUT.exists():raise RuntimeError('Existing verifier version is immutable')
    train=read_records(ROOT/'data/train.jsonl');dev=read_records(ROOT/'data/dev.jsonl');pool=read_records(ROOT/'data/train_corpus.jsonl')
    excluded=set(read_json(ROOT/'results/answer_factored_v5_20261218/plan.json')['sample_keys'])
    cal=[];counts=Counter()
    for r in sorted(dev,key=lambda x:hashlib.sha256(('support-calibration-'+x['key']).encode()).hexdigest()):
        typ=question_type(r)
        if r['key'] not in excluded and counts[typ]<8:cal.append(r);counts[typ]+=1
    if len(cal)<32:
        chosen={r['key'] for r in cal}
        remaining=sorted((r for r in dev if r['key'] not in excluded and r['key'] not in chosen),key=lambda x:hashlib.sha256(('support-calibration-'+x['key']).encode()).hexdigest())
        cal.extend(remaining[:32-len(cal)])
    if len(cal)!=32:raise RuntimeError('Insufficient disjoint calibration rows')
    source=[r for r in train if r.get('eligible_native_supervision') and r['answer_pivot'] and r['native_aliases']]
    tq=np.load(ROOT/'results/reranker_v1_20261217/cache/train_queries.npy',allow_pickle=False);ti={r['key']:i for i,r in enumerate(train)}
    items=[];pairs=[]
    for split,rows in [('train',source),('calibration',cal)]:
        for r in rows:
            a=r['answer_pivot'][0];e=gold_span(r);natives=r['native_aliases'];group=[]
            def add(q,ans,ev,label,kind,source_key=None):
                obj={'id':digest({'root':r['key'],'kind':kind,'q':q,'a':ans,'e':ev}),'root_key':r['key'],'split':split,'group':r['split_group_id'],'question':q,'answer_en':ans,'evidence':ev,'weak_label':label,'kind':kind,'label_status':'source_gold_weak_support' if label else 'synthetic_not_human_verified','human_support_label':'','human_notes':'','negative_source_key':source_key}
                items.append(obj);group.append(obj['id'])
            add(r['question'],a,e,1,'source_gold')
            alt=[s for s in source if s['split_group_id']!=r['split_group_id'] and question_type(s)==question_type(r) and s['answer_pivot'] and normalize_answer(s['answer_pivot'][0]) not in normalize_answer(r['gold_context_original'])]
            if not alt:alt=[s for s in source if s['split_group_id']!=r['split_group_id'] and normalize_answer(s['answer_pivot'][0]) not in normalize_answer(r['gold_context_original'])]
            alt.sort(key=lambda s:hashlib.sha256((r['key']+s['key']).encode()).hexdigest());other=alt[0]
            add(r['question'],other['answer_pivot'][0],e,0,'same_type_answer_swap',other['key'])
            if a.casefold() in {'yes','no'}:wrong='no' if a.casefold()=='yes' else 'yes'
            else:
                candidates=re.findall(r'(?<!\w)[−-]?\d[\d,.]*(?:\s*%|\s*°C)?',e) if re.search(r'\d',a) else re.findall(r'\b[A-Z][A-Za-z]+(?:\s+(?:[A-Z][A-Za-z]+|of|the)){0,3}',e)
                candidates=[v.strip() for v in candidates if len(v.strip())>1 and normalize_answer(v) not in {normalize_answer(x) for x in r['answer_pivot']} and normalize_answer(a) not in normalize_answer(v) and normalize_answer(v) not in normalize_answer(a)]
                wrong=candidates[-1] if candidates else other['answer_pivot'][0]
            add(r['question'],wrong,e,0,'same_span_wrong_relation_or_value',r['key'])
            foreign=next(p for p in pool if p['doc_id']!=r['gold_doc_id'] and not any(normalize_answer(x) in normalize_answer(p['text']) for x in r['answer_pivot']+natives if normalize_answer(x)))
            add(r['question'],a,snippets(foreign['text'])[0],0,'unrelated_training_evidence',foreign['doc_id'])
            # A same-evidence answer under a different relation is deliberately a hard weak negative.
            qs=[s for s in source if s['split_group_id']!=r['split_group_id'] and normalize_answer(s['answer_pivot'][0])!=normalize_answer(a)]
            if split=='train':qs.sort(key=lambda s:-float(tq[ti[r['key']]]@tq[ti[s['key']]]))
            else:qs.sort(key=lambda s:hashlib.sha256((r['key']+s['key']+'q').encode()).hexdigest())
            add(qs[0]['question'],a,e,0,'different_question_same_evidence',qs[0]['key'])
            pairs.append({'root_key':r['key'],'split':split,'ids':group})
    OUT.mkdir(parents=True)
    write_jsonl(OUT/'weak_cases.jsonl',items);write_jsonl(OUT/'groups.jsonl',pairs)
    cfg={'train_queries':len(source),'calibration_queries':len(cal),'calibration_keys':[r['key'] for r in cal],'calibration_disjoint_from_generation36':True,'training_split':'train','parameter_selection':'Dev_synthetic_support_calibration_only','loss':'BCEWithLogits(pos_weight=4) + 0.5*mean(relu(0.5 - s_pos + s_neg))','human_metrics':False,'negative_status':'weak_synthetic_not_human_verified','test_evaluations':0,'max_correction_calls':1,'encoder':'existing_frozen_multilingual_e5_small_local_only','checkpoints':[10,30,60],'seed':20261218,'threshold_policy':'min_FPR_subject_to_TPR_ge_.8_then_balanced_accuracy','limitations':['Synthetic negatives may include unlabeled alternatives.','Positive source QA labels do not constitute human span-level support annotation.','A support score is not proof of factual correctness.']}
    write_json(OUT/'config.json',cfg)
    with (OUT/'human_review_pending.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
    print(json.dumps({'prepared_cases':len(items),'train_groups':len(source),'calibration_groups':len(cal)}),flush=True)

def texts_for(case):
    return ['query: '+case['question']+' Answer: '+case['answer_en'],'passage: '+case['evidence']]

def generation_cases():
    p=ROOT/'results/answer_grounded_v6_20261218/generation.jsonl'
    if not p.exists():return []
    rows=read_records(p);result=[]
    for r in rows:
        a=r['parsed']
        if a['abstain'] is False and a.get('answer_en') and a['evidence_quote']:
            result.append({'id':r['request_id'],'question':next(q['question'] for q in read_records(ROOT/'data/pilot_dev.jsonl') if q['key']==r['key']),'answer_en':a['answer_en'],'evidence':a['evidence_quote'],'key':r['key'],'human_support_label':''})
    return result

def encode():
    no_other_model()
    if (OUT/'embedding_manifest.json').exists():raise RuntimeError('Frozen encoding already exists')
    import torch
    from transformers import AutoTokenizer,AutoModel
    cfg=read_json(ROOT/'configs/reranker_v1.json');model_dir=ROOT/cfg['encoder']['model_dir'];lock=read_json(ROOT/'configs/e5_model_lock.json');snap=read_json(ROOT/'results/e5_download.json')
    if not snap['complete'] or snap['revision']!=lock['revision']:raise RuntimeError('Encoder lock mismatch')
    for rec in snap['files']:
        if file_hash(model_dir/rec['file'])!=rec['sha256']:raise RuntimeError('Encoder files changed')
    cases=read_records(OUT/'weak_cases.jsonl');inference=generation_cases();write_jsonl(OUT/'generation_inputs.jsonl',inference)
    teacher_rows=read_records(ROOT/'data/train.jsonl')
    teacher_texts=['query: '+r['question_en'] for r in teacher_rows]
    texts=sorted({t for c in cases+inference for t in texts_for(c)}|set(teacher_texts))
    torch.set_num_threads(4)
    tokenizer=AutoTokenizer.from_pretrained(model_dir,local_files_only=True,trust_remote_code=False)
    model=AutoModel.from_pretrained(model_dir,local_files_only=True,trust_remote_code=False,use_safetensors=True).eval().to('cpu')
    for p in model.parameters():p.requires_grad_(False)
    vectors=[]
    for start in range(0,len(texts),12):
        batch=tokenizer(texts[start:start+12],max_length=256,truncation=True,padding=True,return_tensors='pt')
        with torch.inference_mode():
            h=model(**batch).last_hidden_state;m=batch['attention_mask'].unsqueeze(-1);v=(h*m).sum(1)/m.sum(1).clamp(min=1);v=torch.nn.functional.normalize(v,p=2,dim=1)
        vectors.append(v.numpy().astype(np.float32))
        if start%120==0:print(json.dumps({'encoded':min(start+12,len(texts)),'total':len(texts)}),flush=True)
    np.save(OUT/'embeddings.npy',np.concatenate(vectors),allow_pickle=False)
    write_json(OUT/'embedding_manifest.json',{'texts':texts,'encoder':lock,'files':{'embeddings.npy':file_hash(OUT/'embeddings.npy')},'max_tokens':256,'teacher_source_keys':[r['key'] for r in teacher_rows],'teacher_texts':teacher_texts,'case_sha256':file_hash(OUT/'weak_cases.jsonl'),'generation_sha256':file_hash(OUT/'generation_inputs.jsonl')})
    del model,tokenizer
    print('Frozen encoder saved; process exits before verifier training.',flush=True)

def lexical_features(c):
    q=terms(c['question']);a=terms(c['answer_en']);e=terms(c['evidence']);nums=set(re.findall(r'\d[\d,.]*',c['answer_en']));enums=set(re.findall(r'\d[\d,.]*',c['evidence']))
    boolean=c['answer_en'].casefold() in {'yes','no'}
    words=re.findall(r'\w+',normalize_answer(c['question']))
    # Native question form is observed directly, without a reference English question.
    wh=any(w in {'wane','wace','wanene','menene','nawa','yaushe','ina'} for w in words)
    overlap=len(q&e)/max(1,len(q));matches=[]
    for s in re.split(r'(?<=[.!?])\s+',c['evidence']):
        if normalize_answer(c['answer_en']) in normalize_answer(s):matches.append(len(q&terms(s))/max(1,len(q)))
    return [float(bool(a) and normalize_answer(c['answer_en']) in normalize_answer(c['evidence'])),len(a&e)/max(1,len(a)),overlap,float(boolean),float(boolean and wh),len(nums&enums)/max(1,len(nums)),max(matches,default=0.),min(len(a)/8,1.),float(not c['evidence'].strip())]

def features(cases,manifest,vec):
    lookup={t:i for i,t in enumerate(manifest['texts'])};result=[]
    for c in cases:
        qt,et=texts_for(c);q=vec[lookup[qt]];e=vec[lookup[et]]
        # Joint bilingual Q+A encoding must agree with the selected evidence, beyond answer occurrence.
        result.append(np.concatenate([q*e,np.abs(q-e),np.asarray([float(q@e)]+lexical_features(c),dtype=np.float32)]))
    return np.asarray(result,dtype=np.float32)

def network(mean,scale):
    import torch
    class SupportNet(torch.nn.Module):
        def __init__(self):
            super().__init__();self.register_buffer('mean',torch.as_tensor(mean));self.register_buffer('scale',torch.as_tensor(scale));self.net=torch.nn.Sequential(torch.nn.Linear(len(mean),32),torch.nn.Tanh(),torch.nn.Dropout(.15),torch.nn.Linear(32,1))
        def forward(self,x):return self.net((x-self.mean)/self.scale).squeeze(-1)
    return SupportNet()

def train_model():
    no_other_model()
    if (OUT/'model.safetensors').exists():raise RuntimeError('Model already trained')
    import torch
    from safetensors.torch import save_file
    torch.set_num_threads(4);torch.manual_seed(20261218)
    manifest=read_json(OUT/'embedding_manifest.json');vec=np.load(OUT/'embeddings.npy',allow_pickle=False)
    if file_hash(OUT/'embeddings.npy')!=manifest['files']['embeddings.npy']:raise RuntimeError('Embedding drift')
    cases=read_records(OUT/'weak_cases.jsonl');arr=features(cases,manifest,vec);train=[i for i,c in enumerate(cases) if c['split']=='train'];cal=[i for i,c in enumerate(cases) if c['split']=='calibration']
    x=arr[train].reshape(-1,5,arr.shape[-1]);vx=torch.tensor(arr[cal]);y=torch.tensor([c['weak_label'] for c in cases if c['split']=='calibration'],dtype=torch.float32)
    mean=x.reshape(-1,arr.shape[-1]).mean(0);scale=np.maximum(x.reshape(-1,arr.shape[-1]).std(0),.01);model=network(mean,scale);optim=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.05)
    xt=torch.tensor(x);target=torch.zeros(len(x),5);target[:,0]=1;history=[];candidates=[];states={}
    for epoch in range(1,61):
        model.train();order=torch.randperm(len(x));losses=[]
        for start in range(0,len(order),24):
            b=order[start:start+24];optim.zero_grad(set_to_none=True);s=model(xt[b]);bce=torch.nn.functional.binary_cross_entropy_with_logits(s,target[b],pos_weight=torch.tensor(4.));contrast=torch.relu(.5-s[:,0:1]+s[:,1:]).mean();loss=bce+.5*contrast
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optim.step();losses.append(float(loss.detach()))
        history.append({'epoch':epoch,'loss':sum(losses)/len(losses)})
        if epoch in (10,30,60):
            model.eval()
            with torch.inference_mode():p=torch.sigmoid(model(vx)).numpy()
            states[epoch]={k:v.detach().clone().contiguous() for k,v in model.state_dict().items()}
            for threshold in np.arange(.1,.91,.05):
                pred=p>=threshold;gold=y.numpy()>0;tp=int((pred&gold).sum());fp=int((pred&~gold).sum());tpr=tp/int(gold.sum());fpr=fp/int((~gold).sum())
                candidates.append({'epoch':epoch,'threshold':round(float(threshold),2),'tp':tp,'fp':fp,'positive_n':int(gold.sum()),'negative_n':int((~gold).sum()),'TPR':tpr,'FPR':fpr,'balanced_accuracy':(tpr+1-fpr)/2})
            print(json.dumps(history[-1]),flush=True)
    eligible=[c for c in candidates if c['TPR']>=.8];selected=max(eligible or candidates,key=lambda r:(-r['FPR'],r['balanced_accuracy'],r['TPR']))
    save_file(states[selected['epoch']],str(OUT/'model.safetensors'));model.load_state_dict(states[selected['epoch']]);model.eval()
    with torch.inference_mode():p=torch.sigmoid(model(vx)).numpy()
    for c,prob in zip([cases[i] for i in cal],p):c['support_probability']=float(prob);c['predicted_supported']=bool(prob>=selected['threshold'])
    write_jsonl(OUT/'calibration_predictions.jsonl',[cases[i] for i in cal]);write_json(OUT/'history.json',history)
    write_json(OUT/'model_config.json',{'input_dim':len(mean),'hidden':32,'selected':selected,'all_calibration_operating_points':candidates,'threshold_status':'calibrated_on_weak_synthetic_Dev_only','loss':'BCE_support_plus_contrastive_margin','human_semantic_accuracy':None,'human_hallucination_rate':None,'test_evaluations':0})
    inference=read_records(OUT/'generation_inputs.jsonl');ix=torch.tensor(features(inference,manifest,vec))
    with torch.inference_mode():prob=torch.sigmoid(model(ix)).numpy()
    for c,p in zip(inference,prob):c.update({'support_probability':float(p),'threshold':selected['threshold'],'action':'accept' if p>=selected['threshold'] else 'correct_once','semantic_support':'weak_model_assessment_not_human_fact'})
    write_jsonl(OUT/'generation_scores.jsonl',inference)
    print(json.dumps({'selected':selected,'generated_answers_scored':len(inference),'corrections_requested':sum(c['action']=='correct_once' for c in inference),'human_metrics':'pending'},ensure_ascii=False),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','encode','train']);a=p.parse_args();{'prepare':prepare,'encode':encode,'train':train_model}[a.stage]()
if __name__=='__main__':main()
