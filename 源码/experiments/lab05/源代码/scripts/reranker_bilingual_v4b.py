"""Contrastively learn a small additive bilingual correction while preserving E3 semantics."""
from __future__ import annotations
import os
os.environ['MKL_THREADING_LAYER']='SEQUENTIAL'
import json, urllib.request
import numpy as np
import torch
from safetensors.torch import save_file
from common import ROOT,read_json,read_records,write_json,write_jsonl,file_hash
from reranker_core import load_config,load_data,load_vectors,metrics,reranked_rows
from reranker_repair_v2 import density
from reranker_bilingual_v4 import lexical,docbank
NAME='reranker_bilingual_v4b_20261218'
OUT=ROOT/'results'/NAME

def train_base(x):
    present=(x[...,2:4].sum(-1)>0).any(-1,keepdims=True)
    return x[...,0]+np.where(present,1.,.5)*x[...,1]+.15*x[...,2]+.15*x[...,3]

def main():
    if OUT.exists():raise RuntimeError('Existing run is immutable')
    if (ROOT/'results/pilot_running.lock').exists():raise RuntimeError('Generation is active')
    if json.load(urllib.request.urlopen('http://127.0.0.1:11434/api/ps',timeout=5))['models']:raise RuntimeError('A model is resident')
    torch.set_num_threads(4);torch.manual_seed(20261218)
    train,dev,pool,corpus,audit=load_data();tq,dq,dv,manifest=load_vectors(load_config(),train,dev,corpus)
    parent=ROOT/'results/reranker_bilingual_v4_20261218';lex=read_json(parent/'lexicon.json');idf=read_json(parent/'idf.json');mined=read_records(parent/'mined.jsonl')
    cfg={'train':'179_Train_queries_173_Train_documents','negative_count':3,'loss':'InfoNCE_plus_L2_prior','temperature':.05,'epochs':60,'learning_rate':.002,'weight_bounds':[0,.12],'features':['translated_title','translated_text','character_title','character_text'],'anchor':'E3_guarded_frozen_trained_score','checkpoints':[20,40,60],'blend':[.25,.5,1.],'selection':'Dev_R3_then_MRR_then_R1_include_E3','test_evaluations':0,'human_labels':False}
    OUT.mkdir(parents=True);write_json(OUT/'config.json',cfg)
    ci={r['doc_id']:i for i,r in enumerate(corpus)};pi={r['doc_id']:i for i,r in enumerate(pool)};pv=dv[[ci[d['doc_id']] for d in pool]];pb=docbank(pool);rows=[]
    for m in mined:
        i=m['query_index'];r=train[i];ids=[r['gold_doc_id']]+[x['doc_id'] for x in m['negatives']];indices=[pi[x] for x in ids]
        ref=[j for j,q in enumerate(train) if q['split_group_id']!=r['split_group_id']]
        h=density(tq[ref],pv[indices],10);rows.append(np.column_stack([pv[indices]@tq[i],-h,lexical(r['question'],[pb[j] for j in indices],idf,lex)]))
    x=np.asarray(rows,dtype=np.float32);base=torch.tensor(train_base(x),dtype=torch.float32);xt=torch.tensor(x[...,4:])
    old=read_records(ROOT/'results/reranker_guard_v3_20261218/predictions.jsonl');original=read_records(ROOT/'results/retrieval_recovery_v1_20261217/predictions/density_k10.jsonl');oldmap={r['key']:r for r in old}
    cb=docbank(corpus);vx=[];vb=[]
    for r,b in zip(dev,original,strict=True):
        indices=[ci[d['doc_id']] for d in b['top20']];vx.append(lexical(r['question'],[cb[j] for j in indices],idf,lex)[:,2:])
        scores={d['doc_id']:d['reranker_score'] for d in oldmap[r['key']]['top20']};vb.append([scores[d['doc_id']] for d in b['top20']])
    vx=np.asarray(vx);vb=np.asarray(vb);w=torch.nn.Parameter(torch.zeros(4));optim=torch.optim.Adam([w],lr=.002)
    evaluations=[{'name':'E3','metrics':metrics(old),'weights':[0]*4}];rankings={'E3':old};history=[]
    for epoch in range(1,61):
        optim.zero_grad(set_to_none=True);scores=base+xt@w
        loss=torch.nn.functional.cross_entropy(scores/.05,torch.zeros(len(x),dtype=torch.long))+.01*(w/.12).square().sum()
        loss.backward();optim.step()
        with torch.no_grad():w.clamp_(0,.12)
        history.append({'epoch':epoch,'loss':float(loss.detach()),'weights':w.detach().tolist()})
        if epoch in cfg['checkpoints']:
            for blend in cfg['blend']:
                weights=w.detach().numpy()*blend;scores=vb+vx@weights;rr=reranked_rows(original,scores);name=f'E4b_epoch{epoch}_blend{blend}'
                rankings[name]=rr;evaluations.append({'name':name,'metrics':metrics(rr),'weights':weights.tolist()})
            print(json.dumps(history[-1]),flush=True)
    selected=max(evaluations,key=lambda r:(r['metrics']['hit_at_3_count'],r['metrics']['mrr'],r['metrics']['hit_at_1_count']))
    for name,rr in rankings.items():write_jsonl(OUT/'predictions'/f'{name}.jsonl',rr)
    write_jsonl(OUT/'predictions.jsonl',rankings[selected['name']]);write_json(OUT/'history.json',history)
    save_file({'weights':torch.tensor(selected['weights'],dtype=torch.float32)},str(OUT/'selected.safetensors'))
    write_json(OUT/'summary.json',{'status':'completed','selected':selected,'all_evaluations':evaluations,'cfg':cfg,'train_weak_negatives':537,'dev_reused':True,'test_evaluations':0})
    write_json(OUT/'sources.json',{str(p.relative_to(ROOT)):file_hash(p) for p in [parent/'lexicon.json',parent/'mined.jsonl',ROOT/'scripts/reranker_bilingual_v4b.py']})
    print(json.dumps({'selected':selected,'E3':evaluations[0]},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
