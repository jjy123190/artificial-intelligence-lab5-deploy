"""A train-only bilingual query adapter used as a bounded residual reranker."""
from __future__ import annotations
import os
os.environ['MKL_THREADING_LAYER']='SEQUENTIAL'
import json,urllib.request
import numpy as np
import torch
from torch import nn
from safetensors.torch import save_file
from common import ROOT,read_json,read_records,write_json,write_jsonl,file_hash
from reranker_core import load_data,load_vectors,load_config,metrics,reranked_rows
from reranker_repair_v2 import density
from reranker_bilingual_v4 import lexical,docbank
from reranker_bilingual_v4b import train_base
NAME='reranker_aligned_v5_20261218';OUT=ROOT/'results'/NAME
class QueryAdapter(nn.Module):
    def __init__(self,language_shift):
        super().__init__();self.down=nn.Linear(384,8,bias=False);self.up=nn.Linear(8,384,bias=False);nn.init.zeros_(self.up.weight);self.bias=nn.Parameter(torch.tensor(language_shift,dtype=torch.float32))
    def forward(self,q):return nn.functional.normalize(q+self.bias+self.up(self.down(q)),dim=-1)
def main():
    if OUT.exists():raise RuntimeError('Existing version is immutable')
    if (ROOT/'results/pilot_running.lock').exists():raise RuntimeError('A generator is active')
    if json.load(urllib.request.urlopen('http://127.0.0.1:11434/api/ps',timeout=5))['models']:raise RuntimeError('A model is resident')
    torch.set_num_threads(4);torch.manual_seed(20261218)
    train,dev,pool,corpus,audit=load_data();tq,dq,dv,cache=load_vectors(load_config(),train,dev,corpus)
    enc=ROOT/'results/fact_support_v1_20261218';meta=read_json(enc/'embedding_manifest.json');v=np.load(enc/'embeddings.npy',allow_pickle=False)
    if file_hash(enc/'embeddings.npy')!=meta['files']['embeddings.npy']:raise RuntimeError('Embedding changed')
    if meta['teacher_source_keys']!=[r['key'] for r in train]:raise RuntimeError('Teacher must contain Train only')
    lookup={t:i for i,t in enumerate(meta['texts'])};en=v[[lookup['query: '+r['question_en']] for r in train]]
    parent=ROOT/'results/reranker_bilingual_v4_20261218';lex=read_json(parent/'lexicon.json');idf=read_json(parent/'idf.json');mined=read_records(parent/'mined.jsonl')
    ci={d['doc_id']:i for i,d in enumerate(corpus)};pi={d['doc_id']:i for i,d in enumerate(pool)};pv=dv[[ci[d['doc_id']] for d in pool]];pb=docbank(pool)
    xx=[];dd=[];qi=[]
    for m in mined:
        i=m['query_index'];r=train[i];ids=[r['gold_doc_id']]+[x['doc_id'] for x in m['negatives']];idx=[pi[x] for x in ids];ref=[j for j,s in enumerate(train) if s['split_group_id']!=r['split_group_id']]
        h=density(tq[ref],pv[idx],10);xx.append(np.column_stack([pv[idx]@tq[i],-h,lexical(r['question'],[pb[j] for j in idx],idf,lex)]));dd.append(pv[idx]);qi.append(i)
    base=torch.tensor(train_base(np.asarray(xx,dtype=np.float32)),dtype=torch.float32);docs=torch.tensor(np.asarray(dd));qs=torch.tensor(tq[qi]);teacher=torch.tensor(en[qi]);allteacher=torch.tensor(en);native=torch.tensor(tq)
    old=read_records(ROOT/'results/reranker_guard_v3_20261218/predictions.jsonl');upstream=read_records(ROOT/'results/retrieval_recovery_v1_20261217/predictions/density_k10.jsonl');oldmap={r['key']:r for r in old};evaldocs=[];evalbase=[]
    for r,b in zip(dev,upstream,strict=True):
        idx=[ci[x['doc_id']] for x in b['top20']];evaldocs.append(dv[idx]);sc={x['doc_id']:x['reranker_score'] for x in oldmap[r['key']]['top20']};evalbase.append([sc[d['doc_id']] for d in b['top20']])
    evaldocs=np.asarray(evaldocs);evalbase=np.asarray(evalbase);shift=en.mean(0)-tq.mean(0);model=QueryAdapter(shift);optim=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.1)
    cfg={'rank':8,'frozen_encoder':True,'bilingual_teacher':'179_Train_English_questions_only','train_negative_pool':'173_Train_documents_3_screened_per_query','loss':'document_InfoNCE + .25*bilingual_pair_InfoNCE + 2*adapter_L2','epochs':30,'checkpoints':[0,10,30],'blend':[.25,.5,1.],'selection':'Dev_R3_then_MRR_then_R1_include_E3','seed':20261218,'test_evaluations':0}
    OUT.mkdir(parents=True);write_json(OUT/'config.json',cfg)
    rankings={'E3':old};evals=[{'name':'E3','epoch':None,'blend':0.,'metrics':metrics(old)}];history=[];states={}
    for epoch in range(31):
        if epoch:
            model.train();optim.zero_grad(set_to_none=True);adapt=model(qs);delta=torch.einsum('bd,bkd->bk',adapt-qs,docs)
            dl=nn.functional.cross_entropy((base+delta)/.05,torch.zeros(len(qs),dtype=torch.long))
            pair=adapt@allteacher.T/.05
            # Exclude other questions in the same source group from bilingual negatives.
            for n,i in enumerate(qi):
                for j,r in enumerate(train):
                    if j!=i and r['split_group_id']==train[i]['split_group_id']:pair[n,j]=-1e6
            bl=nn.functional.cross_entropy(pair,torch.tensor(qi));reg=(adapt-qs).square().sum(-1).mean();loss=dl+.25*bl+2*reg
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);optim.step();history.append({'epoch':epoch,'loss':float(loss.detach()),'document_nce':float(dl.detach()),'bilingual_nce':float(bl.detach())})
        if epoch in cfg['checkpoints']:
            model.eval();states[epoch]={k:v.detach().clone().contiguous() for k,v in model.state_dict().items()};save_file(states[epoch],str(OUT/f'epoch_{epoch}.safetensors'))
            with torch.inference_mode():aq=model(torch.tensor(dq)).numpy()
            delta=np.einsum('bd,bkd->bk',aq-dq,evaldocs)
            for blend in cfg['blend']:
                name=f'E5_epoch{epoch}_blend{blend}';rr=reranked_rows(upstream,evalbase+blend*delta);rankings[name]=rr;evals.append({'name':name,'epoch':epoch,'blend':blend,'metrics':metrics(rr)})
            print(json.dumps({'epoch':epoch,'evaluation':evals[-3:]}),flush=True)
    selected=max(evals,key=lambda x:(x['metrics']['hit_at_3_count'],x['metrics']['mrr'],x['metrics']['hit_at_1_count']))
    for name,rr in rankings.items():write_jsonl(OUT/'predictions'/f'{name}.jsonl',rr)
    write_jsonl(OUT/'predictions.jsonl',rankings[selected['name']]);write_json(OUT/'history.json',history)
    if selected['epoch'] is not None:save_file(states[selected['epoch']],str(OUT/'selected.safetensors'))
    write_json(OUT/'summary.json',{'status':'completed','selected':selected,'all_evaluations':evals,'config':cfg,'dev_reused':True,'test_evaluations':0})
    print(json.dumps({'selected':selected}),flush=True)
if __name__=='__main__':main()
