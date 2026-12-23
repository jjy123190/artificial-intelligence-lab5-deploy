"""Train a bounded bilingual residual reranker on three screened Train negatives."""
from __future__ import annotations
import os
os.environ['MKL_THREADING_LAYER']='SEQUENTIAL'
import re, math, json, hashlib, argparse, urllib.request
from collections import Counter, defaultdict
import numpy as np
import torch
from torch import nn
from safetensors.torch import save_file
from common import ROOT, read_json, read_records, write_json, write_jsonl, file_hash, normalize_answer
from reranker_core import load_config, load_data, load_vectors, mine_negatives, metrics, reranked_rows
from reranker_repair_v2 import build_idf, tokens, density
NAME='reranker_bilingual_v4_20261218'
OUT=ROOT/'results'/NAME
STOP=set('a an the is are was were be been being do does did of in on at to for from and or with by as what which who whom when where how many much year years month name number first can has have had it its this that there ever than most'.split())
FEATURES=['cosine','negative_density','native_title','native_text','translated_title','translated_text','character_title','character_text']

def words(s):
    return sorted(tokens(s))

def bilingual_lexicon(rows, rounds=18):
    pairs=[(words(r['question']),words(r['question_en'])) for r in rows]
    bank=defaultdict(set); freq=Counter()
    for hs,en in pairs:
        freq.update(hs)
        for h in hs: bank[h].update(en)
    table={h:{e:(4.0 if h==e else 1.0) for e in es} for h,es in bank.items()}
    for h,es in table.items():
        z=sum(es.values()); table[h]={e:v/z for e,v in es.items()}
    for _ in range(rounds):
        counts={h:defaultdict(float) for h in bank}
        for hs,es in pairs:
            for e in es:
                z=sum(table[h].get(e,0) for h in hs) or 1
                for h in hs: counts[h][e]+=table[h].get(e,0)/z
        for h,es in counts.items():
            z=sum(es.values()); table[h]={e:v/z for e,v in es.items()}
    return {'table':table,'frequency':dict(freq),'source_keys':[r['key'] for r in rows],'method':'IBM1_Train_question_pairs_only','weak_alignment':True}

def expansion(q,lex):
    result={}
    for h in words(q):
        candidates=sorted(lex['table'].get(h,{}).items(),key=lambda x:(-x[1],x[0]))[:2]
        for e,p in candidates:
            if p>=.18 and e not in STOP and not e.isdigit(): result[e]=max(result.get(e,0),float(p))
    return result

def docbank(docs):
    return [(set(words(d.get('title') or '')),set(words(d['text'])),d) for d in docs]

def lexical(q,bank,idf,lex):
    qt=set(words(q)); weights={t:idf['terms'].get(t,idf['unknown']) for t in qt}
    den=sum(weights.values()) or 1.; qt={t for t in qt if not t.isdigit()}
    ex=expansion(q,lex); ed=sum(p*idf['terms'].get(t,idf['unknown']) for t,p in ex.items()) or 1.
    # Character matches require an observed Hausa token; neither Dev translations nor labels enter.
    qchars={t:{t[i:i+3] for i in range(len(t)-2)} for t in qt if len(t)>=4}
    result=[]
    for title,text,_ in bank:
        native=[sum(weights[t] for t in qt&v)/den for v in (title,text)]
        translated=[sum(p*idf['terms'].get(t,idf['unknown']) for t,p in ex.items() if t in v)/ed for v in (title,text)]
        char=[]
        for dt in (title,text):
            # Only strong subword evidence contributes; exact word evidence is already separate.
            score=0.
            for t,tc in qchars.items():
                best=0.
                for d in dt:
                    if abs(len(t)-len(d))>2 or len(d)<4 or t==d: continue
                    dc={d[i:i+3] for i in range(len(d)-2)}
                    v=len(tc&dc)/max(1,len(tc|dc))
                    if v>=.45: best=max(best,v)
                score+=weights[t]*best
            char.append(score/den)
        result.append(native+translated+char)
    return np.asarray(result,dtype=np.float32)

class BilingualRanker(nn.Module):
    def __init__(self,mean,scale):
        super().__init__();self.register_buffer('mean',torch.as_tensor(mean));self.register_buffer('scale',torch.as_tensor(scale))
        self.net=nn.Sequential(nn.Linear(8,16),nn.Tanh(),nn.Linear(16,1))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def forward(self,x):
        base=x[...,0]+.5*x[...,1]
        return base+.18*torch.tanh(self.net((x-self.mean)/self.scale).squeeze(-1))

def main():
    if OUT.exists(): raise RuntimeError('New run directory must be unused; previous experiments are immutable')
    if (ROOT/'results/pilot_running.lock').exists(): raise RuntimeError('An experiment is active')
    if json.load(urllib.request.urlopen('http://127.0.0.1:11434/api/ps',timeout=5))['models']:raise RuntimeError('Unload Gemma before training')
    torch.set_num_threads(4);torch.manual_seed(20261218)
    train,dev,pool,corpus,audit=load_data(); tq,dq,dv,manifest=load_vectors(load_config(),train,dev,corpus)
    ci={r['doc_id']:i for i,r in enumerate(corpus)};pi={r['doc_id']:i for i,r in enumerate(pool)}
    pv=dv[[ci[r['doc_id']] for r in pool]]
    cfg={'seed':20261218,'epochs':60,'learning_rate':.004,'temperature':.05,'negative_count':3,'residual_bound':.18,'checkpoints':[10,30,60],'blend':[.5,1.0], 'selection':'Dev_R3_then_MRR_then_R1_include_frozen_E3','train_only':True,'test_evaluations':0,'features':FEATURES,'human_negative_labels':False,'encoder_loads':0,'generator_loads':0}
    OUT.mkdir(parents=True);write_json(OUT/'config.json',cfg)
    write_json(OUT/'source_hashes.json',{p:file_hash(ROOT/p) for p in ['data/train.jsonl','data/train_corpus.jsonl','data/dev.jsonl','data/corpus.jsonl','scripts/reranker_bilingual_v4.py']})
    lex=bilingual_lexicon(train);idf=build_idf(pool);write_json(OUT/'lexicon.json',lex);write_json(OUT/'idf.json',idf)
    mined,screen,skipped=mine_negatives(train,pool,tq,pv,3);write_jsonl(OUT/'negative_screening.jsonl',screen);write_jsonl(OUT/'mined.jsonl',mined)
    pb=docbank(pool);xb=[]
    for n,m in enumerate(mined):
        i=m['query_index']; r=train[i]; ids=[r['gold_doc_id']]+[x['doc_id'] for x in m['negatives']]; idx=[pi[x] for x in ids]
        ref=[j for j,t in enumerate(train) if t['split_group_id']!=r['split_group_id']]
        hub=density(tq[ref],pv[idx],10)
        xb.append(np.column_stack([pv[idx]@tq[i],-hub,lexical(r['question'],[pb[j] for j in idx],idf,lex)]))
    x=np.asarray(xb,dtype=np.float32);mean=x.reshape(-1,8).mean(0);scale=np.maximum(x.reshape(-1,8).std(0),.03)
    original=read_records(ROOT/'results/retrieval_recovery_v1_20261217/predictions/density_k10.jsonl')
    old=read_records(ROOT/'results/reranker_guard_v3_20261218/predictions.jsonl'); oldmap={r['key']:r for r in old}
    hub=density(tq,dv,10);cb=docbank(corpus);evalx=[];old_scores=[]
    for i,(r,b) in enumerate(zip(dev,original,strict=True)):
        assert r['key']==b['key'];idx=[ci[d['doc_id']] for d in b['top20']]
        evalx.append(np.column_stack([dv[idx]@dq[i],-hub[idx],lexical(r['question'],[cb[j] for j in idx],idf,lex)]))
        sm={d['doc_id']:d['reranker_score'] for d in oldmap[r['key']]['top20']};old_scores.append([sm[d['doc_id']] for d in b['top20']])
    vx=torch.tensor(np.asarray(evalx,dtype=np.float32));xt=torch.tensor(x);olds=np.asarray(old_scores)
    model=BilingualRanker(mean,scale);optim=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=.02)
    hist=[];evaluations=[{'name':'E3','metrics':metrics(old),'checkpoint':None,'blend':0}];allrows={'E3':old};snapshots={}
    for epoch in range(1,61):
        model.train();order=torch.randperm(len(x));losses=[]
        for start in range(0,len(order),32):
            b=order[start:start+32];optim.zero_grad(set_to_none=True);s=model(xt[b]);loss=nn.functional.cross_entropy(s/.05,torch.zeros(len(b),dtype=torch.long))
            anchor=(s-(xt[b,:,0]+.5*xt[b,:,1])).square().mean(); objective=loss+2*anchor
            objective.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);optim.step();losses.append(float(loss.detach()))
        hist.append({'epoch':epoch,'loss':sum(losses)/len(losses)})
        if epoch in cfg['checkpoints']:
            model.eval();state={k:v.detach().clone().contiguous() for k,v in model.state_dict().items()};snapshots[epoch]=state
            save_file(state,str(OUT/f'epoch_{epoch}.safetensors'))
            with torch.inference_mode():sc=model(vx).numpy()
            for blend in cfg['blend']:
                # Anchor to E3, retain unchanged Dprime top20; fixed alternatives chosen on Dev only.
                values=(1-blend)*olds+blend*sc; rr=reranked_rows(original,values);name=f'E4_epoch{epoch}_blend{blend}'
                allrows[name]=rr;evaluations.append({'name':name,'metrics':metrics(rr),'checkpoint':epoch,'blend':blend})
            print(json.dumps({'epoch':epoch,'loss':hist[-1]['loss'],'evaluations':evaluations[-2:]},ensure_ascii=False),flush=True)
    selected=max(evaluations,key=lambda r:(r['metrics']['hit_at_3_count'],r['metrics']['mrr'],r['metrics']['hit_at_1_count']))
    if selected['checkpoint']:save_file(snapshots[selected['checkpoint']],str(OUT/'selected.safetensors'))
    for name,rr in allrows.items():write_jsonl(OUT/'predictions'/f'{name}.jsonl',rr)
    write_jsonl(OUT/'predictions.jsonl',allrows[selected['name']]);write_json(OUT/'history.json',hist)
    summary={'status':'completed','config':cfg,'train_queries':len(mined),'weak_negatives':len(mined)*3,'skipped':skipped,'evaluations':evaluations,'selected':selected,'dev_reused':True,'test_evaluations':0,'human_semantic_metrics':'pending','no_new_model_downloads':True}
    write_json(OUT/'summary.json',summary)
    print(json.dumps(summary,ensure_ascii=False),flush=True)
if __name__=='__main__': main()
