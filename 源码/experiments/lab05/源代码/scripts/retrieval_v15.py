"""Same-document monolingual Hausa RAG B plus frozen cross-lingual retrieval comparisons."""
from __future__ import annotations
import os
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',USE_TF='0',MKL_THREADING_LAYER='SEQUENTIAL')
import json,time,re,math
from collections import Counter
from pathlib import Path
import numpy as np
from common import ROOT,read_json,read_records,file_hash,digest
from translation_v15 import OUT as MT,put_json,put_rows
from resources import ResourceSampler
OUT=ROOT/'results/retrieval_v15_20261218'

def bm25_rankings(corpus,questions):
    """Fixed positive-IDF BM25, no fitted parameters, using only machine-translated queries."""
    tokenize=lambda x:re.findall(r'[^\W_]+',x.casefold(),re.UNICODE)
    docs=[Counter(tokenize(r['text'])) for r in corpus];lengths=[sum(d.values()) for d in docs];mean=sum(lengths)/len(docs);freq=Counter(t for d in docs for t in d);n=len(docs);rankings=[]
    for q in questions:
        terms=set(tokenize(q['translation']));scores=[]
        for d,size in zip(docs,lengths,strict=True):
            value=0.0
            for term in terms:
                tf=d.get(term,0)
                if tf:value+=math.log(1+(n-freq[term]+0.5)/(freq[term]+0.5))*tf*2.2/(tf+1.2*(0.25+0.75*size/mean))
            scores.append(value)
        order=sorted(range(n),key=lambda i:(-scores[i],corpus[i]['doc_id']))
        rankings.append({'key':q['key'],'top20':[{'doc_id':corpus[i]['doc_id'],'score':scores[i]} for i in order[:20]],'all_doc_order':[corpus[i]['doc_id'] for i in order]})
    return rankings

def main():
    source=read_records(ROOT/'data/corpus.jsonl');corpus=read_records(MT/'corpus_ha_final.jsonl');public=read_records(MT/'dev_public.jsonl')
    if [r['doc_id'] for r in source]!=[r['doc_id'] for r in corpus]:raise ValueError('Corpus B IDs/order drift')
    cache=ROOT/'results/reranker_v1_20261217/cache';manifest=read_json(cache/'manifest.json')
    if manifest['dev_query_keys']!=[r['key'] for r in public] or manifest['corpus_doc_ids']!=[r['doc_id'] for r in source]:raise ValueError('Frozen query cache identity mismatch')
    if file_hash(cache/'dev_queries.npy')!=manifest['files']['dev_queries.npy']:raise ValueError('Query vectors changed')
    queries=np.load(cache/'dev_queries.npy',allow_pickle=False)
    spec={'condition':'B_ordinary_monolingual_Hausa_RAG','query_language':'Hausa','evidence_language':'Hausa_MT','same_source_documents':705,'same_doc_ids':True,'encoder':'frozen multilingual-e5-small','prefixes':['query: ','passage: '],'pooling':'mask_mean_L2','max_length':512,'batch_size':4,'device':'cpu','reranker':False,'question_translation_used_for_retrieval':False,'corpus_sha256':file_hash(MT/'corpus_ha_final.jsonl'),'native_query_vectors_sha256':file_hash(cache/'dev_queries.npy'),'code_sha256':file_hash(Path(__file__)),'test_qa_opened':False}
    spec['C_translation_BM25']={'query_source':'fixed NLLB Hausa-to-English translations','k1':1.2,'b':0.75,'idf':'log(1+(N-df+0.5)/(df+0.5))','document_field':'text','tokenization':'Unicode words, lowercase','stop_words':False,'tuning':False,'translation_sha256':file_hash(MT/'question_translations.jsonl')}
    put_json(OUT/'config.json',spec)
    vector_path=OUT/'ha_corpus.npy';meta_path=OUT/'embedding_manifest.json'
    if vector_path.exists() or meta_path.exists():
        meta=read_json(meta_path)
        if file_hash(vector_path)!=meta['sha256']:raise ValueError('Hausa vectors changed')
        vectors=np.load(vector_path,allow_pickle=False)
    else:
        import torch
        from transformers import AutoModel,AutoTokenizer
        lock=read_json(ROOT/'results/e5_download.json');modeldir=ROOT/'models/multilingual-e5-small'
        for r in lock['files']:
            if file_hash(modeldir/r['file'])!=r['sha256']:raise ValueError('Encoder changed')
        torch.set_num_threads(4);start=time.perf_counter()
        with ResourceSampler(gpu=False,interval=2) as monitor:
            tokenizer=AutoTokenizer.from_pretrained(modeldir,local_files_only=True,trust_remote_code=False);model=AutoModel.from_pretrained(modeldir,local_files_only=True,trust_remote_code=False,use_safetensors=True).eval()
            vectors=[];truncated=[]
            for i in range(0,len(corpus),4):
                batchrows=corpus[i:i+4];texts=['passage: '+r['text'] for r in batchrows]
                for r,t in zip(batchrows,texts,strict=True):
                    tokens=tokenizer(t,truncation=False,return_attention_mask=False)['input_ids']
                    if len(tokens)>512:truncated.append({'doc_id':r['doc_id'],'tokens':len(tokens)})
                batch=tokenizer(texts,max_length=512,truncation=True,padding=True,return_tensors='pt')
                with torch.inference_mode():
                    h=model(**batch).last_hidden_state;m=batch['attention_mask'].unsqueeze(-1);v=torch.nn.functional.normalize((h*m).sum(1)/m.sum(1).clamp(min=1),p=2,dim=1)
                    vectors.append(v.numpy().astype(np.float32))
                if i%100==0:print(json.dumps({'encoded_Hausa_documents':min(i+4,len(corpus)),'total':len(corpus)}),flush=True)
            vectors=np.concatenate(vectors)
        with vector_path.open('xb') as f:np.save(f,vectors,allow_pickle=False)
        put_json(meta_path,{'sha256':file_hash(vector_path),'encoder_revision':lock['revision'],'config_sha256':file_hash(OUT/'config.json'),'doc_ids':[r['doc_id'] for r in corpus],'truncated_documents':truncated,'wall_s':time.perf_counter()-start,'resources':monitor.summary()})
    if vectors.shape!=(705,384) or not np.isfinite(vectors).all():raise ValueError('Invalid embeddings')
    ids=[r['doc_id'] for r in corpus];rankings=[]
    for q,vector in zip(public,queries,strict=True):
        score=vectors@vector;order=sorted(range(len(ids)),key=lambda i:(-float(score[i]),ids[i]));rankings.append({'key':q['key'],'top20':[{'doc_id':ids[i],'score':float(score[i])} for i in order[:20]],'all_doc_order':[ids[i] for i in order]})
    put_rows(OUT/'B_rankings.jsonl',rankings)
    translated_questions=read_records(MT/'question_translations.jsonl')
    if [r['key'] for r in translated_questions]!=[r['key'] for r in public]:raise ValueError('English query order mismatch')
    c_rankings=bm25_rankings(source,translated_questions);put_rows(OUT/'C_rankings.jsonl',c_rankings)
    # Evaluation labels only after all rankings have been saved.
    gold={r['key']:r['gold_doc_id'] for r in read_records(ROOT/'data/dev.jsonl')};summaries={};rows=[]
    b=[]
    for r in rankings:
        rank=r['all_doc_order'].index(gold[r['key']])+1;b.append({'key':r['key'],'gold_rank':rank,'top20':r['top20']})
    put_rows(OUT/'B_predictions.jsonl',b)
    c=[{'key':r['key'],'gold_rank':r['all_doc_order'].index(gold[r['key']])+1,'top20':r['top20']} for r in c_rankings]
    put_rows(OUT/'C_predictions.jsonl',c)
    sources={'B_monolingual':b,'C_translation_BM25':c,'D_crosslingual_E5':read_records(ROOT/'results/retrieval_recovery_v1_20261217/predictions/baseline_e5.jsonl'),'Dprime_density':read_records(ROOT/'results/retrieval_recovery_v1_20261217/predictions/density_k10.jsonl'),'E_R5':read_records(ROOT/'results/reranker_aligned_v5_20261218/predictions.jsonl')}
    sample=set(read_json(MT/'sample_lock.json')['keys'])
    for name,data in sources.items():
        summaries[name]={}
        for scope,subset in [('all_Dev196',data),('new_generation_Dev12',[r for r in data if r['key'] in sample])]:
            n=len(subset);summaries[name][scope]={'n':n,**{f'recall_at_{k}':sum(r['gold_rank']<=k for r in subset)/n for k in [1,3,20]},**{f'hit_at_{k}':sum(r['gold_rank']<=k for r in subset) for k in [1,3,20]}}
    put_json(OUT/'summary.json',{'retrieval':summaries,'generation_implied':False,'independent_test':False,'test_evaluations':0,'B_translation_quality':'unreviewed fixed machine translation; read corpus_summary_final.json for warnings'})
    print(json.dumps(summaries),flush=True)
if __name__=='__main__':main()
