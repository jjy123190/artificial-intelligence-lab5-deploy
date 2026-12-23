"""Fixed A/B supplement: public queries only, frozen inference, scoring in a separate script."""
import argparse,os,subprocess,sys,time,math
from pathlib import Path
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',USE_TF='0',MKL_THREADING_LAYER='SEQUENTIAL')
from runtime_support import *
from frozen_eval import metric,annotate
EXP=ROOT/'实验'
S15=HERE.parent/'阶段十五类型约束短答_20261222'
S16=HERE.parent/'阶段十六冻结验证测试_20261222'
ARMS=['A_native','B_monolingual']
COUNTS={'train':179,'test':299}
CACHE=EXP/'results/reranker_v1_20261217/cache'
RET=EXP/'results/retrieval_v15_20261218'
CORPUS=EXP/'results/translation_v15_20261218/corpus_ha_final.jsonl'
def verify():
 lock=readj(HERE/'freeze.json')
 for name,h in lock['files'].items():assert sha(ROOT/name)==h,('frozen file changed',name)
 return lock

def prepare():
 if (HERE/'freeze.json').exists():verify();return
 public_train=[{k:r[k] for k in ['key','question','split_group_id']} for r in rows(EXP/'data/train.jsonl')]
 public_test=rows(S16/'test_public.jsonl')
 for split,rs in [('train',public_train),('test',public_test)]:
  assert len(rs)==len({r['key'] for r in rs})==COUNTS[split]
  assert all(set(r)=={'key','question','split_group_id'} for r in rs)
  putrows(HERE/(split+'_public.jsonl'),rs)
 old=rows(S1/'results/predictions_full.jsonl');gold={r['key']:r for r in rows(EXP/'data/dev.jsonl')};summary={}
 for arm,expected in [('A_native',26),('B_monolingual',61)]:
  rs=[r for r in old if r['arm']==arm];assert {r['key'] for r in rs}==set(gold)
  values=[metric(r['answer_ha'],gold[r['key']]['native_aliases'],abstain=not r['answered']) for r in rs]
  summary[arm]={'EM_count':sum(v[0] for v in values),'F1':sum(v[1] for v in values)/len(values),'n':len(values)}
  assert summary[arm]['EM_count']==expected
 requests=[r for r in rows(S1/'requests.jsonl') if r['arm'] in ARMS]
 assert len(requests)==392 and all(bp.make_payload(r)==r['payload'] for r in requests)
 put(HERE/'dev_replay.json',{'at':now(),'summary':summary,'exact_prompt_replay_rows':len(requests),'fresh_generation_calls':0})
 paths=[HERE/n for n in ['run_supplement.py','runtime_support.py','baseline_protocol.py','frozen_eval.py','PROTOCOL.md','train_public.jsonl','test_public.jsonl','dev_replay.json']]
 paths += [S1/'model_identity.json',S1/'results/predictions_full.jsonl',S1/'requests.jsonl',S15/'delivery/train/predictions.jsonl',S15/'delivery/dev/predictions.jsonl',S16/'predictions.jsonl',S16/'freeze.json',S16/'prediction_seal.json',CORPUS,RET/'ha_corpus.npy',RET/'embedding_manifest.json',RET/'B_rankings.jsonl',RET/'config.json',CACHE/'train_queries.npy',CACHE/'dev_queries.npy',CACHE/'manifest.json',EXP/'results/e5_download.json',EXP/'data/train.jsonl',EXP/'data/dev.jsonl',EXP/'data/heldout/test_labels.jsonl',EXP/'data/split_membership.jsonl']
 put(HERE/'freeze.json',{'frozen_at':now(),'files':{p.relative_to(ROOT).as_posix():sha(p) for p in paths},'arms':ARMS,'new_populations':COUNTS,'existing_dev_count':196,'model':bp.MODEL,'options':bp.OPTIONS,'evidence_docs':3,'evidence_body_tokens':1536,'B_retriever':'frozen multilingual-e5-small; original Hausa query; fixed Hausa MT corpus; cosine','primary_metric':'native_alias_EM','secondary':'native_token_F1','order':'label-independent SHA256 of split/key; arm order alternates','test_already_exposed_by_stage16':True,'fixed_baseline_supplement_only':True,'post_test_parameter_selection':False,'automatic_generation_retries':0,'reference_values_to_inference':False,'human_English_question_to_inference':False,'H_auto':None})
 status('frozen_supplement',populations=COUNTS,dev_replay=summary)

def retrieve():
 verify()
 if (HERE/'retrieval_receipt.json').exists():
  for split in COUNTS:assert sha(HERE/(split+'_rankings.jsonl'))==readj(HERE/'retrieval_receipt.json')['rankings_sha256'][split]
  return
 import numpy as np,torch
 from transformers import AutoTokenizer,AutoModel
 torch.set_num_threads(4)
 manifest=readj(CACHE/'manifest.json');meta=readj(RET/'embedding_manifest.json')
 corpus=rows(CORPUS);ids=[r['doc_id'] for r in corpus]
 assert ids==meta['doc_ids']==manifest['corpus_doc_ids']
 assert sha(RET/'ha_corpus.npy')==meta['sha256']
 docs=np.load(RET/'ha_corpus.npy',allow_pickle=False);assert docs.shape==(705,384)
 def ranked(public,vectors):
  output=[]
  for q,v in zip(public,vectors,strict=True):
   scores=docs@v;order=sorted(range(len(ids)),key=lambda i:(-float(scores[i]),ids[i]))
   output.append({'key':q['key'],'top20':[{'doc_id':ids[j],'score':float(scores[j])} for j in order[:20]]})
  return output
 # Reproduce every old Dev top20 without reading any answer labels.
 dv=np.load(CACHE/'dev_queries.npy',allow_pickle=False);assert sha(CACHE/'dev_queries.npy')==manifest['files']['dev_queries.npy']
 replay=ranked([{'key':k} for k in manifest['dev_query_keys']],dv);old={r['key']:r for r in rows(RET/'B_rankings.jsonl')}
 assert all([d['doc_id'] for d in r['top20']]==[d['doc_id'] for d in old[r['key']]['top20']] for r in replay)
 train=rows(HERE/'train_public.jsonl');assert [r['key'] for r in train]==manifest['train_query_keys']
 assert sha(CACHE/'train_queries.npy')==manifest['files']['train_queries.npy']
 tv=np.load(CACHE/'train_queries.npy',allow_pickle=False);assert tv.shape==(179,384)
 putrows(HERE/'train_rankings.jsonl',ranked(train,tv))
 modeldir=EXP/'models/multilingual-e5-small';lock=readj(EXP/'results/e5_download.json')
 for f in lock['files']:assert sha(modeldir/f['file'])==f['sha256']
 tok=AutoTokenizer.from_pretrained(modeldir,local_files_only=True,trust_remote_code=False)
 model=AutoModel.from_pretrained(modeldir,local_files_only=True,trust_remote_code=False,use_safetensors=True).eval()
 test=rows(HERE/'test_public.jsonl');vectors=[];lengths=[];start=time.perf_counter()
 for i in range(0,len(test),4):
  texts=['query: '+r['question'] for r in test[i:i+4]];lengths.extend(len(tok(t,truncation=False)['input_ids']) for t in texts)
  batch=tok(texts,max_length=512,truncation=True,padding=True,return_tensors='pt')
  with torch.inference_mode():
   h=model(**batch).last_hidden_state;m=batch['attention_mask'].unsqueeze(-1);v=torch.nn.functional.normalize((h*m).sum(1)/m.sum(1).clamp(min=1),p=2,dim=1);vectors.append(v.numpy().astype(np.float32))
  if i%40==0:status('Hausa_E5_test_queries',completed=min(i+4,len(test)),total=len(test))
 vectors=np.concatenate(vectors);assert vectors.shape==(299,384)
 np.save(HERE/'test_queries.npy',vectors,allow_pickle=False);putrows(HERE/'test_rankings.jsonl',ranked(test,vectors))
 put(HERE/'retrieval_receipt.json',{'at':now(),'rankings_sha256':{s:sha(HERE/(s+'_rankings.jsonl')) for s in COUNTS},'test_vectors_sha256':sha(HERE/'test_queries.npy'),'dev_top20_replay_rows':196,'reused_train_vectors':179,'new_test_vectors':299,'encoder_revision':lock['revision'],'torch':torch.__version__,'max_query_tokens':max(lengths),'truncated_queries':sum(n>512 for n in lengths),'test_encoding_seconds':time.perf_counter()-start,'reference_labels_used':False})
 status('retrieval_complete',train=179,test=299,dev_replay=196)

def generate():
 verify();s=ensure_runtime();load_model(s)
 try:
  path=HERE/'requests.jsonl'
  if not path.exists():
   counter=TokenCounter();corpus={r['doc_id']:r for r in rows(CORPUS)};items=[];trim_cache={}
   for split in ['test','train']:
    public=sorted(rows(HERE/(split+'_public.jsonl')),key=lambda r:digest({'seed':bp.SEED,'split':split,'key':r['key']}));rank={r['key']:r for r in rows(HERE/(split+'_rankings.jsonl'))}
    for qi,row in enumerate(public):
     for arm in (ARMS if qi%2==0 else ARMS[::-1]):
      item={**row,'split':split,'arm':arm,'question_translation':'','evidence':[],'retrieved_top20':rank[row['key']]['top20'] if arm==ARMS[1] else []}
      ds=[corpus[d['doc_id']] for d in item['retrieved_top20'][:3]];lengths=[counter.count(d['text']) for d in ds];limits=bp.token_allocations(lengths)
      for i,(d,limit,length) in enumerate(zip(ds,limits,lengths),1):
       cachekey=(d['doc_id'],limit)
       if cachekey not in trim_cache:trim_cache[cachekey]=bp.trim_prefix(d['text'],limit,counter.count)[0]
       text=trim_cache[cachekey];n=counter.count(text);assert n<=limit and d['text'].startswith(text)
       item['evidence'].append({'doc_id':d['doc_id'],'citation_id':'E'+str(i),'title':d.get('title') or '', 'text':text,'original_chars':len(d['text']),'provided_chars':len(text),'original_body_tokens':length,'provided_body_tokens':n,'allocated_body_tokens':limit,'truncated':len(text)<len(d['text'])})
      item['body_tokens']=sum(e['provided_body_tokens'] for e in item['evidence']);assert item['body_tokens']<=1536
      item['payload']=bp.make_payload(item);item['payload_sha256']=digest(item['payload']);item['message_content_tokens']=sum(counter.count(m['content']) for m in item['payload']['messages']);assert item['message_content_tokens']+256<=4096
      items.append(item)
     if (qi+1)%25==0 or qi+1==len(public):status('preparing_prompts',split=split,completed=qi+1,total=len(public),rows=len(items))
   putrows(path,items);put(HERE/'request_plan.json',{'at':now(),'sha256':sha(path),'rows':len(items),'max_body_tokens':max(r['body_tokens'] for r in items),'max_message_content_tokens':max(r['message_content_tokens'] for r in items),'reference_labels_used':False,'freeze_sha256':sha(HERE/'freeze.json')})
  assert sha(path)==readj(HERE/'request_plan.json')['sha256'];items=rows(path);assert len(items)==956
  out=[];start=time.perf_counter()
  for item in items:
   result=call(s,item['payload'],item['key'],item['arm']);provided=[e['citation_id'] for e in item['evidence']];parsed=bp.parse_answer(result['raw'],provided);docmap={e['citation_id']:e['doc_id'] for e in item['evidence']}
   rec={'key':item['key'],'split':item['split'],'arm':item['arm'],'group':item['split_group_id'],'question':item['question'],'answer_ha':parsed['answer'],'answer_en':None,'generator_answer':parsed['answer'],'answered':parsed['answered'],'parsed':parsed,'raw_model_output':result['raw'],'request_id':result['request_id'],'usage':result['usage'],'generator_wall_s':result['wall_s'],'citations':parsed['citations'],'citation_doc_ids':[docmap[c] for c in parsed['citations'] if c in docmap],'retrieved_doc_ids':[e['doc_id'] for e in item['evidence']],'localization':'direct_Hausa','labels_used':False,'H_auto':None}
   rec['coverage_auto']=annotate(rec);out.append(rec)
   if len(out)%10==0 or len(out)==len(items):status('baseline_generation',split=item['split'],completed=len(out),total=len(items),elapsed_s=round(time.perf_counter()-start,1))
  putrows(HERE/'predictions.jsonl',out)
  put(HERE/'prediction_seal.json',{'sealed_at':now(),'sha256':sha(HERE/'predictions.jsonl'),'rows':len(out),'unique_calls':len({r['request_id'] for r in out}),'question_counts':COUNTS,'request_plan_sha256':sha(HERE/'request_plan.json'),'freeze_sha256':sha(HERE/'freeze.json'),'schema_valid':sum(r['parsed']['schema_valid'] for r in out),'truncated':sum(r['usage']['done_reason']=='length' for r in out),'reference_answers_used_for_generation':False,'scoring_started':False})
  status('supplement_predictions_sealed',rows=len(out),unique_calls=len({r['request_id'] for r in out}))
 finally:close_runtime()

def all_steps():
 for action in ['prepare','retrieve','generate']:
  p=subprocess.run(['rtk','proxy',sys.executable,'-X','utf8','-u',str(Path(__file__)),action],cwd=str(HERE),creationflags=subprocess.CREATE_NO_WINDOW)
  if p.returncode:raise RuntimeError('Stopped '+action+' exit '+str(p.returncode))

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('action',choices=['prepare','retrieve','generate','all_steps']);args=ap.parse_args();globals()[args.action]()
