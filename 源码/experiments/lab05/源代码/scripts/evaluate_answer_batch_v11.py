"""Apply frozen v10 verifiers and decisions to a new saved generation batch.
The encoder, learned verifiers and generation each run in separate processes.
No reference answer or reference English question is used in candidate decisions.
"""
from __future__ import annotations
import os
os.environ.update(MKL_THREADING_LAYER='SEQUENTIAL',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',USE_TF='0')
import argparse,copy,csv,gc,json
from pathlib import Path
import numpy as np
from common import ROOT,read_json,read_records,file_hash,answer_metrics
from answer_release_v10 import choose,put_json,put_rows,OLD,NEW,LEXICON,POLICY
from finalize_correction_v7 import present
from fact_support_v1 import texts_for,features,network,no_other_model
from fact_support_bilingual_v2 import bilingual_features


def context(args):
    run=(ROOT/args.generation).resolve()
    if ROOT.resolve() not in run.parents:raise ValueError('Run outside workspace')
    return run,run/'frozen_v10_check'


def prepare(args):
    run,out=context(args);plan=read_json(run/'plan.json');rows=read_records(run/'generation.jsonl')
    if len(rows)!=plan['planned_requests'] or len({r['request_id'] for r in rows})!=len(rows):raise ValueError('Incomplete or duplicate batch')
    requests={r['request_id']:r for r in plan['requests']};cases=[]
    for r in rows:
        req=requests[r['request_id']];p,_=present(r['parsed'])
        if p['abstain'] is False and p.get('answer_en') and p.get('evidence_quote'):
            cases.append({'id':r['request_id'],'key':r['key'],'question':req['question'],'question_en':p['question_translation'],'answer_en':p['answer_en'],'evidence':p['evidence_quote'],'translation_source':'model_generated_not_Dev_reference','negative_control':r['negative_control'],'candidate_stage':'single_correction' if r.get('pipeline_parent_request_id') else 'initial'})
    inputs=[run/'plan.json',run/'generation.jsonl',ROOT/'scripts/evaluate_answer_batch_v11.py',ROOT/'scripts/answer_release_v10.py',OLD/'model.safetensors',OLD/'model_config.json',NEW/'model.safetensors',NEW/'model_config.json',LEXICON]
    cfg={'decision_policy':copy.deepcopy(POLICY),'run':args.generation,'parent':args.parent,'new_threshold_search':False,'reference_labels_used_for_decisions':False,'input_sha256':{p.relative_to(ROOT).as_posix():file_hash(p) for p in inputs},'human_review':False,'test_evaluations':0}
    put_json(out/'policy.json',cfg);put_rows(out/'support_inputs.jsonl',cases)
    print(json.dumps({'prepared':len(rows),'scored_candidates':len(cases),'parent':args.parent}),flush=True)


def validate(out):
    cfg=read_json(out/'policy.json')
    for name,digest in cfg['input_sha256'].items():
        if file_hash(ROOT/name)!=digest:raise ValueError('Frozen input changed: '+name)
    return cfg


def encode(args):
    no_other_model();run,out=context(args);validate(out)
    if (out/'embedding_manifest.json').exists():raise ValueError('Already encoded')
    cases=read_records(out/'support_inputs.jsonl');texts=sorted({t for c in cases for t in texts_for(c)+['query: '+c['question_en']]});cached={}
    caches=[OLD,NEW,ROOT/'results/answer_corrected_v7_20261218/final_recheck',ROOT/'results/answer_constrained_v8_20261218/final_recheck']
    if args.parent:caches.append(ROOT/args.parent/'frozen_v10_check')
    for directory in caches:
        m=read_json(directory/'embedding_manifest.json');h=m['files']['embeddings.npy'] if 'files' in m else m['sha256']
        if file_hash(directory/'embeddings.npy')!=h:raise ValueError('Cached vectors changed')
        v=np.load(directory/'embeddings.npy',allow_pickle=False)
        cached.update({t:v[i].copy() for i,t in enumerate(m['texts']) if t in texts})
    missing=[t for t in texts if t not in cached];lock=read_json(ROOT/'configs/e5_model_lock.json')
    if missing:
        import torch
        from transformers import AutoTokenizer,AutoModel
        model_dir=ROOT/read_json(ROOT/'configs/reranker_v1.json')['encoder']['model_dir'];snapshot=read_json(ROOT/'results/e5_download.json')
        if not snapshot['complete'] or snapshot['revision']!=lock['revision']:raise ValueError('Encoder identity mismatch')
        for rec in snapshot['files']:
            if file_hash(model_dir/rec['file'])!=rec['sha256']:raise ValueError('Encoder drift')
        torch.set_num_threads(4);tokenizer=AutoTokenizer.from_pretrained(model_dir,local_files_only=True,trust_remote_code=False)
        model=AutoModel.from_pretrained(model_dir,local_files_only=True,trust_remote_code=False,use_safetensors=True).eval().to('cpu')
        for p in model.parameters():p.requires_grad_(False)
        for start in range(0,len(missing),8):
            batch=tokenizer(missing[start:start+8],max_length=256,truncation=True,padding=True,return_tensors='pt')
            with torch.inference_mode():
                h=model(**batch).last_hidden_state;m=batch['attention_mask'].unsqueeze(-1)
                v=torch.nn.functional.normalize((h*m).sum(1)/m.sum(1).clamp(min=1),p=2,dim=1).numpy().astype(np.float32)
            cached.update({t:a for t,a in zip(missing[start:start+8],v,strict=True)})
        del model,tokenizer;gc.collect()
    with (out/'embeddings.npy').open('xb') as handle:np.save(handle,np.asarray([cached[t] for t in texts],dtype=np.float32),allow_pickle=False)
    put_json(out/'embedding_manifest.json',{'texts':texts,'sha256':file_hash(out/'embeddings.npy'),'inputs_sha256':file_hash(out/'support_inputs.jsonl'),'newly_encoded':len(missing),'reused':len(texts)-len(missing),'encoder_revision':lock['revision'],'max_tokens':256})
    print(json.dumps({'encoded':len(missing),'reused':len(texts)-len(missing),'next':'Exit encoder process before infer'}),flush=True)


def infer(args):
    no_other_model();run,out=context(args);validate(out)
    import torch
    from safetensors.torch import load_file
    torch.set_num_threads(4);m=read_json(out/'embedding_manifest.json')
    if file_hash(out/'embeddings.npy')!=m['sha256']:raise ValueError('Changed inference vectors')
    cases=read_records(out/'support_inputs.jsonl');v=np.load(out/'embeddings.npy',allow_pickle=False);probs=[];thresholds=[]
    for directory,feature_fn in [(OLD,features),(NEW,bilingual_features)]:
        state=load_file(str(directory/'model.safetensors'),device='cpu');net=network(state['mean'],state['scale']);net.load_state_dict(state);net.eval()
        with torch.inference_mode():prob=torch.sigmoid(net(torch.tensor(feature_fn(cases,m,v)))).numpy() if cases else np.asarray([])
        probs.append(prob);thresholds.append(read_json(directory/'model_config.json')['selected']['threshold']);del net,state
    scores=[]
    for c,p1,p2 in zip(cases,*probs,strict=True):
        a=float(p1)>=thresholds[0];b=float(p2)>=thresholds[1]
        scores.append({'id':c['id'],'key':c['key'],'candidate_stage':c['candidate_stage'],'native_probability':float(p1),'bilingual_probability':float(p2),'native_threshold':thresholds[0],'bilingual_threshold':thresholds[1],'either_support_pass':a or b,'both_support_pass':a and b,'assessment':'weak_model_assessment_not_human_fact'})
    put_rows(out/'support_scores.jsonl',scores);print(json.dumps({'scored':len(scores),'both_pass':sum(r['both_support_pass'] for r in scores),'either_pass':sum(r['either_support_pass'] for r in scores)}),flush=True)


def aggregate(metrics):
    n=len(metrics)
    return {'n':n,'em_count':sum(m['em'] for m in metrics),'em':sum(m['em'] for m in metrics)/max(n,1),'token_f1':sum(m['token_f1'] for m in metrics)/max(n,1)}


def finalize(args):
    run,out=context(args);cfg=validate(out);rows=read_records(run/'generation.jsonl');plan=read_json(run/'plan.json');requests={r['request_id']:r for r in plan['requests']};scores={r['id']:r for r in read_records(out/'support_scores.jsonl')};corrections={}
    if args.parent:
        parent=ROOT/args.parent;initials=[r for r in read_records(parent/'generation.jsonl') if not r['negative_control']]
        requests.update({r['request_id']:r for r in read_json(parent/'plan.json')['requests']});scores.update({r['id']:r for r in read_records(parent/'frozen_v10_check/support_scores.jsonl')})
        for r in rows:
            if not r['negative_control']:corrections.setdefault(r['pipeline_parent_request_id'],[]).append(r)
    else:initials=[r for r in rows if not r['negative_control']]
    lexicon=read_json(LEXICON);decisions=[]
    for initial in initials:
        question=requests[initial['request_id']]['question'];decision=choose(question,initial,corrections.get(initial['request_id'],[]),scores,lexicon)
        decisions.append({'key':initial['key'],'question':question,'initial_request_id':initial['request_id'],**decision,'human_support_label':'','human_semantic_label':'','human_notes':''})
    put_rows(out/'decisions.jsonl',decisions)
    # References are opened only after label-free choices have been written.
    labels={r['key']:r for r in read_records(ROOT/'data/pilot_dev.jsonl')};comparison=[]
    for d,initial in zip(decisions,initials,strict=True):
        metric=answer_metrics(d['final']['answer'],labels[d['key']]['native_aliases'],d['final']['abstain'])
        comparison.append({'key':d['key'],'question':d['question'],'initial_answer':initial['parsed']['answer'],'initial_translation':initial['parsed']['question_translation'],'initial_abstain':initial['parsed']['abstain'],'initial_metrics':initial['automatic_metrics'],'final_answer':d['final']['answer'],'final_abstain':d['final']['abstain'],'final_metrics':metric,'reasons':[a['reasons'] for a in d['assessments']],'gold_rank':initial['gold_rank'],'gold_evidence_provided':initial['gold_evidence_provided'],'human_fact_accuracy':None})
    controls=[{'key':r['key'],'request_id':r['request_id'],'abstain':r['parsed']['abstain'],'contract_valid':r['contract_validation']['contract_valid']} for r in rows if r['negative_control']]
    summary={'sample':'16_additional_pilot_Dev_questions_with_possible_historical_exposure','frozen_policy':'v10','initial_raw':aggregate([r['automatic_metrics'] for r in initials]),'final_presented':aggregate([r['final_metrics'] for r in comparison]),'answered':sum(not r['final']['abstain'] for r in decisions),'abstained':sum(r['final']['abstain'] for r in decisions),'correction_calls':sum(r['correction_calls'] for r in decisions),'normal_generation_calls':len(initials)+sum(r['correction_calls'] for r in decisions),'control_calls_in_this_batch':len(controls),'valid_control_refusals':sum(r['abstain'] and r['contract_valid'] for r in controls),'test_evaluations':0,'human_semantic_accuracy':None,'human_hallucination_rate':None,'not_independent_test':True,'threshold_search':False}
    put_rows(out/'comparison.jsonl',comparison);put_rows(out/'controls.jsonl',controls);put_json(out/'summary.json',summary)
    review=out/'human_review_pending.csv'
    if not review.exists():
        with review.open('x',encoding='utf-8-sig',newline='') as f:
            fields=['key','question','final_answer','evidence_quote','human_semantic_correct','human_citation_supported','human_Hausa_quality','human_notes'];writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
            for d in decisions:writer.writerow({'key':d['key'],'question':d['question'],'final_answer':d['final']['answer'],'evidence_quote':d['final']['evidence_quote']})
    print(json.dumps(summary,ensure_ascii=False),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','encode','infer','finalize']);parser.add_argument('--generation',default='results/answer_expanded_v11_20261218');parser.add_argument('--parent');args=parser.parse_args();globals()[args.stage](args)
if __name__=='__main__':main()
