"""Bilingual factual-support verifier: native QA + English question versus evidence."""
from __future__ import annotations
import os
os.environ.update(MKL_THREADING_LAYER='SEQUENTIAL',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',USE_TF='0')
import argparse,json
import numpy as np
from common import ROOT,read_json,read_records,file_hash,write_json,write_jsonl
from fact_support_v1 import OUT as OLD,no_other_model,texts_for,features
NAME='fact_support_bilingual_v2_20261218';OUT=ROOT/'results'/NAME

def generation_cases():
    base=read_records(ROOT/'results/answer_constrained_v8_20261218/generation.jsonl');review=read_records(ROOT/'results/answer_binary_review_v9_20261218/generation.jsonl');revised={r['key']:r for r in review if not r['negative_control']};questions={r['key']:r['question'] for r in read_records(ROOT/'data/pilot_dev.jsonl')}
    from finalize_correction_v7 import present
    selected=[];cases=[]
    for old in base:
        if old['negative_control']:continue
        r=revised.get(old['key'],old);p,changes=present(r['parsed']);selected.append({'key':r['key'],'question':questions[r['key']],'initial':old,'selected':r,'normalized':p,'presentation_changes':changes,'corrections':int(r['key'] in revised)})
        for candidate in ([old,r] if r['request_id']!=old['request_id'] else [r]):
            cp,_=present(candidate['parsed'])
            if cp['abstain'] is False and cp.get('answer_en') and cp['evidence_quote']:
                cases.append({'id':candidate['request_id'],'key':candidate['key'],'question':questions[candidate['key']],'question_en':cp['question_translation'],'answer_en':cp['answer_en'],'evidence':cp['evidence_quote'],'translation_source':'model_generated_not_Dev_reference','candidate_stage':'initial' if candidate['request_id']==old['request_id'] else 'single_correction'})
    return selected,cases

def encode():
    no_other_model()
    if OUT.exists():raise RuntimeError('Use a new verifier version')
    cfg0=read_json(OLD/'config.json');calkeys=set(cfg0['calibration_keys']);labeled=read_records(ROOT/'data/train.jsonl')+[r for r in read_records(ROOT/'data/dev.jsonl') if r['key'] in calkeys]
    byq={r['question']:r['question_en'] for r in labeled};cases=read_records(OLD/'weak_cases.jsonl')
    for c in cases:c['question_en']=byq[c['question']]
    selected,inference=generation_cases();allcases=cases+inference
    cached={}
    for directory in [OLD,ROOT/'results/answer_corrected_v7_20261218/final_recheck',ROOT/'results/answer_constrained_v8_20261218/final_recheck']:
        m=read_json(directory/'embedding_manifest.json');h=m['files']['embeddings.npy'] if 'files' in m else m['sha256'];assert file_hash(directory/'embeddings.npy')==h
        v=np.load(directory/'embeddings.npy',allow_pickle=False);cached.update({t:v[i].copy() for i,t in enumerate(m['texts'])})
    texts=sorted({t for c in allcases for t in texts_for(c)+['query: '+c['question_en']]});missing=[t for t in texts if t not in cached]
    import torch
    from transformers import AutoTokenizer,AutoModel
    model_dir=ROOT/read_json(ROOT/'configs/reranker_v1.json')['encoder']['model_dir'];lock=read_json(ROOT/'configs/e5_model_lock.json');snap=read_json(ROOT/'results/e5_download.json')
    assert snap['complete'] and snap['revision']==lock['revision']
    for rec in snap['files']:assert file_hash(model_dir/rec['file'])==rec['sha256']
    OUT.mkdir(parents=True)
    cfg={'training_groups':178,'calibration_groups':32,'training_source':'unchanged_Train_weak_cases','calibration_source':'unchanged_disjoint_32_Dev_weak_cases','threshold_policy':'min_FPR_subject_to_TPR_ge_.8_then_balanced_accuracy','new_features':'English_question_times_evidence_and_abs_difference_plus_native_English_cosine','runtime_English_source':'model_generated_translation_only','loss':'BCEWithLogits(pos_weight=4) + .5*contrastive_margin(.5)','epochs':[10,30],'thresholds':[round(t/20,2) for t in range(1,20)],'seed':20261218,'test_evaluations':0,'human_review':False,'negative_status':'weak_synthetic_not_human_verified','correction_limit':1,'weak_cases_sha256':file_hash(OLD/'weak_cases.jsonl')}
    write_json(OUT/'config.json',cfg);write_jsonl(OUT/'weak_cases.jsonl',cases);write_jsonl(OUT/'generation_inputs.jsonl',inference);write_jsonl(OUT/'pipeline_selected.jsonl',selected)
    torch.set_num_threads(4);tokenizer=AutoTokenizer.from_pretrained(model_dir,local_files_only=True,trust_remote_code=False);model=AutoModel.from_pretrained(model_dir,local_files_only=True,trust_remote_code=False,use_safetensors=True).eval().to('cpu')
    for p in model.parameters():p.requires_grad_(False)
    for start in range(0,len(missing),8):
        batch=tokenizer(missing[start:start+8],max_length=256,truncation=True,padding=True,return_tensors='pt')
        with torch.inference_mode():
            h=model(**batch).last_hidden_state;m=batch['attention_mask'].unsqueeze(-1);v=torch.nn.functional.normalize((h*m).sum(1)/m.sum(1).clamp(min=1),p=2,dim=1).numpy().astype(np.float32)
        cached.update({t:a for t,a in zip(missing[start:start+8],v)})
    np.save(OUT/'embeddings.npy',np.asarray([cached[t] for t in texts]),allow_pickle=False);write_json(OUT/'embedding_manifest.json',{'texts':texts,'sha256':file_hash(OUT/'embeddings.npy'),'newly_encoded':len(missing),'reused':len(texts)-len(missing),'max_tokens':256,'encoder_revision':lock['revision']})
    del model,tokenizer
    print(json.dumps({'encoded':len(missing),'reused':len(texts)-len(missing),'next':'Exit encoder process; train verifier separately'}),flush=True)

def bilingual_features(cases,m,v):
    native=features(cases,m,v);idx={t:i for i,t in enumerate(m['texts'])};extras=[]
    for c in cases:
        q=v[idx['query: '+c['question_en']]];e=v[idx['passage: '+c['evidence']]];n=v[idx[texts_for(c)[0]]]
        extras.append(np.concatenate([q*e,np.abs(q-e),np.asarray([q@e,q@n],dtype=np.float32)]))
    return np.concatenate([native,np.asarray(extras,dtype=np.float32)],axis=1)

def train():
    no_other_model()
    import torch
    from safetensors.torch import save_file
    from fact_support_v1 import network
    if (OUT/'model.safetensors').exists():raise RuntimeError('Already trained')
    torch.set_num_threads(4);torch.manual_seed(20261218);cfg=read_json(OUT/'config.json');m=read_json(OUT/'embedding_manifest.json');assert file_hash(OUT/'embeddings.npy')==m['sha256'];v=np.load(OUT/'embeddings.npy',allow_pickle=False);cases=read_records(OUT/'weak_cases.jsonl');x=bilingual_features(cases,m,v)
    ti=[i for i,c in enumerate(cases) if c['split']=='train'];vi=[i for i,c in enumerate(cases) if c['split']=='calibration'];xx=x[ti].reshape(-1,5,x.shape[1]);mean=xx.reshape(-1,x.shape[1]).mean(0);scale=np.maximum(xx.reshape(-1,x.shape[1]).std(0),.01);net=network(mean,scale);opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.05);xt=torch.tensor(xx);vx=torch.tensor(x[vi]);target=torch.zeros(len(xx),5);target[:,0]=1;gold=np.asarray([cases[i]['weak_label'] for i in vi],dtype=bool);history=[];options=[];states={}
    for epoch in range(1,31):
        net.train();order=torch.randperm(len(xx));losses=[]
        for start in range(0,len(order),24):
            b=order[start:start+24];opt.zero_grad(set_to_none=True);s=net(xt[b]);loss=torch.nn.functional.binary_cross_entropy_with_logits(s,target[b],pos_weight=torch.tensor(4.))+.5*torch.relu(.5-s[:,0:1]+s[:,1:]).mean();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();losses.append(float(loss.detach()))
        history.append({'epoch':epoch,'loss':sum(losses)/len(losses)})
        if epoch in cfg['epochs']:
            net.eval()
            with torch.inference_mode():prob=torch.sigmoid(net(vx)).numpy()
            states[epoch]={k:t.detach().clone().contiguous() for k,t in net.state_dict().items()}
            for threshold in cfg['thresholds']:
                pred=prob>=threshold;tp=int((pred&gold).sum());fp=int((pred&~gold).sum());tpr=tp/int(gold.sum());fpr=fp/int((~gold).sum());options.append({'epoch':epoch,'threshold':threshold,'tp':tp,'fp':fp,'positive_n':int(gold.sum()),'negative_n':int((~gold).sum()),'TPR':tpr,'FPR':fpr,'balanced_accuracy':(tpr+1-fpr)/2})
    eligible=[c for c in options if c['TPR']>=.8];best=max(eligible or options,key=lambda r:(-r['FPR'],r['balanced_accuracy'],r['TPR']));net.load_state_dict(states[best['epoch']]);net.eval();save_file(states[best['epoch']],str(OUT/'model.safetensors'));write_json(OUT/'model_config.json',{'input_dim':x.shape[1],'hidden':32,'selected':best,'all_calibration_operating_points':options,'human_semantic_accuracy':None,'test_evaluations':0});write_json(OUT/'history.json',history)
    with torch.inference_mode():cp=torch.sigmoid(net(vx)).numpy()
    write_jsonl(OUT/'calibration_predictions.jsonl',[dict(cases[i],support_probability=float(p),predicted_supported=bool(p>=best['threshold'])) for i,p in zip(vi,cp)])
    inference=read_records(OUT/'generation_inputs.jsonl')
    with torch.inference_mode():ip=torch.sigmoid(net(torch.tensor(bilingual_features(inference,m,v)))).numpy()
    scored=[dict(c,support_probability=float(p),threshold=best['threshold'],model_support_pass=bool(p>=best['threshold']),semantic_support='weak_model_assessment_not_human_fact') for c,p in zip(inference,ip)];write_jsonl(OUT/'generation_scores.jsonl',scored)
    print(json.dumps({'selected':best,'scores':[{'key':c['key'],'prob':c['support_probability'],'pass':c['model_support_pass']} for c in scored]},ensure_ascii=False),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['encode','train']);a=p.parse_args();globals()[a.stage]()
if __name__=='__main__':main()
