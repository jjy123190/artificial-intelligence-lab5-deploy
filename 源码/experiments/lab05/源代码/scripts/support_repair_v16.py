"""V16 support repair: remove contradictory synthetic labels, match MT inputs,
add answer-conditioned English semantics, and calibrate without generated Dev labels.
All frozen v15 artifacts remain read-only. No Test QA is loaded by this module.
"""
from __future__ import annotations
import os
os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false', USE_TF='0', MKL_THREADING_LAYER='SEQUENTIAL')
import argparse, collections, copy, hashlib, json, unicodedata
from pathlib import Path
import numpy as np
from common import ROOT, read_json, read_records, file_hash, digest
from translation_v15 import put_json, put_rows, append
OLD = ROOT/'results/fact_support_v1_20261218'
BILINGUAL = ROOT/'results/fact_support_bilingual_v2_20261218'
MT = ROOT/'results/translation_v15_20261218'
V15 = ROOT/'results/qa_v15_20261218'
OUT = ROOT/'results/support_repair_v16_20261218'
PROTOCOL = {
    'version': 'support_repair_v16',
    'changes': ['drop_exact_positive_negative_conflicts', 'deduplicate_identical_cases_within_root', 'same_frozen_NLLB_query_source_for_training_calibration_and_inference', 'add_English_question_plus_answer_conditioned_E5_features'],
    'training': 'Train supervision only; unchanged 178 source groups; no generated Dev answers used for fitting',
    'calibration': 'original 32 Dev roots minus every group exposed in v15 generation; no replacement; cleaned by the identical deterministic rules',
    'human_labels': 'pending; source QA and synthetic labels remain weak supervision',
    'encoder': 'existing_local_frozen_multilingual_e5_small',
    'head': {'hidden':32,'dropout':0.15,'optimizer':'AdamW','lr':0.001,'weight_decay':0.05,'epochs':10,'seeds':[20261218,20261219,20261220], 'ensemble':'arithmetic_mean_probability'},
    'loss': {'positive_weight':4.0,'contrastive_weight':0.5,'margin':0.5,'group_weighting':'one_equal_weight_per_root_question'},
    'thresholds': [round(i/20,2) for i in range(1,20)],
    'selection': 'minimum empirical weak-label FPR subject to TPR>=0.8; then higher TPR; then higher threshold',
    'deployment_gate': 'on the SAME cleaned calibration rows: TPR>=0.8 and FPR<=frozen_v1_v2_union_FPR_under_matched_MT',
    'development_comparison': 'all existing v15 D/E initial responses; at most one newly recorded correction, same evidence and fixed Gemma',
    'prompt_tuning_on_old_Dev': False,
    'test_qa_evaluations': 0,
    'downloads': 'none; cached offline models only',
    'limits': ['Calibration is weak synthetic data, not human factual truth.', 'Old and new generation samples are exposed Dev, not independent Test.', 'Three fixed seeds are an ensemble and stability diagnostic, not three independent datasets.']
}

def normalized(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())

def triple(case):
    return tuple(normalized(case[k]) for k in ('question','answer_en','evidence'))

def clean_cases(cases):
    positives = {(c['split'],triple(c)) for c in cases if c['weak_label']==1}
    kept=[]; removed=[]; seen={}
    for row in cases:
        c=copy.deepcopy(row); t=triple(c)
        if c['weak_label'] not in (0,1):
            raise ValueError('Weak label must be binary')
        if not c['weak_label'] and (c['split'],t) in positives:
            removed.append({'id':c['id'],'root_key':c['root_key'],'split':c['split'],'kind':c['kind'],'reason':'identical_input_has_source_positive_label','original_weak_label':0})
            continue
        key=(c['root_key'],t,c['weak_label'])
        if key in seen:
            removed.append({'id':c['id'],'root_key':c['root_key'],'split':c['split'],'kind':c['kind'],'reason':'duplicate_input_same_label_within_root','retained_id':seen[key]})
            continue
        seen[key]=c['id']; kept.append(c)
    groups=collections.defaultdict(list)
    for c in kept: groups[c['root_key']].append(c)
    for group in groups.values():
        if sum(c['weak_label'] for c in group)!=1 or len(group)<2:
            raise ValueError('Each source group requires one positive and at least one distinct negative')
    if {c['root_key'] for c in cases}!={c['root_key'] for c in kept}:
        raise ValueError('Cleanup dropped a source group')
    return kept,removed

def rates(prob, gold, threshold):
    prob=np.asarray(prob,dtype=float); gold=np.asarray(gold,dtype=bool)
    pred=prob>=threshold
    pos=int(gold.sum()); neg=int((~gold).sum())
    if not pos or not neg: raise ValueError('Calibration needs both labels')
    tp=int((pred&gold).sum()); fp=int((pred&~gold).sum())
    return {'threshold':float(threshold),'tp':tp,'fp':fp,'positive_n':pos,'negative_n':neg,'TPR':tp/pos,'FPR':fp/neg,'balanced_accuracy':(tp/pos+1-fp/neg)/2}

def choose_threshold(prob, gold, thresholds=None):
    points=[rates(prob,gold,t) for t in (PROTOCOL['thresholds'] if thresholds is None else thresholds)]
    eligible=[p for p in points if p['TPR']>=0.8]
    if not eligible:
        return None,points
    return max(eligible,key=lambda p:(-p['FPR'],p['TPR'],p['threshold'])),points

def calibration_overlap(cases,generation_groups):
    excluded=[c for c in cases if c['split']=='calibration' and c['group'] in generation_groups]
    if any(c['split']=='train' and c['group'] in generation_groups for c in cases):
        raise ValueError('Training group overlaps generation')
    return [c for c in cases if c not in excluded],excluded

def validate_inputs():
    m=read_json(OUT/'input_manifest.json')
    for p,h in m['sha256'].items():
        if file_hash(ROOT/p)!=h: raise ValueError('Frozen v16 input changed: '+p)
    return m

def prepare():
    original=read_records(BILINGUAL/'weak_cases.jsonl')
    train=read_records(ROOT/'data/train.jsonl'); original_calkeys=set(read_json(OLD/'config.json')['calibration_keys'])
    initial=read_json(V15/'plan_initial.json'); generated_groups={r['split_group_id'] for r in initial['requests']}
    cases,overlap_removed=calibration_overlap(original,generated_groups)
    calkeys={c['root_key'] for c in cases if c['split']=='calibration'}
    cal=[r for r in read_records(ROOT/'data/dev.jsonl') if r['key'] in calkeys]
    kept,removed=clean_cases(cases)
    allowed={r['key']:r for r in train+cal}; tgroups={r['split_group_id'] for r in train}; cgroups={r['split_group_id'] for r in cal}
    if tgroups&cgroups or cgroups&generated_groups or len(calkeys)!=len(cal): raise ValueError('Training, calibration, or generation groups overlap')
    for c in cases:
        source=allowed[c['root_key']]
        expected='train' if source['split']=='train' else 'calibration'
        if c['split']!=expected or c['group']!=source['split_group_id']: raise ValueError('Case membership mismatch')
    questions={r['question']:{'key':r['key'],'question':r['question'],'split':r['split'],'group':r['split_group_id']} for r in train+cal}
    used=sorted({c['question'] for c in kept}); public=[questions[q] for q in used]
    artifacts=[Path(__file__),ROOT/'tests/test_support_repair_v16.py',ROOT/'scripts/common.py',ROOT/'scripts/fact_support_v1.py',ROOT/'scripts/fact_support_bilingual_v2.py',ROOT/'scripts/translation_v15.py',ROOT/'scripts/resources.py',ROOT/'data/train.jsonl',ROOT/'data/train_corpus.jsonl',ROOT/'data/dev.jsonl',BILINGUAL/'weak_cases.jsonl',OLD/'config.json',OLD/'model.safetensors',OLD/'model_config.json',BILINGUAL/'model.safetensors',BILINGUAL/'model_config.json',OLD/'calibration_predictions.jsonl',BILINGUAL/'calibration_predictions.jsonl',MT/'question_translations.jsonl',V15/'plan_initial.json',V15/'initial_generation.jsonl',ROOT/'results/development_release_v15_20261218/release_manifest.json',ROOT/'results/e5_download.json',ROOT/'results/nllb_conversion_v15.json']
    put_json(OUT/'protocol.json',PROTOCOL)
    put_json(OUT/'input_manifest.json',{'sha256':{p.relative_to(ROOT).as_posix():file_hash(p) for p in artifacts},'test_qa_read':False,'original_calibration_keys':sorted(original_calkeys),'calibration_keys':sorted(calkeys),'train_split_groups':len(tgroups),'calibration_split_groups':len(cgroups),'training_root_questions':178,'calibration_root_questions':len(calkeys)})
    put_rows(OUT/'clean_weak_cases_reference.jsonl',kept)
    put_rows(OUT/'removed_cases.jsonl',removed)
    overlap_keys={c['root_key'] for c in overlap_removed}; overlap_groups={c['group'] for c in overlap_removed}
    overlap_report={'removed_calibration_keys':sorted(overlap_keys),'removed_case_ids':[c['id'] for c in overlap_removed],'shared_groups':sorted(overlap_groups),'matching_generated_items':[{'key':r['key'],'group':r['split_group_id'],'cohort':r['cohort'],'arm':r['arm']} for r in initial['requests'] if r['split_group_id'] in overlap_groups],'rule':'exclude_entire_calibration_group_without_replacement_regardless_of_labels_or_scores','historical_v15_not_rewritten':True}
    put_json(OUT/'calibration_group_overlap_audit.json',overlap_report)
    put_rows(OUT/'questions_public.jsonl',public)
    conflicts=[r for r in removed if r['reason']=='identical_input_has_source_positive_label']
    audit={'original_rows':len(original),'calibration_overlap_rows_removed':len(overlap_removed),'rows_after_group_isolation':len(cases),'clean_rows':len(kept),'root_questions_preserved_after_isolation':len({c['root_key'] for c in kept}), 'conflicting_negatives_removed':dict(collections.Counter(r['split'] for r in conflicts)),'duplicate_same_label_removed':dict(collections.Counter(r['split'] for r in removed if r not in conflicts)),'original_counts':dict(collections.Counter(c['split'] for c in original)),'clean_counts':dict(collections.Counter(c['split'] for c in kept)),'human_labels_added':0,'parameter_training_uses_test':False,'calibration_generation_group_overlap_after':0}
    put_json(OUT/'label_audit.json',audit)
    print(json.dumps(audit),flush=True)

def translate():
    validate_inputs()
    from fact_support_v1 import no_other_model
    from translation_v15 import Translator,SPEC
    from resources import ResourceSampler
    no_other_model()
    public=read_records(OUT/'questions_public.jsonl'); cache={r['source']:r for r in read_records(MT/'question_translations.jsonl')}
    journal=OUT/'question_translations.jsonl'; saved=read_records(journal) if journal.exists() else []
    seen={r['source']:r for r in saved}
    if len(seen)!=len(saved): raise ValueError('Duplicate translated question')
    for q in public:
        if q['question'] in seen: continue
        if q['question'] in cache:
            old=cache[q['question']]
            r={**q,'source':q['question'],'translation':old['translation'],'origin':'frozen_v15_NLLB_cache','hit_output_limit':old['hit_output_limit'],'source_sha256':digest(q['question'])}
            append(journal,r); seen[q['question']]=r
    todo=[q for q in public if q['question'] not in seen]
    if todo:
        t=Translator()
        with ResourceSampler(gpu=False,interval=2) as monitor:
            for start in range(0,len(todo),SPEC['batch_size']):
                batch=todo[start:start+SPEC['batch_size']]
                translations=t.translate([r['question'] for r in batch],'hau_Latn','eng_Latn')
                for q,r in zip(batch,translations,strict=True):
                    r={**q,**r,'origin':'same_frozen_NLLB_local_model','source_sha256':digest(q['question'])}
                    append(journal,r); seen[q['question']]=r
                print(json.dumps({'translated_questions':len(seen),'total':len(public)}),flush=True)
        put_json(OUT/'translation_resources.json',monitor.summary())
        del t
    if set(seen)!={q['question'] for q in public}: raise ValueError('Question translation coverage mismatch')
    if any(r['hit_output_limit'] or not r['translation'].strip() for r in seen.values()): raise ValueError('Empty or capped MT result requires explicit review')
    aligned=[]
    for c in read_records(OUT/'clean_weak_cases_reference.jsonl'):
        r=copy.deepcopy(c); r.pop('question_en',None)
        r['question_en']=seen[c['question']]['translation']; r['question_en_source']='fixed_NLLB_machine_translation_no_reference_English'
        aligned.append(r)
    put_rows(OUT/'weak_cases.jsonl',aligned)
    put_json(OUT/'translation_audit.json',{'questions':len(public),'reused':sum(r['origin']=='frozen_v15_NLLB_cache' for r in seen.values()),'new_local_MT':len([r for r in seen.values() if r['origin']!='frozen_v15_NLLB_cache']),'reference_English_used_for_features':False,'output_limit_questions':0,'weak_cases_sha256':file_hash(OUT/'weak_cases.jsonl'),'translation_sha256':file_hash(journal)})

def english_qa_text(c):
    return 'query: '+c['question_en']+' Answer: '+c['answer_en']

def required_texts(cases):
    from fact_support_v1 import texts_for
    return sorted({t for c in cases for t in texts_for(c)+['query: '+c['question_en'],english_qa_text(c)]})

def encode_cases(cases,directory,extra_cache_dirs=()):
    from fact_support_v1 import no_other_model
    no_other_model(); texts=required_texts(cases)
    directory.mkdir(parents=True,exist_ok=True)
    dest=directory/'embedding_manifest.json'
    if dest.exists():
        m=read_json(dest)
        if m['texts']!=texts or m['cases_sha256']!=digest(cases) or m['sha256']!=file_hash(directory/'embeddings.npy'): raise ValueError('Frozen embedding mismatch')
        return m,np.load(directory/'embeddings.npy',allow_pickle=False)
    cached={}
    for d in [OLD,BILINGUAL,V15/'support_initial',V15/'support_correction',*extra_cache_dirs]:
        if not (d/'embedding_manifest.json').exists(): continue
        m=read_json(d/'embedding_manifest.json'); h=m.get('sha256') or m['files']['embeddings.npy']
        if h!=file_hash(d/'embeddings.npy'): raise ValueError('Cache drift')
        v=np.load(d/'embeddings.npy',allow_pickle=False)
        for i,t in enumerate(m['texts']):
            if t in texts: cached[t]=v[i].copy()
    missing=[t for t in texts if t not in cached]
    snapshot=read_json(ROOT/'results/e5_download.json'); modeldir=ROOT/'models/multilingual-e5-small'
    for r in snapshot['files']:
        if file_hash(modeldir/r['file'])!=r['sha256']: raise ValueError('E5 model changed')
    if missing:
        import torch
        from transformers import AutoTokenizer,AutoModel
        from resources import ResourceSampler
        torch.set_num_threads(4)
        tokenizer=AutoTokenizer.from_pretrained(modeldir,local_files_only=True,trust_remote_code=False)
        model=AutoModel.from_pretrained(modeldir,local_files_only=True,trust_remote_code=False,use_safetensors=True).eval()
        truncations=[]
        with ResourceSampler(gpu=False,interval=2) as monitor:
            for start in range(0,len(missing),8):
                batchtexts=missing[start:start+8]
                lengths=[len(tokenizer(t,add_special_tokens=True,truncation=False)['input_ids']) for t in batchtexts]
                truncations.extend({'text_sha256':digest(t),'tokens':n} for t,n in zip(batchtexts,lengths) if n>256)
                b=tokenizer(batchtexts,max_length=256,truncation=True,padding=True,return_tensors='pt')
                with torch.inference_mode():
                    h=model(**b).last_hidden_state; mask=b['attention_mask'].unsqueeze(-1)
                    v=torch.nn.functional.normalize((h*mask).sum(1)/mask.sum(1).clamp(min=1),p=2,dim=1).numpy().astype(np.float32)
                cached.update({t:a for t,a in zip(batchtexts,v,strict=True)})
                if start%160==0 or start+8>=len(missing): print(json.dumps({'encoded':min(start+8,len(missing)),'total_new':len(missing)}),flush=True)
        put_json(directory/'encoding_resources.json',monitor.summary())
        put_json(directory/'truncation_audit.json',{'new_texts_truncated':truncations,'max_tokens':256,'new_texts':len(missing),'cached_token_lengths_not_recomputed':True})
        del model,tokenizer
    v=np.asarray([cached[t] for t in texts],dtype=np.float32)
    with (directory/'embeddings.npy').open('xb') as f: np.save(f,v,allow_pickle=False)
    m={'texts':texts,'sha256':file_hash(directory/'embeddings.npy'),'newly_encoded':len(missing),'reused':len(texts)-len(missing),'max_tokens':256,'encoder_revision':snapshot['revision'],'cases_sha256':digest(cases)}
    put_json(dest,m)
    return m,v

def encode():
    validate_inputs(); cases=read_records(OUT/'weak_cases.jsonl')
    if read_json(OUT/'translation_audit.json')['weak_cases_sha256']!=file_hash(OUT/'weak_cases.jsonl'): raise ValueError('MT case drift')
    encode_cases(cases,OUT/'encoding')

def answer_features(cases,manifest,vec):
    from fact_support_bilingual_v2 import bilingual_features
    from fact_support_v1 import texts_for
    base=bilingual_features(cases,manifest,vec); lookup={t:i for i,t in enumerate(manifest['texts'])}; extras=[]
    for c in cases:
        q=vec[lookup[english_qa_text(c)]]; e=vec[lookup['passage: '+c['evidence']]]; native=vec[lookup[texts_for(c)[0]]]
        extras.append(np.concatenate([q*e,np.abs(q-e),np.asarray([q@e,q@native],dtype=np.float32)]))
    return np.concatenate([base,np.asarray(extras,dtype=np.float32)],axis=1)

def load_training_arrays():
    validate_inputs(); cases=read_records(OUT/'weak_cases.jsonl'); m=read_json(OUT/'encoding/embedding_manifest.json')
    if m['cases_sha256']!=digest(cases) or m['sha256']!=file_hash(OUT/'encoding/embeddings.npy'): raise ValueError('Training encoding drift')
    v=np.load(OUT/'encoding/embeddings.npy',allow_pickle=False)
    return cases,m,v,answer_features(cases,m,v)

def group_indices(cases):
    groups=collections.defaultdict(list)
    for i,c in enumerate(cases): groups[c['root_key']].append(i)
    result=[]
    for key,ix in groups.items():
        if len({cases[i]['split'] for i in ix})!=1: raise ValueError('A source group spans splits')
        pos=[i for i in ix if cases[i]['weak_label']]; neg=[i for i in ix if not cases[i]['weak_label']]
        if len(pos)!=1 or not neg: raise ValueError('Bad contrastive group')
        result.append((key,pos[0],neg))
    return result

def train():
    from fact_support_v1 import no_other_model,network,features
    from fact_support_bilingual_v2 import bilingual_features
    from safetensors.torch import save_file,load_file
    import torch
    no_other_model(); torch.set_num_threads(4)
    if (OUT/'model_config.json').exists(): raise ValueError('V16 models already frozen; no implicit retraining')
    cases,m,v,x=load_training_arrays(); ti=[i for i,c in enumerate(cases) if c['split']=='train']; ci=[i for i,c in enumerate(cases) if c['split']=='calibration']
    expected_cal=read_json(OUT/'input_manifest.json')['calibration_root_questions']
    if len({cases[i]['root_key'] for i in ti})!=178 or len({cases[i]['root_key'] for i in ci})!=expected_cal: raise ValueError('Unexpected source group coverage')
    groups=[g for g in group_indices(cases) if cases[g[1]]['split']=='train']
    mean=x[ti].mean(0); scale=np.maximum(x[ti].std(0),.01); allx=torch.tensor(x); gold=np.asarray([cases[i]['weak_label'] for i in ci],dtype=bool)
    allpred=[]; history=[]; model_files={}
    for seed in PROTOCOL['head']['seeds']:
        targetfile=OUT/'models'/f'seed_{seed}.safetensors'
        if targetfile.exists(): raise ValueError('Partial training exists; inspect before an explicit continuation')
        torch.manual_seed(seed); net=network(mean,scale); optimizer=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.05)
        for epoch in range(1,PROTOCOL['head']['epochs']+1):
            order=torch.randperm(len(groups)); losses=[]; net.train()
            for start in range(0,len(groups),24):
                optimizer.zero_grad(set_to_none=True); pergroup=[]
                batch=[groups[int(j)] for j in order[start:start+24]]
                indices=[i for _,p,n in batch for i in [p]+n]; logits=net(allx[indices]); offset=0
                for _,pos,neg in batch:
                    s=logits[offset:offset+1+len(neg)]; offset+=len(s); target=torch.zeros_like(s); target[0]=1
                    bce=torch.nn.functional.binary_cross_entropy_with_logits(s,target,pos_weight=torch.tensor(PROTOCOL['loss']['positive_weight']))
                    contrast=torch.relu(PROTOCOL['loss']['margin']-s[0]+s[1:]).mean()
                    pergroup.append(bce+PROTOCOL['loss']['contrastive_weight']*contrast)
                loss=torch.stack(pergroup).mean(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),1.0); optimizer.step(); losses.append(float(loss.detach()))
            history.append({'seed':seed,'epoch':epoch,'loss':float(np.mean(losses))})
        net.eval()
        with torch.inference_mode(): pred=torch.sigmoid(net(allx[ci])).numpy()
        allpred.append(pred); targetfile.parent.mkdir(parents=True,exist_ok=True)
        save_file({k:t.detach().contiguous() for k,t in net.state_dict().items()},str(targetfile)); model_files[targetfile.relative_to(ROOT).as_posix()]=file_hash(targetfile)
        print(json.dumps({'trained_seed':seed,'epochs':PROTOCOL['head']['epochs'],'calibration_scored_not_selected':len(ci)}),flush=True)
    ensemble=np.asarray(allpred).mean(0); selected,points=choose_threshold(ensemble,gold)
    baselines={}; nativeprob=None; biprob=None
    for name,directory,featurizer in [('native',OLD,features),('bilingual',BILINGUAL,bilingual_features)]:
        state=load_file(str(directory/'model.safetensors'),device='cpu'); net=network(state['mean'],state['scale']); net.load_state_dict(state); net.eval()
        with torch.inference_mode(): prob=torch.sigmoid(net(torch.tensor(featurizer([cases[i] for i in ci],m,v)))).numpy()
        threshold=read_json(directory/'model_config.json')['selected']['threshold']; baselines[name]=rates(prob,gold,threshold)
        if name=='native': nativeprob=prob; nativeth=threshold
        else: biprob=prob; bith=threshold
    union=((nativeprob>=nativeth)|(biprob>=bith)).astype(float)
    baselines['union_matched_MT']=rates(union,gold,.5)
    oldpred={name:{r['id']:r for r in read_records(directory/'calibration_predictions.jsonl')} for name,directory in [('native',OLD),('bilingual',BILINGUAL)]}
    originalunion=np.asarray([oldpred['native'][cases[i]['id']]['predicted_supported'] or oldpred['bilingual'][cases[i]['id']]['predicted_supported'] for i in ci],dtype=float)
    baselines['union_original_reference_English']=rates(originalunion,gold,.5)
    passed=bool(selected and selected['TPR']>=.8 and selected['FPR']<=baselines['union_matched_MT']['FPR'])
    config={'protocol':PROTOCOL,'input_dim':x.shape[1],'training_cases':len(ti),'calibration_cases':len(ci),'training_groups':178,'calibration_groups':expected_cal,'selected':selected,'all_operating_points':points,'deployment_gate_passed':passed,'baseline_same_clean_rows':baselines,'seed_metrics_at_ensemble_threshold':{str(s):rates(p,gold,selected['threshold']) for s,p in zip(PROTOCOL['head']['seeds'],allpred)} if selected else {},'model_files':model_files,'training_case_sha256':file_hash(OUT/'weak_cases.jsonl'),'embedding_sha256':file_hash(OUT/'encoding/embeddings.npy'),'source_sha256':file_hash(Path(__file__)),'human_semantic_accuracy':None,'human_hallucination_rate':None,'test_qa_evaluations':0}
    put_json(OUT/'history.json',history); put_json(OUT/'model_config.json',config)
    predictions=[]
    for j,i in enumerate(ci):
        c=cases[i]; predictions.append({**c,'support_probability':float(ensemble[j]),'seed_probabilities':{str(s):float(p[j]) for s,p in zip(PROTOCOL['head']['seeds'],allpred)},'native_probability_matched_MT':float(nativeprob[j]),'bilingual_probability_matched_MT':float(biprob[j]),'old_union_pass_matched_MT':bool(union[j]),'predicted_supported':bool(selected and ensemble[j]>=selected['threshold'])})
    put_rows(OUT/'calibration_predictions.jsonl',predictions)
    put_json(OUT/'model_seal.json',{'model_config_sha256':file_hash(OUT/'model_config.json'),'calibration_predictions_sha256':file_hash(OUT/'calibration_predictions.jsonl'),'models':model_files,'before_any_v16_generated_Dev_scoring':True})
    print(json.dumps({'selected':selected,'baselines':baselines,'deployment_gate_passed':passed},ensure_ascii=False),flush=True)

def predict(cases,manifest,vec):
    from safetensors.torch import load_file
    from fact_support_v1 import network
    import torch
    cfg=read_json(OUT/'model_config.json'); seal=read_json(OUT/'model_seal.json')
    if file_hash(OUT/'model_config.json')!=seal['model_config_sha256'] or cfg['source_sha256']!=file_hash(Path(__file__)): raise ValueError('Frozen support model changed')
    if not cfg['selected']: raise ValueError('No eligible calibration threshold')
    if not cases: return []
    torch.set_num_threads(4); x=torch.tensor(answer_features(cases,manifest,vec)); predictions=[]
    for rel,h in cfg['model_files'].items():
        if file_hash(ROOT/rel)!=h: raise ValueError('Head weights changed')
        state=load_file(str(ROOT/rel),device='cpu'); net=network(state['mean'],state['scale']); net.load_state_dict(state); net.eval()
        with torch.inference_mode(): predictions.append(torch.sigmoid(net(x)).numpy())
    prob=np.asarray(predictions).mean(0)
    return [{'id':c['id'],'support_probability':float(p),'threshold':cfg['selected']['threshold'],'support_pass':bool(p>=cfg['selected']['threshold']),'assessment':'weak_model_support_not_human_fact','calibration_gate_passed':cfg['deployment_gate_passed']} for c,p in zip(cases,prob,strict=True)]

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('stage',choices=['prepare','translate','encode','train']); a=p.parse_args()
    if a.stage=='train':
        from resources import ResourceSampler
        with ResourceSampler(gpu=False,interval=2) as monitor: train()
        put_json(OUT/'training_resources.json',monitor.summary())
    else: globals()[a.stage]()
