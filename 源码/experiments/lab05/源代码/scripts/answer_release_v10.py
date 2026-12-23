"""Reusable, label-free decision policy for R5 + bilingual support checking.
Replays saved v8 initials and at most one v9 correction; never calls the LLM.
"""
from __future__ import annotations
import os
os.environ.update(MKL_THREADING_LAYER='SEQUENTIAL',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',USE_TF='0')
import argparse,copy,csv,json,re,unicodedata
from pathlib import Path
import numpy as np
from common import ROOT,read_json,read_records,file_hash,answer_metrics
from finalize_correction_v7 import present
from answer_corrected_v7 import answer_occurs,word_hints
from fact_support_v1 import features,network,no_other_model

OUT=ROOT/'results/answer_release_v10_20261218'
OLD=ROOT/'results/fact_support_v1_20261218'
NEW=ROOT/'results/fact_support_bilingual_v2_20261218'
INITIAL=ROOT/'results/answer_constrained_v8_20261218'
REVIEW=ROOT/'results/answer_binary_review_v9_20261218'
LEXICON=ROOT/'results/reranker_bilingual_v4_20261218/lexicon.json'
FUNCTION_WORDS=set('a an the what who which there has have had was were did are is how many much first year when where from with for and does do can be been being ever to of in on at by as it its this that than among within'.split())
POLICY={
 'version':'r5_bilingual_evidence_guard_v10',
 'reranker':'results/reranker_aligned_v5_20261218/selected.safetensors',
 'candidate_policy':'same_Dprime_top20_R5_top3_no_gold_injection',
 'max_corrections':1,
 'selection':'keep_accepted_initial_else_accept_single_correction_else_abstain',
 'nonboolean_support':'either_frozen_verifier_plus_exact_answer_span_and_translation_guards',
 'boolean_support':'both_frozen_verifiers_plus_Train_word_coverage_and_polarity_clause_guard',
 'lexical_confidence':.90,'minimum_training_occurrences':2,
 'english_runtime_source':'model_generated_translation_only',
 'development_adaptation':True,'test_evaluations':0,
 'human_semantic_accuracy':None,'human_hallucination_rate':None,
 'limitations':['Model probabilities are weak support scores, not factual truth.','The union of two support branches favors coverage and can increase false positives; report its calibration separately.','Binary lexical and clause guards are conservative and can reject valid paraphrases.','These eight Dev examples have been repeatedly inspected; they are not an independent test.']}

def put_json(file,obj):
    file.parent.mkdir(parents=True,exist_ok=True)
    if file.exists():
        if read_json(file)!=obj:raise RuntimeError('Immutable output differs: '+str(file))
        return
    with file.open('x',encoding='utf-8',newline='\n') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')

def put_rows(file,rows):
    if file.exists():
        if read_records(file)!=rows:raise RuntimeError('Immutable rows differ: '+str(file))
        return
    file.parent.mkdir(parents=True,exist_ok=True)
    with file.open('x',encoding='utf-8',newline='\n') as f:
        for row in rows:f.write(json.dumps(row,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n')

def words(text):
    text=unicodedata.normalize('NFKD',text.casefold())
    return set(re.findall(r'[^\W_]+',''.join(c for c in text if not unicodedata.combining(c))))

def binary_translation_coverage(question,translation,evidence,lexicon):
    """Unknown source words are uncertainty, never an inferred yes/no label."""
    translated=words(translation);quoted=words(evidence);details=[];unresolved=[]
    for token in sorted(t for t in words(question) if len(t)>=3 and not t.isdigit()):
        values=lexicon['table'].get(token,{});freq=lexicon['frequency'].get(token,0)
        ranked=sorted(values.items(),key=lambda x:(-x[1],x[0]));top=ranked[0] if ranked else ('',0.)
        function_mass=sum(p for w,p in values.items() if w in FUNCTION_WORDS)
        if token in translated and token in quoted:reason='copied_token_in_translation_and_evidence'
        elif freq>=2 and function_mass>=.9:reason='training_function_word_alignment'
        elif freq>=2 and top[1]>=.9 and top[0] in translated:reason='training_content_word_alignment'
        else:reason='unresolved_source_word';unresolved.append(token)
        details.append({'source_token':token,'reason':reason,'training_occurrences':freq,'top_alignment':list(top)})
    return {'pass':not unresolved,'unresolved':unresolved,'tokens':details}

def stem(token):
    if len(token)>5 and token.endswith('ing'):token=token[:-3]
    elif len(token)>4 and token.endswith('ed'):token=token[:-2]
    elif len(token)>4 and token.endswith('s'):token=token[:-1]
    return token[:-1] if len(token)>4 and token.endswith('e') else token

def binary_clause_guard(translation,answer,evidence):
    content={stem(w) for w in words(translation) if w not in FUNCTION_WORDS and w not in {'not','no'}}
    if not content:return {'pass':False,'reason':'no_specific_predicate'}
    expected_negative=answer.casefold()=='no'
    for clause in re.split(r'(?<=[.!?;])\s+',evidence):
        tokens=words(clause);covered={stem(w) for w in tokens}
        negated=bool(tokens&{'no','not','never','none','without'})
        if content<=covered and negated==expected_negative:
            return {'pass':True,'reason':'predicate_and_polarity_share_clause','matched_clause':clause}
    return {'pass':False,'reason':'no_clause_covering_specific_predicate_and_polarity','required_terms':sorted(content)}

def assess(question,candidate,score,lexicon):
    parsed,changes=present(candidate['parsed']);reasons=[];details={}
    if parsed['abstain'] is True:return {'accepted':False,'reasons':['explicit_abstention'],'normalized':parsed,'presentation_changes':changes,'checks':details,'scores':score}
    if not candidate['contract_validation'].get('contract_valid') or not parsed.get('citation_ids_valid') or not parsed.get('evidence_quote'):
        reasons.append('invalid_contract_or_missing_verified_citation')
    if any(not re.search(r'(?<!\w)'+re.escape(h['English'])+r'(?!\w)',parsed['question_translation'],re.I) for h in word_hints(question)):
        reasons.append('missing_high_confidence_Train_word_sense')
    if score is None:reasons.append('missing_support_score')
    else:
        boolean=parsed.get('answer_en','').casefold() in {'yes','no'}
        if boolean:
            if not score['both_support_pass']:reasons.append('binary_support_disagreement_or_low_score')
            details['translation']=binary_translation_coverage(question,parsed['question_translation'],parsed['evidence_quote'],lexicon)
            details['predicate']=binary_clause_guard(parsed['question_translation'],parsed['answer_en'],parsed['evidence_quote'])
            if not details['translation']['pass']:reasons.append('unresolved_binary_question_translation')
            if not details['predicate']['pass']:reasons.append('specific_binary_claim_not_explicit_in_cited_clause')
        else:
            if not score['either_support_pass']:reasons.append('both_support_branches_below_threshold')
            if not answer_occurs(parsed.get('answer_en',''),parsed['evidence_quote']):reasons.append('answer_not_contiguously_in_cited_span')
    return {'accepted':not reasons,'reasons':reasons,'normalized':parsed,'presentation_changes':changes,'checks':details,'scores':score}

def choose(question,initial,corrections,scores,lexicon):
    if len(corrections)>1:raise ValueError('At most one correction per initial request')
    candidates=[initial]+corrections
    assessments=[assess(question,c,scores.get(c['request_id']),lexicon) for c in candidates]
    accepted=next((i for i,a in enumerate(assessments) if a['accepted']),None)
    if accepted is None:
        final=copy.deepcopy(assessments[0]['normalized'])
        final.update(abstain=True,answer='',answer_en='',citations=[],evidence_id='ABSTAIN',evidence_quote='')
        selected=None;decision='abstain_no_candidate_passes'
    else:
        final=assessments[accepted]['normalized'];selected=candidates[accepted]['request_id']
        decision='retain_verified_initial' if accepted==0 else 'accept_single_verified_correction'
    return {'final':final,'selected_request_id':selected,'decision':decision,'assessments':[{'request_id':c['request_id'],'stage':'initial' if i==0 else 'single_correction',**a} for i,(c,a) in enumerate(zip(candidates,assessments,strict=True))],'correction_calls':len(corrections)}

def rate_table(rows,predicate):
    positive=[r for r in rows if r['weak_label']==1];negative=[r for r in rows if r['weak_label']==0]
    tp=sum(predicate(r) for r in positive);fp=sum(predicate(r) for r in negative)
    return {'tp':tp,'fp':fp,'positive_n':len(positive),'negative_n':len(negative),'TPR':tp/len(positive),'FPR':fp/len(negative),'label_status':'weak_synthetic_not_human_gold'}

def infer():
    no_other_model()
    import torch
    from safetensors.torch import load_file
    torch.set_num_threads(4)
    manifest=read_json(NEW/'embedding_manifest.json');assert file_hash(NEW/'embeddings.npy')==manifest['sha256']
    cases=read_records(NEW/'generation_inputs.jsonl');vectors=np.load(NEW/'embeddings.npy',allow_pickle=False)
    state=load_file(str(OLD/'model.safetensors'),device='cpu');net=network(state['mean'],state['scale']);net.load_state_dict(state);net.eval()
    with torch.inference_mode():old_probs=torch.sigmoid(net(torch.tensor(features(cases,manifest,vectors)))).numpy()
    fresh={r['id']:r for r in read_records(NEW/'generation_scores.jsonl')}
    old_threshold=read_json(OLD/'model_config.json')['selected']['threshold'];new_threshold=read_json(NEW/'model_config.json')['selected']['threshold']
    scored=[]
    for c,p1 in zip(cases,old_probs,strict=True):
        p2=fresh[c['id']]['support_probability'];a=float(p1)>=old_threshold;b=p2>=new_threshold
        scored.append({'id':c['id'],'key':c['key'],'candidate_stage':c['candidate_stage'],'native_probability':float(p1),'bilingual_probability':p2,'native_threshold':old_threshold,'bilingual_threshold':new_threshold,'either_support_pass':a or b,'both_support_pass':a and b,'assessment':'weak_model_assessment_not_human_fact'})
    put_rows(OUT/'support_scores.jsonl',scored)
    ca=read_records(OLD/'calibration_predictions.jsonl');cb={r['id']:r for r in read_records(NEW/'calibration_predictions.jsonl')};cal=[]
    for r in ca:
        s=cb[r['id']];assert r['weak_label']==s['weak_label'];a=r['support_probability']>=old_threshold;b=s['support_probability']>=new_threshold
        cal.append({**r,'bilingual_probability':s['support_probability'],'native_pass':a,'bilingual_pass':b,'either_pass':a or b,'both_pass':a and b})
    report={key:rate_table(cal,lambda r,k=key:bool(r[k])) for key in ['native_pass','bilingual_pass','either_pass','both_pass']}
    report['scope']='model_only_operating_points_not_end_to_end_human_accuracy';report['new_threshold_search']=False
    put_json(OUT/'support_calibration.json',report)
    print(json.dumps({'support_candidates':len(scored),'calibration':report}),flush=True)

def aggregate(rows):
    return {'n':len(rows),'em_count':sum(r['em'] for r in rows),'em':sum(r['em'] for r in rows)/len(rows),'token_f1':sum(r['token_f1'] for r in rows)/len(rows)}

def build():
    if (OUT/'summary.json').exists():return verify()
    config=copy.deepcopy(POLICY)
    inputs=[INITIAL/'generation.jsonl',REVIEW/'generation.jsonl',INITIAL/'plan.json',REVIEW/'plan.json',OLD/'model.safetensors',OLD/'model_config.json',NEW/'model.safetensors',NEW/'model_config.json',NEW/'embedding_manifest.json',NEW/'generation_inputs.jsonl',LEXICON,ROOT/'results/reranker_aligned_v5_20261218/selected.safetensors']
    config['input_sha256']={p.relative_to(ROOT).as_posix():file_hash(p) for p in inputs}
    put_json(OUT/'config.json',config)
    if not (OUT/'support_scores.jsonl').exists():infer()
    saved=read_records(INITIAL/'generation.jsonl');review=read_records(REVIEW/'generation.jsonl');initials=[r for r in saved if not r['negative_control']];corrections={}
    for r in review:
        if not r['negative_control']:corrections.setdefault(r['key'],[]).append(r)
    questions={r['key']:r['question'] for r in read_json(INITIAL/'plan.json')['requests'] if not r['negative_control']}
    scores={r['id']:r for r in read_records(OUT/'support_scores.jsonl')};lexicon=read_json(LEXICON);decisions=[]
    for initial in initials:
        key=initial['key'];decision=choose(questions[key],initial,corrections.get(key,[]),scores,lexicon)
        decisions.append({'key':key,'question':questions[key],'initial_request_id':initial['request_id'],**decision,'human_support_label':'','human_semantic_label':'','human_notes':''})
    # Freeze label-free selections before opening any reference aliases for reporting.
    put_rows(OUT/'decisions.jsonl',decisions)
    labels={r['key']:r for r in read_records(ROOT/'data/pilot_dev.jsonl')}
    historical={r['key']:r for r in read_records(ROOT/'results/answer_grounded_v6_20261218/generation.jsonl') if not r['negative_control']}
    finalmetrics=[];rawfinal=[];comparison=[]
    byid={r['request_id']:r for r in initials+review}
    for r in decisions:
        m=answer_metrics(r['final']['answer'],labels[r['key']]['native_aliases'],r['final']['abstain']);finalmetrics.append(m)
        candidate=byid.get(r['selected_request_id']);raw=answer_metrics(candidate['parsed']['answer'],labels[r['key']]['native_aliases'],False) if candidate else {'em':0.,'token_f1':0.};rawfinal.append(raw)
        comparison.append({'key':r['key'],'question':r['question'],'historical_v6_answer':historical[r['key']]['parsed']['answer'],'v8_initial_answer':byid[r['initial_request_id']]['parsed']['answer'],'final_answer':r['final']['answer'],'final_abstain':r['final']['abstain'],'final_metrics':m,'decision':r['decision'],'human_fact_accuracy':None})
    controls=[{'request_id':r['request_id'],'key':r['key'],'abstain':r['parsed']['abstain'],'contract_valid':r['contract_validation']['contract_valid']} for r in saved+review if r['negative_control']]
    summary={'status':'usable_development_release','sample':'same_8_repeatedly_used_Dev_questions','reranker':'R5','historical_v6_raw':aggregate([historical[r['key']]['automatic_metrics'] for r in initials]),'v8_initial_raw':aggregate([r['automatic_metrics'] for r in initials]),'final_selected_before_presentation':aggregate(rawfinal),'final_presented':aggregate(finalmetrics),'answered':sum(not r['final']['abstain'] for r in decisions),'abstained':sum(r['final']['abstain'] for r in decisions),'correction_calls':sum(r['correction_calls'] for r in decisions),'normal_generation_calls':len(initials)+sum(r['correction_calls'] for r in decisions),'control_calls':len(controls),'valid_control_refusals':sum(r['abstain'] and r['contract_valid'] for r in controls),'retained_initial_over_bad_correction':sum(r['correction_calls'] and r['decision']=='retain_verified_initial' for r in decisions),'test_evaluations':0,'human_semantic_accuracy':None,'human_hallucination_rate':None,'not_independent_test':True}
    put_rows(OUT/'comparison.jsonl',comparison);put_rows(OUT/'controls.jsonl',controls);put_json(OUT/'summary.json',summary)
    reviewfile=OUT/'human_review_pending.csv'
    if not reviewfile.exists():
        fields=['key','question','final_answer','evidence_quote','human_semantic_correct','human_citation_supported','human_Hausa_quality','human_notes']
        with reviewfile.open('x',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
            for r in decisions:w.writerow({'key':r['key'],'question':r['question'],'final_answer':r['final']['answer'],'evidence_quote':r['final']['evidence_quote']})
    verify()

def verify():
    cfg=read_json(OUT/'config.json')
    for name,h in cfg['input_sha256'].items():assert file_hash(ROOT/name)==h,name
    rows=read_records(OUT/'decisions.jsonl');scores={r['id']:r for r in read_records(OUT/'support_scores.jsonl')}
    initial={r['key']:r for r in read_records(INITIAL/'generation.jsonl') if not r['negative_control']};review={}
    for r in read_records(REVIEW/'generation.jsonl'):
        if not r['negative_control']:review.setdefault(r['key'],[]).append(r)
    lexicon=read_json(LEXICON)
    for r in rows:
        again=choose(r['question'],initial[r['key']],review.get(r['key'],[]),scores,lexicon)
        assert all(r[k]==v for k,v in again.items()),r['key']
        p=r['final'];assert 0<=r['correction_calls']<=1
        if p['abstain']:assert not p['answer'] and not p['answer_en'] and not p['citations'] and not p['evidence_quote']
        else:assert p['citation_ids_valid'] and p['evidence_quote']
    put_json(OUT/'decision_verification.json',{'status':'verified','rows':len(rows),'replayed_without_generation':True,'zero_new_generation_calls':True,'inputs_unchanged':True,'human_fields_unfilled':all(r['human_support_label']==r['human_semantic_label']==r['human_notes']=='' for r in rows)})
    print(json.dumps(read_json(OUT/'summary.json'),ensure_ascii=False),flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',choices=['build','verify']);args=parser.parse_args();globals()[args.stage]()
if __name__=='__main__':main()
