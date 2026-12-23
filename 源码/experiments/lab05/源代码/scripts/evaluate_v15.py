"""Evaluate only sealed Dev outputs; human correctness/hallucination fields stay empty."""
from __future__ import annotations
import csv,json,statistics
from collections import Counter,defaultdict
from pathlib import Path
from common import ROOT,read_json,read_records,file_hash,answer_metrics,normalize_answer,digest
from qa_v15 import OUT,load_plan,saved_rows,verify_execution
from verification_v15 import numeric_tokens
from localize_v15 import DIR,validate
from translation_v15 import put_json,put_rows
EVAL=OUT/'evaluation'

def metrics(answer,aliases,abstain):
    result=answer_metrics(answer,aliases,abstain)
    # Legacy normalized EM strips signs. Also expose a signed-number-preserving diagnostic.
    result['signed_numeric_em']=float(not abstain and bool(normalize_answer(answer)) and any(normalize_answer(answer)==normalize_answer(a) and Counter(numeric_tokens(answer))==Counter(numeric_tokens(a)) for a in aliases))
    return result

def aggregate(rows,field):
    n=len(rows); answered=[r for r in rows if r['abstain'] is not True]; calls=sum(r['generation_calls'] for r in rows);wall=sum(r['generation_wall_s'] for r in rows)
    count=sum(r[field]['em'] for r in rows); signed=sum(r[field]['signed_numeric_em'] for r in rows)
    return {'n':n,'em_count':int(count),'em':count/n if n else None,'token_f1':sum(r[field]['token_f1'] for r in rows)/n if n else None,'signed_numeric_em_count':int(signed),'signed_numeric_em':signed/n if n else None,'answered':len(answered),'abstained':n-len(answered),'coverage':len(answered)/n if n else None,'em_among_answered':sum(r[field]['em'] for r in answered)/len(answered) if answered else None,'correction_calls':sum(r['correction_calls'] for r in rows),'generation_calls':calls,'generation_wall_s':wall,'mean_generation_wall_s_per_question':wall/n if n else None,'human_semantic_accuracy':None,'human_hallucination_rate':None}

def paired(rows,scope,left,right,field):
    a={r['key']:r for r in rows if r['cohort']==scope and r['arm']==left}; b={r['key']:r for r in rows if r['cohort']==scope and r['arm']==right}; keys=sorted(a.keys()&b.keys())
    wins=sum(a[k][field]['em']>b[k][field]['em'] for k in keys);losses=sum(a[k][field]['em']<b[k][field]['em'] for k in keys)
    return {'cohort':scope,'left':left,'right':right,'output':field,'n':len(keys),'left_only_exact':wins,'right_only_exact':losses,'same_em':len(keys)-wins-losses,'delta_em':(wins-losses)/len(keys) if keys else None,'statistical_superiority_claim':False}

def main():
    validate(); seal=read_json(DIR/'seal.json')
    if file_hash(DIR/'outputs.jsonl')!=seal['sha256']:raise ValueError('Localized outputs changed')
    initial=load_plan('initial');correction=load_plan('correction');audits={p['phase']:verify_execution(p) for p in [initial,correction]}
    first=saved_rows(initial);second=saved_rows(correction);all_saved={**first,**second};requests={r['request_id']:r for p in [initial,correction] for r in p['requests']};children={r['pipeline_parent_request_id']:r['request_id'] for r in correction['requests']}
    outputs=read_records(DIR/'outputs.jsonl')
    # This is the first answer-reference access in this script, after both decision seals.
    dev={r['key']:r for r in read_records(ROOT/'data/dev.jsonl')};corpus={r['doc_id']:r for r in read_records(ROOT/'data/corpus.jsonl')}
    comparisons=[];controls=[];blind=[];mapping=[]
    for output in outputs:
        if output['negative_control']:
            controls.append({'record_id':output['record_id'],'arm':output['arm'],'key':output['key'],'abstain':output['parsed']['abstain'],'empty_answer':not output['raw_Hausa_answer'] and not output['localized_Hausa_answer'],'contract_valid':output['contract_valid'],'decision':output['decision'],'correction_calls':output['correction_calls']});continue
        gold=dev[output['key']];aliases=gold['native_aliases'];p=output['parsed'];genids=[output['initial_request_id']]
        if output['correction_calls']:genids.append(children[output['initial_request_id']])
        costs=[all_saved[rid] for rid in genids];evidence_ids=[r['doc_id'] for r in output['evidence']]
        row={k:output[k] for k in ['record_id','key','question','cohort','arm','original_arm','initial_request_id','selected_request_id','decision','correction_calls','generation_calls','raw_Hausa_answer','localized_Hausa_answer','localization']}
        row.update({'English_answer':p.get('answer_en',''),'abstain':p['abstain'],'contract_valid':output['contract_valid'],'raw_metrics':metrics(output['raw_Hausa_answer'],aliases,p['abstain']),'localized_metrics':metrics(output['localized_Hausa_answer'],aliases,p['abstain']),'reference_aliases':aliases,'gold_document_in_top3':gold['gold_doc_id'] in evidence_ids if evidence_ids else None,'gold_doc_id':gold['gold_doc_id'],'provided_doc_ids':evidence_ids,'selected_evidence_id':p.get('evidence_id'),'selected_evidence_quote':p.get('evidence_quote',''),'generation_wall_s':sum(r['client_wall_s'] for r in costs),'prompt_tokens':sum(r['ollama_final'].get('prompt_eval_count',0) for r in costs),'generated_tokens':sum(r['ollama_final'].get('eval_count',0) for r in costs),'human_semantic_accuracy':None,'human_hallucination_label':''})
        comparisons.append(row)
        for form,answer in [('raw',output['raw_Hausa_answer']),('uniform_localization',output['localized_Hausa_answer'])]:
            blind_id=digest({'salt':'v15-blind-review','record':row['record_id'],'form':form})[:16]
            original_evidence='\n\n'.join('['+d['citation_id']+'] '+(corpus[d['doc_id']]['title'] or '')+'\n'+corpus[d['doc_id']]['text'] for d in output['evidence'] if d['doc_id'] in corpus)
            shown='\n\n'.join('['+d['citation_id']+'] '+d['title']+'\n'+d['text'] for d in output['evidence'])
            blind.append({'blind_id':blind_id,'question_Hausa':output['question'],'question_English_automatic':output['question_translation'],'answer_Hausa':answer,'abstain':p['abstain'],'reference_Hausa_aliases':json.dumps(aliases,ensure_ascii=False),'evidence_shown_to_model':shown,'original_English_source_for_translation_audit':original_evidence,'selected_quote':p.get('evidence_quote',''),'human_semantic_correct':'','human_unsupported_fact':'','human_Hausa_quality':'','human_translation_faithfulness':'','reviewer':'','notes':''})
            mapping.append({'blind_id':blind_id,'record_id':row['record_id'],'key':row['key'],'cohort':row['cohort'],'arm':row['arm'],'answer_form':form})
    put_rows(EVAL/'comparison.jsonl',comparisons);put_rows(EVAL/'controls.jsonl',controls);put_rows(EVAL/'blind_mapping.jsonl',sorted(mapping,key=lambda r:r['blind_id']))
    groups={}
    for cohort in sorted({r['cohort'] for r in comparisons}):
        groups[cohort]={}
        for arm in sorted({r['arm'] for r in comparisons if r['cohort']==cohort}):
            subset=[r for r in comparisons if r['cohort']==cohort and r['arm']==arm]
            groups[cohort][arm]={'raw_Hausa':aggregate(subset,'raw_metrics'),'uniform_localization':aggregate(subset,'localized_metrics'),'translation_changed':sum(r['localization']['changed'] for r in subset),'translation_guard_accepted':sum(r['localization']['translation_accepted'] for r in subset)}
    pairs=[]
    for left,right in [('E_R5_MT','D_crosslingual'),('E_R5_MT','Dprime_density'),('G_R5_checked','E_R5_MT'),('F_D_checked','D_crosslingual'),('G_R5_checked','F_D_checked'),('G_R5_checked','C_translation_BM25'),('G_R5_checked','B_monolingual'),('G_R5_checked','A_native')]:
        for field in ['raw_metrics','localized_metrics']:pairs.append(paired(comparisons,'new_Dev12',left,right,field))
    for field in ['raw_metrics','localized_metrics']:pairs.append(paired(comparisons,'exposed_pilot24','G_R5_checked','E_R5_MT',field))
    summary={'cohorts':groups,'paired_comparisons':pairs,'execution':audits,'actual_total_generation_calls':sum(r['requests'] for r in audits.values()),'control_outputs':len(controls),'control_abstentions':sum(r['abstain'] is True and r['empty_answer'] and r['contract_valid'] for r in controls),'reference_access_policy':'only after final answer choices and localization were sealed','independent_test':False,'test_evaluations':0,'human_semantic_accuracy':None,'human_hallucination_rate':None,'metric_caveat':'EM/token F1 are lexical diagnostics; neither measures human factual correctness. Refusals remain in the denominator.','development_caveat':'R5 model selection used all Dev196. New12 are new generation questions, not an independent test. Pilot24 are repeatedly exposed.','module_cost_caveat':'A and B omit the automatic English question helper; A/B versus improved methods are system comparisons. D/Dprime/E share the helper.','retrieval_summary':read_json(ROOT/'results/retrieval_v15_20261218/summary.json'),'translation_corpus_summary':read_json(ROOT/'results/translation_v15_20261218/corpus_summary_final.json'),'evaluation_code_sha256':file_hash(Path(__file__)),'outputs_sha256':seal['sha256'],'decision_sha256':read_json(OUT/'decision_seal.json')['sha256']}
    put_json(EVAL/'summary.json',summary)
    review=EVAL/'blind_human_review_pending.csv'
    if not review.exists():
        with review.open('x',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(blind[0]));writer.writeheader();writer.writerows(sorted(blind,key=lambda r:r['blind_id']))
    put_json(EVAL/'artifact_seal.json',{'files':{p.relative_to(EVAL).as_posix():file_hash(p) for p in EVAL.iterdir() if p.is_file() and p.name!='artifact_seal.json'},'test_labels_accessed':False,'human_labels_filled':0})
    print(json.dumps({'cohorts':groups,'actual_generation_calls':summary['actual_total_generation_calls'],'valid_control_refusals':summary['control_abstentions'],'control_outputs':len(controls),'human_review_rows':len(blind)},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
