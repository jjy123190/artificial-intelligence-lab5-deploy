"""Post-seal Dev-only evaluation of v16 replay. Human labels and Test metrics stay empty."""
from __future__ import annotations
import csv,json,copy
from collections import Counter
from pathlib import Path
from common import ROOT,read_json,read_records,file_hash,digest
from translation_v15 import put_json,put_rows
from evaluate_v15 import metrics,aggregate,paired
import verification_v16 as v16
import localize_v16 as localization
OUT=v16.OUT;DIR=OUT/'evaluation'

def main():
    localization.validate();seal=read_json(localization.DIR/'seal.json')
    if file_hash(localization.DIR/'outputs.jsonl')!=seal['sha256']:raise ValueError('Localized output seal mismatch')
    if file_hash(OUT/'decisions.jsonl')!=read_json(OUT/'decision_seal.json')['sha256']:raise ValueError('Decision seal mismatch')
    initial,first=v16.source_initial();correction,second=v16.source_corrections()
    with v16.runner_directory(OUT):audit=v16.runner.verify_execution(correction)
    children={r['pipeline_parent_request_id']:r['request_id'] for r in correction['requests']};saved={**first,**second};outputs=read_records(localization.DIR/'outputs.jsonl')
    # Only here, after decisions and both answer forms are immutable, are Dev labels loaded.
    dev={r['key']:r for r in read_records(ROOT/'data/dev.jsonl')};corpus={r['doc_id']:r for r in read_records(ROOT/'data/corpus.jsonl')}
    comparisons=[];controls=[];blind=[];mapping=[]
    for output in outputs:
        p=output['parsed']
        if output['negative_control']:
            controls.append({'record_id':output['record_id'],'arm':output['arm'],'key':output['key'],'abstain':p['abstain'],'empty_answer':not output['raw_Hausa_answer'] and not output['localized_Hausa_answer'],'contract_valid':output['contract_valid'],'decision':output['decision'],'correction_calls':output['correction_calls']});continue
        gold=dev[output['key']];aliases=gold['native_aliases'];genids=[output['initial_request_id']]
        if output['correction_calls']:genids.append(children[output['initial_request_id']])
        costs=[saved[rid] for rid in genids];docids=[r['doc_id'] for r in output['evidence']]
        fields=['record_id','key','question','cohort','arm','original_arm','initial_request_id','selected_request_id','decision','correction_calls','generation_calls','raw_Hausa_answer','localized_Hausa_answer','localization','origin']
        row={k:output[k] for k in fields};row.update(English_answer=p.get('answer_en',''),abstain=p['abstain'],contract_valid=output['contract_valid'],localized_contract_valid=output['effective_localized_contract_valid'],raw_metrics=metrics(output['raw_Hausa_answer'],aliases,p['abstain']),localized_metrics=metrics(output['localized_Hausa_answer'],aliases,p['abstain']),reference_aliases=aliases,gold_document_in_top3=gold['gold_doc_id'] in docids if docids else None,gold_doc_id=gold['gold_doc_id'],provided_doc_ids=docids,selected_evidence_id=p.get('evidence_id'),selected_evidence_quote=p.get('evidence_quote',''),generation_wall_s=sum(r['client_wall_s'] for r in costs),prompt_tokens=sum(r['ollama_final'].get('prompt_eval_count',0) for r in costs),generated_tokens=sum(r['ollama_final'].get('eval_count',0) for r in costs),human_semantic_accuracy=None,human_hallucination_label='')
        comparisons.append(row)
        for form,answer in [('raw',output['raw_Hausa_answer']),('uniform_localization',output['localized_Hausa_answer'])]:
            blind_id=digest({'salt':'v16-blind-review','record':row['record_id'],'form':form})[:16]
            shown='\n\n'.join('['+d['citation_id']+'] '+d['title']+'\n'+d['text'] for d in output['evidence'])
            original='\n\n'.join('['+d['citation_id']+'] '+(corpus[d['doc_id']]['title'] or '')+'\n'+corpus[d['doc_id']]['text'] for d in output['evidence'] if d['doc_id'] in corpus)
            blind.append({'blind_id':blind_id,'question_Hausa':output['question'],'question_English_automatic':output['question_translation'],'answer_Hausa':answer,'abstain':p['abstain'],'reference_Hausa_aliases':json.dumps(aliases,ensure_ascii=False),'evidence_shown_to_model':shown,'original_English_source_for_translation_audit':original,'selected_quote':p.get('evidence_quote',''),'human_semantic_correct':'','human_unsupported_fact':'','human_Hausa_quality':'','human_translation_faithfulness':'','reviewer':'','notes':''})
            mapping.append({'blind_id':blind_id,'record_id':row['record_id'],'key':row['key'],'cohort':row['cohort'],'arm':row['arm'],'answer_form':form})
    groups={}
    for cohort in sorted({r['cohort'] for r in comparisons}):
        groups[cohort]={}
        for arm in sorted({r['arm'] for r in comparisons if r['cohort']==cohort}):
            subset=[r for r in comparisons if r['cohort']==cohort and r['arm']==arm]
            groups[cohort][arm]={'raw_Hausa':aggregate(subset,'raw_metrics'),'uniform_localization':aggregate(subset,'localized_metrics'),'contract_pass':sum(r['contract_valid'] for r in subset),'translation_changed':sum(r['localization']['changed'] for r in subset)}
    pairs=[]
    for cohort in groups:
        for left,right in [('G_R5_checked','E_R5_MT'),('F_D_checked','D_crosslingual'),('G_R5_checked','F_D_checked'),('G_R5_checked','A_native'),('G_R5_checked','B_monolingual')]:
            for field in ['raw_metrics','localized_metrics']:
                p=paired(comparisons,cohort,left,right,field)
                if p['n']:pairs.append(p)
    old_rows=read_records(v16.SOURCE/'evaluation/comparison.jsonl');old={(r['cohort'],r['arm'],r['key']):r for r in old_rows};version_pairs=[];changed=[]
    for cohort in groups:
        for arm in ['F_D_checked','G_R5_checked']:
            subset=[r for r in comparisons if r['cohort']==cohort and r['arm']==arm]
            if not subset:continue
            for field in ['raw_metrics','localized_metrics']:
                gains=sum(r[field]['em']>old[(cohort,arm,r['key'])][field]['em'] for r in subset);losses=sum(r[field]['em']<old[(cohort,arm,r['key'])][field]['em'] for r in subset)
                version_pairs.append({'cohort':cohort,'arm':arm,'output':field,'n':len(subset),'v16_only_exact':gains,'v15_only_exact':losses,'same_em':len(subset)-gains-losses,'delta_em':(gains-losses)/len(subset),'statistical_superiority_claim':False})
            for r in subset:
                prior=old[(cohort,arm,r['key'])]
                if any(r[k]!=prior[k] for k in ['raw_Hausa_answer','English_answer','abstain','decision']):changed.append({'key':r['key'],'cohort':cohort,'arm':arm,'v15':{k:prior[k] for k in ['raw_Hausa_answer','English_answer','abstain','decision','raw_metrics']},'v16':{k:r[k] for k in ['raw_Hausa_answer','English_answer','abstain','decision','raw_metrics']},'reference_aliases':r['reference_aliases']})
    decisions=read_records(OUT/'decisions.jsonl');reasons=Counter(reason for d in decisions for reason in d['initial_assessment']['reasons'])
    summary={'cohorts':groups,'paired_comparisons':pairs,'v15_v16_paired_comparisons':version_pairs,'initial_rejection_reasons':dict(reasons),'actual_new_generation_calls':len(second),'frozen_initial_calls_reused_for_baselines':len(first),'replayed_checked_initials':len(decisions),'new_execution_audit':audit,'new_corrections_accepted':sum(d['decision']=='accept_single_checked_correction' for d in decisions),'control_outputs':len(controls),'control_valid_empty_refusals':sum(r['abstain'] is True and r['empty_answer'] and r['contract_valid'] for r in controls),'normal_outputs':len(comparisons),'checked_final_contracts_passed':sum(r['contract_valid'] for r in comparisons if r['arm'] in {'F_D_checked','G_R5_checked'}),'human_semantic_accuracy':None,'human_hallucination_rate':None,'human_labels_filled':0,'test_qa_evaluations':0,'independent_test':False,'development_caveat':'All questions are exposed Dev; R5 used Dev196 for model selection. Old24 and new12 are separate generation cohorts, not independent tests.','metric_caveat':'EM/F1 are lexical diagnostics; refusals remain in the denominator. Neither 1-EM nor verifier rejection rate is a hallucination rate.','replay_caveat':'All baseline initials are exactly reused. Only F/G verification and newly recorded bounded corrections change. Model/guard effects are combined, not separately causal.','reference_access_policy':'read Dev answer labels only after immutable decisions and localization outputs','default_answer_form':'raw_Hausa','decision_sha256':file_hash(OUT/'decisions.jsonl'),'outputs_sha256':seal['sha256'],'code_sha256':file_hash(Path(__file__))}
    put_rows(DIR/'comparison.jsonl',comparisons);put_rows(DIR/'controls.jsonl',controls);put_rows(DIR/'changed_answers.jsonl',changed);put_rows(DIR/'blind_mapping.jsonl',sorted(mapping,key=lambda r:r['blind_id']));put_json(DIR/'summary.json',summary)
    review=DIR/'blind_human_review_pending.csv'
    if not review.exists():
        with review.open('x',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(blind[0]));writer.writeheader();writer.writerows(sorted(blind,key=lambda r:r['blind_id']))
    put_json(DIR/'artifact_seal.json',{'files':{p.name:file_hash(p) for p in DIR.iterdir() if p.is_file() and p.name!='artifact_seal.json'},'human_labels_filled':0,'test_qa_read':False})
    print(json.dumps({'cohorts':groups,'new_calls':len(second),'accepted_corrections':summary['new_corrections_accepted'],'control_refusals':summary['control_valid_empty_refusals'],'v15_v16_pairs':version_pairs},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
