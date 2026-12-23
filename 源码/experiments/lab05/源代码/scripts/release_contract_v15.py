"""Audit final output contracts independently of inherited raw-candidate validity flags.
This export does not change answers, evidence, selection, abstentions or metrics.
It is sealed before reference-answer evaluation.
"""
from __future__ import annotations
import copy,json
from pathlib import Path
from common import ROOT,read_json,read_records,file_hash
from translation_v15 import put_json,put_rows
from qa_v15 import OUT,load_plan
DEST=ROOT/'results/development_release_v15_20261218'

def check_contract(parsed,item):
    reasons=[];answer=parsed.get('answer');english=parsed.get('answer_en');abstain=parsed.get('abstain')
    if not isinstance(answer,str) or not isinstance(english,str):return False,['answer_type']
    if len(answer)>160 or len(english)>160:reasons.append('answer_length')
    if type(abstain) is not bool:reasons.append('abstain_type')
    closed=item['arm']=='A_native';sid=parsed.get('evidence_id')
    if closed:
        q=parsed.get('question_translation')
        if not isinstance(q,str) or not q.strip() or len(q)>320:reasons.append('native_question_translation')
    if abstain is True:
        if answer.strip() or english.strip():reasons.append('nonempty_abstention')
        if not closed and (sid!='ABSTAIN' or parsed.get('citations',[]) or parsed.get('evidence_quote','')):reasons.append('abstention_has_citation')
    elif abstain is False:
        if not answer.strip() or not english.strip():reasons.append('empty_answer')
        if not closed:
            span=next((s for s in item['evidence_spans'] if s['span_id']==sid),None)
            if span is None:reasons.append('citation_not_provided')
            elif parsed.get('evidence_quote')!=span['text'] or parsed.get('citations')!=[span['citation_id']]:reasons.append('citation_lookup_mismatch')
    return not reasons,reasons

def main():
    initial=load_plan('initial');index={r['request_id']:r for r in initial['requests']}
    source=OUT/'localization/outputs.jsonl'
    if file_hash(source)!=read_json(OUT/'localization/seal.json')['sha256']:raise ValueError('Localized result seal failed')
    outputs=read_records(source);rows=[]
    for r in outputs:
        p=r['parsed'];valid,reasons=check_contract(p,index[r['initial_request_id']])
        response={'answer_en':p.get('answer_en',''),'answer':r['localized_Hausa_answer'],'abstain':p['abstain']}
        if r['original_arm']=='A_native':response={'question_translation':p['question_translation'],**response}
        else:response['evidence_id']=p.get('evidence_id','ABSTAIN')
        # Recheck the published language form too; all original data stay preserved.
        localized=copy.deepcopy(p);localized['answer']=r['localized_Hausa_answer'];local_valid,local_reasons=check_contract(localized,index[r['initial_request_id']])
        rows.append({**r,'source_contract_flag':r['contract_valid'],'effective_raw_contract_valid':valid,'effective_localized_contract_valid':local_valid,'contract_reasons':reasons,'localized_contract_reasons':local_reasons,'canonical_response':response,'answer_content_changed_by_contract_audit':False})
    put_rows(DEST/'outputs.jsonl',rows)
    counts={}
    for cohort in sorted({r['cohort'] for r in rows}):
        counts[cohort]={}
        for arm in sorted({r['arm'] for r in rows if r['cohort']==cohort}):
            part=[r for r in rows if r['cohort']==cohort and r['arm']==arm]
            counts[cohort][arm]={'n':len(part),'source_flag_pass':sum(r['source_contract_flag'] for r in part),'effective_raw_contract_pass':sum(r['effective_raw_contract_valid'] for r in part),'effective_localized_contract_pass':sum(r['effective_localized_contract_valid'] for r in part),'valid_empty_refusals':sum(r['parsed']['abstain'] is True and not r['raw_Hausa_answer'] and not r['localized_Hausa_answer'] and r['effective_raw_contract_valid'] and r['effective_localized_contract_valid'] for r in part)}
    summary={'scope':'final-output protocol, not factual support','cohorts':counts,'metadata_flag_disagreements':sum(r['source_contract_flag']!=r['effective_raw_contract_valid'] for r in rows),'correction_reason':'The frozen v15 finalizer inherits schema_valid from a rejected initial candidate when it emits a canonical refusal. This additive export recomputes final compliance without changing any answer or selection. Original flags and files are preserved.','reference_answers_used':False,'source_sha256':file_hash(source),'outputs_sha256':file_hash(DEST/'outputs.jsonl'),'code_sha256':file_hash(Path(__file__)),'new_model_calls':0}
    put_json(DEST/'contract_audit.json',summary);print(json.dumps(summary,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
