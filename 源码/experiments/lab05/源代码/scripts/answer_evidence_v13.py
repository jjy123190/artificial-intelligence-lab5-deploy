"""Deterministic evidence recovery; no generation and no evaluation labels in decisions.
All candidates originate in already supplied R5 passages. Frozen verifiers recheck them.
"""
from __future__ import annotations
import os
os.environ.update(MKL_THREADING_LAYER='SEQUENTIAL',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',USE_TF='0')
import argparse,copy,csv,json,re,unicodedata
from collections import Counter,defaultdict
from common import ROOT,read_json,read_records,file_hash,digest,answer_metrics
from answer_release_v10 import put_json,put_rows,OLD,NEW,LEXICON,assess,words,stem,FUNCTION_WORDS,binary_clause_guard
from answer_corrected_v7 import answer_occurs
from finalize_correction_v7 import present
NAME='answer_evidence_v13_20261218';OUT=ROOT/'results'/NAME
SOURCES=['answer_constrained_v8_20261218','answer_binary_review_v9_20261218','answer_expanded_v11_20261218','answer_recovery_v12_20261218']
MONTHS='January February March April May June July August September October November December'.split()
MON='(?:'+'|'.join(MONTHS)+')'
DATE=re.compile(r'\b(?:\d{1,2}\s+'+MON+r'(?:\s+\d{4})?|'+MON+r'\s+\d{1,2}(?:,?\s+\d{4})?)\b',re.I)
NUMBER=re.compile(r'(?<![\w.])[+−-]?\d[\d,]*(?:\.\d+)?(?![\w.])')
MONEY=re.compile(r'(?:(?:US\$|USD|GBP|EUR|[$£€])\s*\d[\d,]*(?:\.\d+)?(?:\s*(?:thousand|million|billion|trillion))?|\d[\d,]*(?:\.\d+)?\s*(?:(?:thousand|million|billion|trillion)\s*)?(?:US dollars|dollars|pounds|euros))\b',re.I)
EXTRA_STOP=set('according data amount number total actually state country start begin began career did done happened happen first last ever only'.split())


def tokens(text):
    text=unicodedata.normalize('NFKD',text.casefold())
    return re.findall(r'[^\W_]+',''.join(c for c in text if not unicodedata.combining(c)))


def content(text):
    alias={'people':'population','humans':'population','residents':'population','inhabitants':'population','popular':'common','founded':'establish','established':'establish','began':'start','begin':'start','started':'start','journalism':'journalist','buy':'acquir','bought':'acquir','acquired':'acquir','purchased':'acquir'}
    return {stem(alias.get(w,w)) for w in tokens(text) if w not in FUNCTION_WORDS|EXTRA_STOP and not w.isdigit()}


def english_type(text):
    q=text.casefold()
    if re.search(r'how many|how much|how old|percentage|retirement age|number of',q):return 'quantity'
    if re.search(r'\b(?:what|which)\b.{0,25}\bmonth\b',q):return 'month'
    if re.match(r'^(?:in )?(?:what|which) year\b',q):return 'year'
    if re.match(r'^when\b',q):return 'date'
    if re.match(r'^(?:is|are|was|were|has|have|does|do|did|can)\b',q):return 'boolean'
    return 'other'


def learn_type_cues(train):
    counts=defaultdict(Counter);origins=defaultdict(list)
    for row in train:
        ty=english_type(row['question_en'])
        for t in set(tokens(row['question'])):
            counts[t][ty]+=1;origins[t].append(row['key'])
    quantity={t:{'occurrences':sum(c.values()),'purity':c['quantity']/sum(c.values()),'train_keys':origins[t]} for t,c in counts.items() if sum(c.values())>=3 and c['quantity']/sum(c.values())>=.9}
    # Morphological month disambiguation is licensed only by the Train examples;
    # a bare occurrence of wata (also meaning 'any') never sets a month question.
    month_examples=[r['key'] for r in train if english_type(r['question_en'])=='month' and any(t in {'wata','watan','watanni','watannin'} for t in tokens(r['question']))]
    return {'quantity':quantity,'month_train_keys':month_examples,'source':'train_question_pairs_only','min_occurrences':3,'purity':.9}


def expected_type(question,translation,cues):
    ts=tokens(question)
    if any(t in cues['quantity'] for t in ts):return 'quantity'
    if cues['month_train_keys'] and any(t in {'wata','watan'} and any(x in {'wace','wane','wani'} for x in ts[max(0,i-3):i]) for i,t in enumerate(ts)):return 'month'
    if re.search(r'\b(?:wace|wane|wani)\s+shekara\b',question,re.I):return 'year'
    if 'yaushe' in ts:return 'date'
    return english_type(translation)


def sentences(text):
    # Decimal points and abbreviations such as Inc. stay inside their source sentence.
    ends=[0]
    for m in re.finditer(r'[.!?;]\s+',text):
        before=text[max(0,m.start()-8):m.start()+1]
        if re.search(r'\b(?:Inc|Mr|Mrs|Dr|St|Co)\.$',before):continue
        ends.append(m.end())
    if ends[-1]!=len(text):ends.append(len(text))
    return [text[a:b].strip() for a,b in zip(ends,ends[1:]) if text[a:b].strip()]


def polarity(text):
    t=text.strip().casefold().replace('’',"'")
    return {'yes':'yes','eh':'yes','no':'no',"a'a":'no'}.get(t)


def normalize_candidate(row,req,corpus):
    candidate={k:copy.deepcopy(row[k]) for k in ['request_id','key','parsed','contract_validation','raw_protocol_fields']}
    candidate['source_request_id']=row['request_id'];candidate['source_kind']='saved_model_output';candidate['question']=req['question'];candidate['negative_control']=row['negative_control']
    p,changes=present(candidate['parsed']);candidate['parsed']=p;candidate['transforms']=changes;candidate['score_evidence']=p.get('evidence_quote','')
    spans={s['span_id']:s for s in req['evidence_spans']};span=spans.get(p.get('evidence_id'));candidate['doc_id']=span['doc_id'] if span else None
    candidate['title']=(corpus.get(candidate['doc_id'],{}).get('title') or '') if span else ''
    candidate['hard_errors']=[]
    if p.get('abstain') is False:
        a,b=polarity(p.get('answer','')),polarity(p.get('answer_en',''))
        if a and b and a!=b:candidate['hard_errors'].append('conflicting_bilingual_polarity')
        elif a and b and a==b:
            p['answer_en']=a;p['answer']='Eh' if a=='yes' else "A'a"
            errors=[e for e in candidate['contract_validation'].get('json_schema_errors',[]) if e!='English_answer_not_in_selected_evidence']
            candidate['contract_validation']['contract_valid']=bool(p.get('schema_valid')) and not errors
            candidate['contract_validation']['json_schema_errors']=errors
            candidate['transforms']=list(changes)+['consistent_yes_no_alias_normalization']
    candidate['id']=digest({'source':row['request_id'],'kind':'normalized_original'})
    return candidate


def extraction_candidates(question,translation,ty,req,base):
    if ty not in {'quantity','year','date','month'}:return []
    qcontent=content(translation);qnums={m.group(0) for m in NUMBER.finditer(translation)}
    options=[];titles={e['doc_id']:e.get('article_title') or e.get('title') or '' for e in req['evidence']}
    for span in req['evidence_spans']:
        title=titles[span['doc_id']];text=span['text'];rank=int(span['citation_id'][1:]) if 'citation_id' in span else int(span['span_id'].split('.')[0][1:])
        # Subject anchoring uses only source query / generated translation and actual article metadata.
        anchor=(words(question)|words(translation))&words(title)-FUNCTION_WORDS-EXTRA_STOP
        if not anchor:continue
        for clause in sentences(text):
            matches=[]
            if ty in {'date','month'}:
                for m in DATE.finditer(clause):
                    answer=m.group(0)
                    if ty=='month':answer=re.search(MON,answer,re.I).group(0)
                    matches.append((answer,2+len(content(clause)&qcontent)))
            elif ty=='year':
                if base['parsed'].get('answer_en') and answer_occurs(base['parsed']['answer_en'],clause):
                    matches=[(m.group(0),2+len(content(clause)&qcontent)) for m in re.finditer(r'\b(?:1[0-9]{3}|20[0-9]{2})\b',clause) if m.group(0) in base['parsed']['answer_en']]
            elif re.search(r'\b(?:buy|bought|acquire|acquired|cost|paid|spend|spent|budget|allocated)\b',translation,re.I):
                if content(clause)&{'acquir','cost','paid','spend','spent','budget','allocat'}:
                    matches=[(m.group(0),3+len(content(clause)&qcontent)) for m in MONEY.finditer(clause)]
            else:
                for m in NUMBER.finditer(clause):
                    if m.group(0) in qnums:continue
                    tail=clause[m.end():];following=re.match(r'\s*([\w -]{0,80})',tail)
                    after=' '.join(tokens(following.group(1))[:4]) if following else ''
                    before=' '.join(tokens(clause[:m.start()])[-3:])
                    score=len(content(after)&qcontent)
                    if 'population' in content(before)&qcontent:score+=1
                    if score:matches.append((m.group(0),score))
            for answer,score in matches:
                cand=copy.deepcopy(base);cand['source_kind']='evidence_extraction';cand['source_request_id']=req['request_id'];cand['question']=question;cand['doc_id']=span['doc_id'];cand['title']=title;cand['score_evidence']='Document title: '+title+'\n'+clause
                cand['parsed'].update(answer=answer,answer_en=answer,abstain=False,citations=[span['span_id'].split('.')[0]],evidence_id=span['span_id'],evidence_quote=clause,citation_ids_valid=True,schema_valid=True,question_translation=translation,question_focus=translation)
                cand['contract_validation']={'contract_valid':True,'json_schema_errors':[],'source':'deterministic_contiguous_original_evidence_extraction'};cand['hard_errors']=[]
                cand['transforms']=['minimal_'+ty+'_from_original_evidence'];cand['extraction']={'type':ty,'lexical_score':score,'r5_rank':rank,'subject_anchor':sorted(anchor),'source_span_id':span['span_id'],'source_span_text':text}
                cand['id']=digest({'source':req['request_id'],'type':ty,'answer':answer,'span':span['span_id'],'quote':clause});cand['request_id']=cand['id'];options.append(cand)
    options.sort(key=lambda c:(-c['extraction']['lexical_score'],c['extraction']['r5_rank'],c['id']))
    seen=set();picked=[]
    for c in options:
        signature=(c['parsed']['answer_en'],c['doc_id'])
        if signature in seen:continue
        seen.add(signature);picked.append(c)
        if len(picked)==2:break
    return picked


def shape_guard(question,p,ty):
    answer=p.get('answer_en','');q=p.get('question_translation','');e=p.get('evidence_quote','');reasons=[]
    if ty=='quantity' and not re.search(r'\d',answer):reasons.append('quantity_question_requires_numeric_answer')
    if ty=='quantity' and re.search(r'\b(?:how many|what are)\b',q,re.I) and not NUMBER.fullmatch(answer.strip()):reasons.append('count_answer_contains_unrequested_category_or_values')
    if ty=='date' and re.fullmatch(r'\d{4}',answer.strip()) and DATE.search(e):reasons.append('date_question_has_full_date_but_answer_only_year')
    if ty=='month' and not re.fullmatch(MON,answer.strip(),re.I):reasons.append('month_question_requires_only_month')
    if ty=='year' and not re.fullmatch(r'\d{4}',answer.strip()):reasons.append('year_question_requires_only_year')
    if re.search(r'\b(?:largest|smallest|highest|lowest|richest|most)\b',q,re.I):
        if re.search(r'\b(?:world|globally|worldwide)\b',q,re.I) and not re.search(r'\b(?:world|global|worldwide)\b',e,re.I):reasons.append('superlative_geographic_scope_missing_from_evidence')
        match=re.search(r'\b(?:largest|smallest|highest|lowest|richest|most(?:\s+(?:popular|common))?)\s+(\w+)',q,re.I)
        if match and stem(match.group(1).casefold()) not in {stem(w) for w in words(e)}:reasons.append('superlative_object_missing_from_evidence')
    return reasons


def check_candidate(question,candidate,score,lexicon,cues):
    copyrow=copy.deepcopy(candidate);p=copyrow['parsed'];ty=expected_type(question,p.get('question_translation',''),cues)
    assessment=assess(question,copyrow,score,lexicon)
    reasons=list(assessment['reasons'])+candidate.get('hard_errors',[])
    if p.get('abstain') is False:reasons+=shape_guard(question,p,ty)
    # Model-generated source glosses may resolve an otherwise unknown word only
    # for a fully explicit existential clause; polarity and both learned checks still apply.
    if 'unresolved_binary_question_translation' in reasons and re.match(r'^(?:is|are) there\b',p.get('question_translation',''),re.I):
        gloss=candidate.get('raw_protocol_fields',{}).get('source_gloss',{});unknown=assessment.get('checks',{}).get('translation',{}).get('unresolved',[])
        translated=words(p.get('question_translation',''));evidence=words(p.get('evidence_quote',''))
        covered={t.casefold() for t,g in gloss.items() if words(g)<=translated and {stem(w) for w in words(g)}<={stem(w) for w in evidence}}
        if unknown and set(unknown)<=covered and binary_clause_guard(p['question_translation'],p['answer_en'],p['evidence_quote'])['pass']:
            reasons.remove('unresolved_binary_question_translation');assessment['gloss_resolution']={'source':'same_saved_single_correction','covered':sorted(covered),'independent_translation_guarantee':False}
    assessment.update(reasons=list(dict.fromkeys(reasons)),accepted=not reasons,expected_type=ty,score_context=candidate['score_evidence'])
    return assessment


def prepare():
    if (OUT/'config.json').exists():raise ValueError('Use the frozen existing run or a new version')
    corpus={r['doc_id']:r for r in read_records(ROOT/'data/corpus.jsonl')};train=read_records(ROOT/'data/train.jsonl');cues=learn_type_cues(train)
    cohorts=[];requests={};allrows={};controls=[];inputs=[ROOT/'scripts/answer_evidence_v13.py',ROOT/'data/train.jsonl',ROOT/'data/corpus.jsonl',LEXICON,OLD/'model.safetensors',OLD/'model_config.json',NEW/'model.safetensors',NEW/'model_config.json']
    for name in SOURCES:
        directory=ROOT/'results'/name;plan=read_json(directory/'plan.json');rows=read_records(directory/'generation.jsonl');inputs.extend([directory/'plan.json',directory/'generation.jsonl'])
        requests.update({r['request_id']:r for r in plan['requests']});allrows.update({r['request_id']:r for r in rows})
        for r in rows:
            if r['negative_control']:controls.append(r)
            elif not r.get('pipeline_parent_request_id'):cohorts.append({'key':r['key'],'initial':r['request_id'],'corrections':[]})
    for g in cohorts:
        g['corrections']=[rid for rid,r in allrows.items() if r.get('pipeline_parent_request_id')==g['initial']]
        if len(g['corrections'])>1:raise ValueError('Correction limit exceeded')
    groups=[];cases=[]
    for g in cohorts+[{'key':r['key'],'initial':r['request_id'],'corrections':[],'control':True} for r in controls]:
        candidates=[];question=requests[g['initial']]['question']
        for rid in [g['initial']]+g['corrections']:
            row=allrows[rid];req=copy.deepcopy(requests[rid])
            for e in req['evidence']:e['article_title']=corpus.get(e['doc_id'],{}).get('title') or e.get('article_title') or ''
            base=normalize_candidate(row,req,corpus);base['stage']='initial' if rid==g['initial'] else 'single_correction';candidates.append(base)
            if base['parsed'].get('abstain') is False and base['parsed'].get('evidence_quote') and base['title']:
                titled=copy.deepcopy(base);titled['id']=digest({'source':base['id'],'title':base['title']});titled['request_id']=titled['id'];titled['source_kind']='title_context_recheck';titled['score_evidence']='Document title: '+base['title']+'\n'+base['parsed']['evidence_quote'];candidates.append(titled)
            ty=expected_type(question,base['parsed'].get('question_translation',''),cues)
            candidates.extend(extraction_candidates(question,base['parsed'].get('question_translation',''),ty,req,base))
        unique={c['id']:c for c in candidates};candidates=list(unique.values())
        groups.append({**g,'question':question,'candidates':candidates})
        for c in candidates:
            p=c['parsed']
            if p.get('abstain') is False and p.get('answer_en') and p.get('evidence_quote'):
                cases.append({'id':c['id'],'key':g['key'],'question':question,'question_en':p['question_translation'],'answer_en':p['answer_en'],'evidence':c['score_evidence'],'translation_source':'saved_model_generated_not_Dev_reference','candidate_stage':c['source_kind'],'negative_control':g.get('control',False)})
    cfg={'version':NAME,'sources':SOURCES,'normal_questions':len(cohorts),'new_generation_calls':0,'maximum_generative_corrections_per_parent':1,'candidate_policy':'saved_R5_top3_initial_and_top8_correction_no_gold_injection','type_cues':cues,'threshold_search':False,'thresholds':{'native':.45,'bilingual':.5},'input_sha256':{p.relative_to(ROOT).as_posix():file_hash(p) for p in inputs},'reference_answers_used_for_choices':False,'test_evaluations':0,'human_review_completed':False,'limitations':['Development recovery uses an expanded correction context, not a strict top3 core ablation.','Derived postprocessing candidates are not additional independent model runs.','Weak support scores and EM do not establish human fact accuracy.']}
    put_json(OUT/'config.json',cfg);put_rows(OUT/'candidate_groups.jsonl',groups);put_json(OUT/'support/policy.json',cfg);put_rows(OUT/'support/support_inputs.jsonl',cases)
    print(json.dumps({'prepared_questions':len(cohorts),'controls':len(controls),'candidates_to_score':len(cases),'quantity_cues':list(cues['quantity'])},ensure_ascii=False),flush=True)


def validate():
    cfg=read_json(OUT/'config.json')
    for name,h in cfg['input_sha256'].items():
        if file_hash(ROOT/name)!=h:raise ValueError('Frozen input changed: '+name)
    return cfg


def score_stage(stage):
    validate();import evaluate_answer_batch_v11 as engine
    engine.context=lambda args:(OUT,OUT/'support')
    args=argparse.Namespace(parent='results/answer_expanded_v11_20261218',generation='results/'+NAME)
    getattr(engine,stage)(args)


def finalize():
    cfg=validate();groups=read_records(OUT/'candidate_groups.jsonl');scores={r['id']:r for r in read_records(OUT/'support/support_scores.jsonl')};lexicon=read_json(LEXICON);decisions=[];controls=[]
    for g in groups:
        assessments=[];selected=None
        for c in g['candidates']:
            a=check_candidate(g['question'],c,scores.get(c['id']),lexicon,cfg['type_cues']);assessments.append({'candidate_id':c['id'],'source_kind':c['source_kind'],'source_request_id':c['source_request_id'],**a})
            if a['accepted'] and selected is None:selected=c
        p=copy.deepcopy(selected['parsed'] if selected else g['candidates'][0]['parsed'])
        if selected is None:p.update(abstain=True,answer='',answer_en='',citations=[],evidence_id='ABSTAIN',evidence_quote='')
        d={'key':g['key'],'question':g['question'],'initial_request_id':g['initial'],'final':p,'selected_candidate_id':selected['id'] if selected else None,'selected_source':selected['source_kind'] if selected else 'no_supported_candidate','selected_doc_id':selected['doc_id'] if selected else None,'selected_title':selected['title'] if selected else '', 'assessments':assessments,'generative_corrections':len(g['corrections']),'new_generation_calls':0,'human_semantic_correct':'','human_citation_supported':'','human_notes':''}
        (controls if g.get('control') else decisions).append(d)
    # Decisions must exist before reference aliases are opened for diagnostics.
    put_rows(OUT/'decisions.jsonl',decisions);put_rows(OUT/'controls.jsonl',controls)
    labels={r['key']:r for r in read_records(ROOT/'data/pilot_dev.jsonl')}
    old=read_records(ROOT/'results/answer_release_v10_20261218/decisions.jsonl')+read_records(ROOT/'results/answer_expanded_v11_20261218/frozen_v10_check/decisions.jsonl');before={r['key']:r for r in old};comparison=[]
    for d in decisions:
        ref=labels[d['key']]['native_aliases'];b=before[d['key']]['final'];p=d['final']
        comparison.append({'key':d['key'],'question':d['question'],'before_answer':b['answer'],'before_abstain':b['abstain'],'before_metrics':answer_metrics(b['answer'],ref,b['abstain']),'final_answer':p['answer'],'final_abstain':p['abstain'],'final_metrics':answer_metrics(p['answer'],ref,p['abstain']),'selected_source':d['selected_source'],'human_fact_accuracy':None})
    def aggregate(field):return {'n':len(comparison),'em_count':sum(r[field]['em'] for r in comparison),'em':sum(r[field]['em'] for r in comparison)/len(comparison),'token_f1':sum(r[field]['token_f1'] for r in comparison)/len(comparison)}
    summary={'sample':'24_previously_exposed_pilot_Dev_questions','before_frozen_v10':aggregate('before_metrics'),'v13':aggregate('final_metrics'),'answered':sum(not d['final']['abstain'] for d in decisions),'abstained':sum(d['final']['abstain'] for d in decisions),'recovered_after_abstention':sum(r['before_abstain'] and not r['final_abstain'] for r in comparison),'new_refusals':sum(not r['before_abstain'] and r['final_abstain'] for r in comparison),'controls':len(controls),'control_refusals':sum(d['final']['abstain'] for d in controls),'new_generation_calls':0,'generative_corrections_reused':sum(d['generative_corrections'] for d in decisions),'human_semantic_accuracy':None,'human_hallucination_rate':None,'test_evaluations':0,'independent_test':False}
    put_rows(OUT/'comparison.jsonl',comparison);put_json(OUT/'summary.json',summary)
    review=OUT/'human_review_pending.csv'
    if not review.exists():
        with review.open('x',encoding='utf-8-sig',newline='') as f:
            fields=['key','question','final_answer','evidence_quote','human_semantic_correct','human_citation_supported','human_Hausa_quality','human_notes'];writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
            for d in decisions:writer.writerow({'key':d['key'],'question':d['question'],'final_answer':d['final']['answer'],'evidence_quote':d['final']['evidence_quote']})
    print(json.dumps(summary,ensure_ascii=False),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','encode','infer','finalize']);args=p.parse_args()
    if args.stage in {'encode','infer'}:score_stage(args.stage)
    else:globals()[args.stage]()
if __name__=='__main__':main()
