"""Offline report reproduction, stdlib only. Never opens Test data or calls a model."""
from pathlib import Path
from collections import Counter, defaultdict
import argparse, csv, hashlib, json, math, unicodedata
BASE=Path(__file__).resolve().parents[1]

def load(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))
def rows(p):
    return [json.loads(x) for x in p.read_text(encoding='utf-8-sig').splitlines() if x.strip()]
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def table(p,data):
    if not data:return
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
def check(ok,message):
    if not ok:raise ValueError(message)
def close(a,b):return math.isclose(float(a),float(b),abs_tol=1e-12,rel_tol=1e-12)
def norm(t):
    t=unicodedata.normalize('NFKC',str(t)).casefold()
    return ' '.join(''.join(' ' if unicodedata.category(c).startswith(('P','S')) else c for c in t).split())
def score(answer,aliases,abstain):
    if abstain:return {'em':0.0,'token_f1':0.0}
    p=norm(answer);pt=p.split();best=0.0
    for a in aliases:
        gt=norm(a).split();overlap=sum((Counter(pt)&Counter(gt)).values())
        best=max(best,2*overlap/(len(pt)+len(gt)) if pt and gt else 0.0)
    return {'em':float(bool(p) and any(p==norm(a) for a in aliases)),'token_f1':best}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output-dir',type=Path,default=BASE/'复现/复算结果')
    args=ap.parse_args();out=args.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    inputs=load(BASE/'核验/input_manifest.json');hash_count=0
    for rec in inputs:
        p=BASE/rec['path'];check(p.is_file(),'Missing input '+rec['path'])
        check(sha(p)==rec['sha256'],'Input hash mismatch '+rec['path']);hash_count+=1
    dev=rows(BASE/'数据/dev.jsonl');check(len(dev)==196,'Expected Dev196')
    dm={r['key']:r for r in dev};check(len(dm)==196,'Duplicate Dev key')
    comp=rows(BASE/'数据/v16_comparison.jsonl');check(len(comp)==144,'Expected 144 normal outputs')
    cm={r['record_id']:r for r in comp};check(len(cm)==144,'Duplicate record ID')
    outputs=rows(BASE/'数据/v16_outputs.jsonl');om={r['record_id']:r for r in outputs}
    check(len(outputs)==151 and len(om)==151,'Expected 151 archived normal/control outputs')
    grouped=defaultdict(list);detail=[]
    for r in comp:
        check(r['key'] in dm,'Unknown Dev key')
        check(r['reference_aliases']==dm[r['key']]['native_aliases'],'Reference changed')
        check(r['gold_doc_id']==dm[r['key']]['gold_doc_id'],'Gold doc changed')
        check(r['human_semantic_accuracy'] is None and r['human_hallucination_label']=='','Synthetic human label')
        src=om[r['record_id']]
        check(src['raw_Hausa_answer']==r['raw_Hausa_answer'],'Output answer changed')
        check(src['parsed']['abstain']==r['abstain'],'Output refusal flag changed')
        for form,answer_field,metric_field in [('raw','raw_Hausa_answer','raw_metrics'),('localized','localized_Hausa_answer','localized_metrics')]:
            m=score(r[answer_field],dm[r['key']]['native_aliases'],r['abstain'])
            for k,v in m.items():check(close(v,r[metric_field][k]),'Stored lexical metric mismatch '+r['record_id']+' '+form+' '+k)
            if form=='raw':
                detail.append({'record_id':r['record_id'],'key':r['key'],'cohort':r['cohort'],'arm':r['arm'],'em':m['em'],'token_f1':m['token_f1'],'abstain':r['abstain']})
                grouped[(r['cohort'],r['arm'])].append((r,m))
    report=load(BASE/'数据/v16_report_data.json');summary=[]
    for (cohort,arm),items in grouped.items():
        n=len(items);em_count=int(sum(m['em'] for r,m in items));f1=sum(m['token_f1'] for r,m in items)/n
        answered=sum(not r['abstain'] for r,m in items);corrections=sum(r['correction_calls'] for r,m in items)
        contract=sum(bool(om[r['record_id']]['effective_raw_contract_valid']) for r,m in items)
        v={'cohort':cohort,'arm':arm,'n':n,'em_count':em_count,'em':em_count/n,'token_f1':f1,'answered_by_flag':answered,'abstained_by_flag':n-answered,'answer_coverage_by_flag':answered/n,'correction_calls':corrections,'contract_valid':contract}
        saved=report['summary']['cohorts'][cohort][arm]['raw_Hausa']
        for k in ['n','em_count','em','token_f1','correction_calls']:check(close(v[k],saved[k]),'Aggregate mismatch '+arm+' '+k)
        check(answered==saved['answered'],'Coverage mismatch')
        check(contract==report['summary']['cohorts'][cohort][arm]['contract_pass'],'Contract summary mismatch')
        summary.append(v)
    main36=load(BASE/'数据/main_comparison_36.json');check(len(main36)==36,'Expected 36 main comparison records')
    keys=set(r['key'] for r in main36);check(len(keys)==12,'Expected 12 common questions')
    for arm in ['A_native','B_monolingual','G_R5_checked']:
        ar=[r for r in main36 if r['arm']==arm];check(len(ar)==12 and {r['key'] for r in ar}==keys,'Unpaired main comparison '+arm)
    for r in main36:
        for k in ['key','arm','cohort','English_answer','raw_Hausa_answer','abstain','raw_metrics']:
            check(r[k]==cm[r['record_id']][k],'Main row changed '+k)
    rankfiles={'B_monolingual':'B_monolingual_rankings.jsonl','C_translation_BM25':'C_translation_BM25_rankings.jsonl','D_crosslingual_E5':'D_crosslingual_E5_rankings.jsonl','Dprime_density':'Dprime_density_rankings.jsonl','E_R5':'E_R5_rankings.jsonl'}
    reference_retrieval=load(BASE/'数据/retrieval_summary.json')['retrieval'];retrieval=[]
    rank_checks=0
    for method,filename in rankfiles.items():
        rr=rows(BASE/'数据'/filename)
        check(len(rr)==196 and {r['key'] for r in rr}==set(dm),'Ranking set mismatch '+method)
        for r in rr:
            ds=[x['doc_id'] for x in r['top20']];check(len(ds)==20 and len(set(ds))==20,'Invalid top20')
            gold=dm[r['key']]['gold_doc_id'];rank=ds.index(gold)+1 if gold in ds else None
            check(rank==r['gold_rank'] if rank is not None else r['gold_rank']>20,'Saved gold rank contradicts top20')
            rank_checks+=1
        for scope,subset in [('all_Dev196',rr),('new_generation_Dev12',[r for r in rr if r['key'] in keys])]:
            n=len(subset);v={'method':method,'scope':scope,'n':n}
            for k in [1,3,20]:
                hits=sum(dm[r['key']]['gold_doc_id'] in [x['doc_id'] for x in r['top20'][:k]] for r in subset)
                v['hit_at_'+str(k)]=hits;v['recall_at_'+str(k)]=hits/n
                check(hits==reference_retrieval[method][scope]['hit_at_'+str(k)],'Retrieval hit mismatch')
            retrieval.append(v)
    review=load(BASE/'数据/reference_fact_review_machine.json');check(len(review)==36,'Missing machine review rows')
    check({r['record_id'] for r in review}=={r['record_id'] for r in main36},'Machine review changed population')
    factgroups=defaultdict(list)
    for r in review:
        src=cm[r['record_id']];ref=dm[r['key']]
        check(r['English_answer']==src['English_answer'] and r['raw_Hausa_answer']==src['raw_Hausa_answer'],'Review answer changed')
        check(r['reference_quote'] in ref['gold_context_original'],'Review quote not in frozen reference')
        check(r['classification'] in ['supported','contradicted','undetermined','abstained'],'Invalid machine class')
        check(r['reason_zh'] and not r['human_review'],'Missing machine review reason')
        check(r['human_semantic_accuracy'] is None and r['human_hallucination_label']=='','Machine labels masquerade as human')
        if src['abstain']:check(r['classification']=='abstained','Flagged refusal misclassified')
        factgroups[r['arm']].append(r)
    facts=[]
    for arm,items in factgroups.items():
        c=Counter(r['classification'] for r in items);n=len(items);answered=n-c['abstained'];d=c['supported']+c['contradicted']
        facts.append({'arm':arm,'n':n,'supported':c['supported'],'contradicted':c['contradicted'],'undetermined':c['undetermined'],'abstained_by_content':c['abstained'],'abstained_by_flag':sum(r['original_abstain_flag'] for r in items),'nonabstained_English':answered,'determinate':d,'reference_conflict_determinate':c['contradicted']/d if d else None,'determinate_coverage':d/answered if answered else None,'conflict_lower_bound':c['contradicted']/answered if answered else None,'conflict_upper_bound':(c['contradicted']+c['undetermined'])/answered if answered else None})
    table(out/'accuracy_all144.csv',detail);table(out/'qa_summary.csv',summary);table(out/'retrieval_summary.csv',retrieval);table(out/'machine_reference_review_summary.csv',facts)
    table(out/'machine_reference_review_36.csv',[{k:(json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v) for k,v in r.items() if not k.startswith('human_')} for r in review])
    result={'status':'passed','input_hashes_checked':hash_count,'dev_questions':196,'normal_outputs_recomputed':144,'lexical_forms_recomputed_per_output':2,'archived_outputs_with_controls':151,'main_comparison_outputs':36,'main_common_questions':12,'retrieval_methods':5,'top20_rank_records_verified':rank_checks,'machine_reference_reviews':36,'machine_judgments_independently_semantically_validated':False,'test_records_opened':0,'model_calls':0,'network_calls':0,'qa_summary':summary,'retrieval':retrieval,'machine_reference_review':facts,'limits':['Recomputes cached output metrics, not generation or retraining.','Does not validate the semantic truth of manually authored machine review judgments.','English companion reference-conflict diagnostics are not validated Hausa hallucination rates.','Development-only evidence; no independent Test performance claim.']}
    save(out/'verification.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ['qa_summary','retrieval','machine_reference_review','limits']},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
