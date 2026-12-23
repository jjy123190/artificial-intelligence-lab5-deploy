"""Fixed, auditable local NLLB translation. No reference answers enter translation."""
from __future__ import annotations
import os
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',USE_TF='0',MKL_THREADING_LAYER='SEQUENTIAL')
import argparse,hashlib,json,re,time,unicodedata
from pathlib import Path
from common import ROOT,read_json,read_records,file_hash,digest,write_json
from resources import ResourceSampler
OUT=ROOT/'results/translation_v15_20261218'
SPEC={'model_revision':'38bd1c6a0f58097b26ef7c7cd73a0dcac034350a','quantization':'int8','device':'cpu','beam_size':2,'batch_size':16,'intra_threads':8,'inter_threads':1,'max_input_tokens':384,'max_output_tokens':384,'language_codes':['eng_Latn','hau_Latn'],'sentence_segmentation':'punctuation_then_whitespace_chunks_if_needed','reference_labels_used':False}

def put_json(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():
        if read_json(p)!=x:raise ValueError('Immutable file differs: '+str(p))
    else:
        with p.open('x',encoding='utf-8',newline='\n') as f:json.dump(x,f,ensure_ascii=False,indent=2);f.write('\n')

def put_rows(p,rows):
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():
        if read_records(p)!=rows:raise ValueError('Immutable rows differ: '+str(p))
    else:
        with p.open('x',encoding='utf-8',newline='\n') as f:
            for row in rows:f.write(json.dumps(row,ensure_ascii=False,sort_keys=True)+'\n')

def append(p,row):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('a',encoding='utf-8',newline='\n') as f:f.write(json.dumps(row,ensure_ascii=False,sort_keys=True)+'\n');f.flush();os.fsync(f.fileno())

def prepare():
    dev=read_records(ROOT/'data/dev.jsonl');public=[{k:r[k] for k in ['key','question','split_group_id','gold_doc_id']} for r in dev]
    # gold_doc_id is retained only in a separate evaluation file, never in translation/prompt input.
    put_rows(OUT/'dev_public.jsonl',[{k:r[k] for k in ['key','question','split_group_id']} for r in public])
    exposed=set();sources={}
    for p in sorted((ROOT/'results').glob('answer_*/plan.json')):
        keys=read_json(p).get('sample_keys',[])
        if keys:exposed.update(keys);sources[p.relative_to(ROOT).as_posix()]=file_hash(p)
    cal=read_json(ROOT/'results/fact_support_v1_20261218/config.json')['calibration_keys']
    excluded=exposed|set(cal);groups={r['split_group_id'] for r in dev if r['key'] in excluded}
    candidates=[r for r in public if r['split_group_id'] not in groups]
    candidates.sort(key=lambda r:hashlib.sha256(('v15-new-dev-20261218:'+r['key']).encode()).hexdigest())
    selected=[];chosen_groups=set()
    for r in candidates:
        if r['split_group_id'] in chosen_groups:continue
        selected.append({k:r[k] for k in ['key','question','split_group_id']});chosen_groups.add(r['split_group_id'])
        if len(selected)==12:break
    if len(selected)!=12:raise ValueError('Insufficient eligible new Dev groups')
    put_rows(OUT/'new_dev12.jsonl',selected)
    put_json(OUT/'sample_lock.json',{'n':12,'keys':[r['key'] for r in selected],'selection':'first 12 unique groups by fixed SHA256 salt after excluding past-generation and verifier-calibration groups','previously_generated_keys':sorted(exposed),'calibration_keys':cal,'excluded_group_count':len(groups),'generation_plan_sources':sources,'dev_sha256':file_hash(ROOT/'data/dev.jsonl'),'test_evaluations':0,'independent_test':False,'reason_not_independent':'R5 model selection has already used all 196 Dev questions; this is new generation evidence only'})
    put_json(OUT/'translation_config.json',SPEC)
    print(json.dumps({'public_questions':len(public),'new_dev_questions':len(selected),'excluded_groups':len(groups)}),flush=True)

class Translator:
    def __init__(self):
        import ctranslate2
        from transformers import AutoTokenizer
        conv=read_json(ROOT/'results/nllb_conversion_v15.json');directory=ROOT/'models/nllb-600m-ct2-int8-v15'
        for name,h in conv['files'].items():
            if file_hash(directory/name)!=h:raise ValueError('Converted MT model changed')
        self.tokenizer=AutoTokenizer.from_pretrained(ROOT/'models/nllb-600m-v15',local_files_only=True,trust_remote_code=False,src_lang='eng_Latn')
        self.model=ctranslate2.Translator(str(directory),device='cpu',compute_type='int8',inter_threads=1,intra_threads=8)
    def tokens(self,text,source):
        self.tokenizer.src_lang=source
        return self.tokenizer.convert_ids_to_tokens(self.tokenizer.encode(text,add_special_tokens=True,truncation=False))
    def translate(self,texts,source,target):
        tokenized=[self.tokens(t,source) for t in texts]
        if any(len(t)>SPEC['max_input_tokens'] for t in tokenized):raise ValueError('MT input exceeds declared budget; split explicitly')
        start=time.perf_counter()
        results=self.model.translate_batch(tokenized,target_prefix=[[target]]*len(texts),beam_size=SPEC['beam_size'],max_batch_size=SPEC['batch_size'],max_input_length=0,max_decoding_length=SPEC['max_output_tokens'],return_scores=True)
        elapsed=time.perf_counter()-start;rows=[]
        for text,tokens,result in zip(texts,tokenized,results,strict=True):
            hypothesis=result.hypotheses[0]
            if hypothesis and hypothesis[0]==target:hypothesis=hypothesis[1:]
            output=self.tokenizer.decode(self.tokenizer.convert_tokens_to_ids(hypothesis),skip_special_tokens=True).strip()
            rows.append({'source':text,'translation':output,'source_language':source,'target_language':target,'input_tokens':len(tokens),'output_tokens':len(hypothesis),'hit_output_limit':len(hypothesis)>=SPEC['max_output_tokens']-1,'score':float(result.scores[0]),'batch_wall_s':elapsed,'batch_items':len(texts),'input_sha256':digest(text),'reference_labels_used':False})
        return rows
    def segments(self,text):
        parts=[]
        for sentence in re.split(r'(?<=[.!?])\s+',text.strip()):
            if not sentence:continue
            if len(self.tokens(sentence,'eng_Latn'))<=SPEC['max_input_tokens']:parts.append(sentence);continue
            words=sentence.split();current=[]
            for word in words:
                if current and len(self.tokens(' '.join(current+[word]),'eng_Latn'))>SPEC['max_input_tokens']:
                    parts.append(' '.join(current));current=[]
                current.append(word)
            if current:parts.append(' '.join(current))
        if ' '.join(' '.join(parts).split())!=' '.join(text.split()):raise ValueError('Sentence splitting lost source text')
        return parts

def smoke():
    t=Translator();texts=['Sau nawa ana yin ku a Nigeria?','Wace shekara Nijar ta sami yanci?','Wanene babban mai shari’a?']
    with ResourceSampler(gpu=False,interval=2) as monitor:
        rows=t.translate(texts,'hau_Latn','eng_Latn')
        back=t.translate(['2 February 1989','March','US$1 billion','Nigeria is a country in West Africa.'],'eng_Latn','hau_Latn')
    put_json(OUT/'smoke.json',{'translations':rows+back,'resources':monitor.summary(),'human_quality_review':False})
    print(json.dumps(rows+back,ensure_ascii=False),flush=True)

def run_tasks(name,items,source,target):
    cfg={'name':name,'spec':SPEC,'tasks_sha256':digest(items),'script_sha256':file_hash(Path(__file__))}
    put_json(OUT/(name+'_plan.json'),cfg);journal=OUT/(name+'_segments.jsonl')
    saved=read_records(journal) if journal.exists() else [];byid={r['id']:r for r in saved}
    if len(byid)!=len(saved):raise ValueError('Duplicate translated segment')
    expected={r['id']:r for r in items}
    for r in saved:
        if r['id'] not in expected or r['source']!=expected[r['id']]['source']:raise ValueError('Translation input changed')
    todo=[r for r in items if r['id'] not in byid]
    if not todo:return byid
    translator=Translator();todo.sort(key=lambda r:(len(translator.tokens(r['source'],source)),r['id']))
    with ResourceSampler(gpu=False,interval=2) as monitor:
        for i in range(0,len(todo),SPEC['batch_size']):
            batch=todo[i:i+SPEC['batch_size']];rows=translator.translate([r['source'] for r in batch],source,target)
            for item,row in zip(batch,rows,strict=True):
                row={**item,**row};append(journal,row);byid[row['id']]=row
            if i%128==0 or i+SPEC['batch_size']>=len(todo):print(json.dumps({'task':name,'saved':len(byid),'total':len(items)}),flush=True)
    write_json(OUT/(name+'_resources.json'),monitor.summary());return byid

def questions():
    public=read_records(OUT/'dev_public.jsonl');items=[{'id':r['key'],'key':r['key'],'source':r['question']} for r in public]
    saved=run_tasks('questions',items,'hau_Latn','eng_Latn');put_rows(OUT/'question_translations.jsonl',[saved[r['id']] for r in items])

def corpus():
    source=read_records(ROOT/'data/corpus.jsonl');taskfile=OUT/'corpus_tasks.jsonl'
    if taskfile.exists():items=read_records(taskfile)
    else:
        translator=Translator();items=[]
        for d in source:
            for field in ['title','text']:
                for i,segment in enumerate(translator.segments(d[field] or '')):
                    items.append({'id':digest({'doc':d['doc_id'],'field':field,'part':i,'source':segment}),'doc_id':d['doc_id'],'field':field,'part':i,'source':segment})
        put_rows(taskfile,items);del translator
    saved=run_tasks('corpus',items,'eng_Latn','hau_Latn');index={}
    for item in items:index.setdefault((item['doc_id'],item['field']),[]).append(saved[item['id']])
    translated=[]
    for d in source:
        rows=sorted(index[(d['doc_id'],'text')],key=lambda r:r['part']);titles=sorted(index.get((d['doc_id'],'title'),[]),key=lambda r:r['part']);text=' '.join(r['translation'] for r in rows)
        source_digits=re.findall(r'\d+(?:[.,]\d+)*',d['text']);target_digits=re.findall(r'\d+(?:[.,]\d+)*',text)
        translated.append({'doc_id':d['doc_id'],'title':' '.join(r['translation'] for r in titles),'text':text,'source_text_sha256':digest(d['text']),'source_corpus_sha256':file_hash(ROOT/'data/corpus.jsonl'),'mt_segments':len(rows),'segment_ids':[r['id'] for r in rows],'source_digits':source_digits,'target_digits':target_digits,'digits_changed':sorted(source_digits)!=sorted(target_digits),'hit_output_limit':any(r['hit_output_limit'] for r in rows),'human_translation_verified':False})
    put_rows(OUT/'corpus_ha.jsonl',translated);put_json(OUT/'corpus_summary.json',{'documents':len(translated),'same_ids_same_documents':True,'segments_including_titles':len(items),'digits_changed_documents':sum(r['digits_changed'] for r in translated),'output_limit_documents':sum(r['hit_output_limit'] for r in translated),'manual_translation_review':False,'query_labels_used':False,'test_qa_opened':False,'caveat':'Sentence-wise research MT can mistranslate facts; digit changes are diagnostic flags, not judged errors.'})
    print(json.dumps(read_json(OUT/'corpus_summary.json')),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','smoke','questions','corpus']);args=p.parse_args();globals()[args.action]()
