"""Serial, resumable three-condition local Gemma diagnostic. Does not start any service."""
import argparse, datetime, os, sys, time, urllib.parse
import psutil, requests
from common import *
from pilot_core import make_request, request_identity, evidence_span_diagnostic
from resources import ResourceSampler
from audit_splits import check_dataset

def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()

def plans(config):
    check_dataset()
    sample=read_records(ROOT/'data/pilot_dev.jsonl'); corpus_rows=read_records(ROOT/'data/corpus.jsonl')
    sample_lock=read_json(ROOT/'configs/pilot_sample_lock.json')
    if digest(sample)!=sample_lock['sample_sha256'] or digest(corpus_rows)!=sample_lock['corpus_sha256']: raise ValueError('Locked inputs changed')
    assert all(r['split']=='dev' for r in sample)
    retrieval_rows=read_records(ROOT/'results/pilot_retrieval.jsonl'); retrieval={r['key']:r for r in retrieval_rows}
    rs=read_json(ROOT/'results/retrieval_summary.json')
    if rs['result_sha256']!=file_hash(ROOT/'results/pilot_retrieval.jsonl') or rs['sample_sha256']!=digest(sample): raise ValueError('Retrieval cache mismatch')
    corpus={d['doc_id']:d for d in corpus_rows}; result=[]; conditions=config['conditions']
    for i,row in enumerate(sample):
        order=conditions[i%3:]+conditions[:i%3]
        for condition in order:
            payload,evidence=make_request(row,condition,corpus,retrieval[row['key']],config)
            result.append({'key':row['key'],'condition':condition,'payload':payload,'payload_sha256':digest(payload),'evidence':evidence,
                'gold_evidence_provided':any(e['doc_id']==row['gold_doc_id'] for e in evidence),
                'gold_answer_substring_visible':evidence_span_diagnostic(row,evidence)})
    return sample,result

def preflight(session,base,config):
    host=urllib.parse.urlparse(base).hostname
    if host not in {'localhost','127.0.0.1','::1'}: raise ValueError('Only a loopback Ollama endpoint is permitted by this local experiment')
    def get(endpoint):
        r=session.get(base+endpoint,timeout=5); r.raise_for_status(); return r.json()
    version=get('/api/version'); tags=get('/api/tags'); before=get('/api/ps')
    selected=[x for x in tags.get('models',[]) if x.get('name')==config['model'] or x.get('model')==config['model']]
    if len(selected)!=1: raise ValueError('Required local model is not uniquely installed: '+config['model'])
    model_digest=selected[0]['digest'].removeprefix('sha256:')
    if model_digest!=config['expected_model_manifest_sha256']: raise ValueError('Local model digest differs from audited snapshot')
    r=session.post(base+'/api/show',json={'model':config['model']},timeout=10); r.raise_for_status(); info=r.json()
    fingerprint={'server_version':version.get('version'),'model_digest':model_digest,'show_metadata_sha256':digest(info)}
    return {'at':now(),'fingerprint':fingerprint,'version':version,'selected_model':selected[0],'show':info,'ps_before':before}

def stream_chat(session,base,payload,timeout_s):
    t0=time.perf_counter(); chunks=[]; content=[]; thinking=[]; first_any=None; first_visible=None; final=None
    with session.post(base+'/api/chat',json=payload,stream=True,timeout=(10,timeout_s)) as response:
        response.raise_for_status()
        for line in response.iter_lines(chunk_size=1):
            if not line: continue
            event=json.loads(line)
            if 'error' in event: raise RuntimeError(event['error'])
            chunks.append(event)
            msg=event.get('message',{}); visible=msg.get('content',''); thought=msg.get('thinking','')
            elapsed=time.perf_counter()-t0
            if (visible or thought) and first_any is None: first_any=elapsed
            if visible and first_visible is None: first_visible=elapsed
            content.append(visible); thinking.append(thought)
            if event.get('done'): final=event
    if final is None: raise RuntimeError('Stream ended without done=true')
    return {'content':''.join(content),'thinking':''.join(thinking),'chunks':chunks,'final':final,
        'client_wall_s':time.perf_counter()-t0,'first_any_text_s':first_any,'first_visible_content_s':first_visible}

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--dry-run',action='store_true'); parser.add_argument('--limit',type=int)
    parser.add_argument('--api-base'); args=parser.parse_args()
    config=read_json(ROOT/'configs/pilot.json'); base=(args.api_base or config['api_base']).rstrip('/')
    sample,plan=plans(config); rowmap={r['key']:r for r in sample}
    write_json(ROOT/'results/pilot_request_plan.json',{'created_at':now(),'config':config,'sample_keys':[r['key'] for r in sample],
        'request_count':len(plan),'requests':plan,'input_contract':'Generation payloads contain only the Hausa question and evidence, never reference answers or human translated questions.'})
    if args.dry_run:
        write_json(ROOT/'results/pilot_dry_run.json',{'status':'validated_without_model_calls','at':now(),'planned_requests':len(plan),'model_calls':0})
        if not (ROOT/'results/pilot_run_status.json').exists() or read_json(ROOT/'results/pilot_run_status.json').get('status') == 'paused_for_split_audit':
            write_json(ROOT/'results/pilot_run_status.json',{'status':'ready_not_run','at':now(),'planned_requests':len(plan),'completed_requests':0})
        print(f'Ready: {len(sample)} dev questions, {len(plan)} requests, no model called.'); return
    session=requests.Session(); session.trust_env=False
    try: server=preflight(session,base,config)
    except Exception as e:
        write_json(ROOT/'results/pilot_run_status.json',{'status':'blocked','stage':'local_service_preflight','at':now(),'error':str(e),'planned_requests':len(plan),'model_calls_this_invocation':0,'automatic_service_start':False})
        print('BLOCKED: '+str(e)); raise SystemExit(2)
    write_json(ROOT/'logs/ollama_preflight.json',server)
    code_fingerprint=digest({p:file_hash(ROOT/'scripts'/p) for p in ['common.py','pilot_core.py','run_pilot.py','audit_splits.py','split_rules.py']})
    for item in plan: item['request_id']=request_identity(item['payload'],server['fingerprint'],code_fingerprint)
    log=ROOT/'results/pilot_generation.jsonl'; previous=read_records(log) if log.exists() else []
    completed={r['request_id'] for r in previous if r.get('status')=='completed'}
    if args.limit is not None:
        if args.limit<1: raise ValueError('--limit is a positive question count')
        keys={r['key'] for r in sample[:args.limit]}; active=[p for p in plan if p['key'] in keys]
    else: active=plan
    lockfile=ROOT/'results/pilot_running.lock'
    try: fd=os.open(lockfile,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError: raise RuntimeError('Another run or a stale run lock exists. Verify that no run is active before removing only this lock.')
    os.write(fd,str(os.getpid()).encode()); os.close(fd)
    made=0; error=None; resource_log=ROOT/'logs/generation_resources.jsonl'
    try:
        for item in active:
            if item['request_id'] in completed: continue
            avail=psutil.virtual_memory().available
            if avail < config['minimum_available_ram_gib']*1024**3:
                error=f'Available RAM {avail/1024**3:.2f} GiB is below safety floor; no new model request sent'; break
            row=rowmap[item['key']]; record={k:item[k] for k in ['request_id','key','condition','payload_sha256','evidence','gold_evidence_provided','gold_answer_substring_visible']}
            record.update({'at':now(),'model_fingerprint':server['fingerprint'],'code_fingerprint':code_fingerprint,
                'call_index_this_invocation':made+1,'initial_model_loaded':bool(server['ps_before'].get('models')),'sampling_type':row['sampling_type']})
            print(f"Running {item['key']} {item['condition']}",flush=True)
            try:
                with ResourceSampler(interval=1.0) as monitor:
                    made+=1; result=stream_chat(session,base,item['payload'],config['request_read_timeout_s'])
                raw_path=ROOT/'results/raw'/f"{item['request_id']}.json"; write_json(raw_path,result)
                parsed=validate_output(result['content'],[e['citation_id'] for e in item['evidence']],item['condition']!='closed_book')
                metrics=answer_metrics(parsed['answer'],row['native_aliases'],parsed['abstain'])
                final=result['final']; flags=[]
                if final.get('done_reason')=='length': flags.append('generation_token_limit_reached')
                if final.get('prompt_eval_count',0)>=config['options']['num_ctx']-config['options']['num_predict']-64: flags.append('near_context_budget')
                record.update({'status':'completed','raw_response':result['content'],'parsed':parsed,'automatic_metrics':metrics,
                    'client_wall_s':result['client_wall_s'],'first_any_text_s':result['first_any_text_s'],'first_visible_content_s':result['first_visible_content_s'],
                    'ollama_final':final,'thinking_characters':len(result['thinking']),'runtime_flags':flags,
                    'raw_artifact':str(raw_path.relative_to(ROOT)),'resource_summary':monitor.summary(),
                    'semantic_answer_review':'unreviewed','hausa_language_review':'unreviewed','citation_support_review':'unreviewed',
                    'generation_calls':1,'automatic_repair_calls':0})
                try:
                    ps=session.get(base+'/api/ps',timeout=5); ps.raise_for_status(); record['model_allocation_after']=ps.json()
                except Exception as e: record['allocation_probe_error']=str(e)
                with resource_log.open('a',encoding='utf-8') as f:
                    for s in monitor.samples: f.write(canonical({'request_id':item['request_id'],**s})+'\n')
                completed.add(item['request_id'])
            except Exception as e:
                error=str(e); record.update({'status':'error','error':error})
            with log.open('a',encoding='utf-8') as f:
                f.write(canonical(record)+'\n'); f.flush(); os.fsync(f.fileno())
            if error: break
    finally:
        lockfile.unlink(missing_ok=True)
    total=sum(p['request_id'] in completed for p in plan)
    state={'status':'completed' if total==len(plan) else ('blocked' if error else 'partial'),'at':now(),'planned_requests':len(plan),'completed_requests':total,
       'model_calls_this_invocation':made,'error':error,'model_fingerprint':server['fingerprint'],'code_fingerprint':code_fingerprint,
       'active_request_ids':[p['request_id'] for p in plan]}
    write_json(ROOT/'results/pilot_run_status.json',state); print(canonical(state))
    if error: raise SystemExit(2)
if __name__=='__main__': main()
