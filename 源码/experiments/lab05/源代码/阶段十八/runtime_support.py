"""Isolated runtime, adapted verbatim from the sealed stage16 implementation."""
import hashlib,json,os,subprocess,time
from datetime import datetime
from pathlib import Path
import requests,psutil
import baseline_protocol as bp
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent.parent
S1=HERE.parent/'阶段一基线_20261220'
PORT=11440
BASE='http://127.0.0.1:'+str(PORT)
MANIFEST=Path('E:/Ollama/models/manifests/registry.ollama.ai/library/gemma4/e2b')
BLOB=Path('E:/Ollama/models/blobs/sha256-'+bp.BLOB_SHA256)
def now():return datetime.now().astimezone().isoformat()
def canonical(v):return bp.canonical(v)
def digest(v):return bp.digest(v)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def readj(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def rows(p):return [json.loads(x) for x in Path(p).read_text(encoding='utf-8-sig').splitlines() if x.strip()]
def put(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def append(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('a',encoding='utf-8') as f:f.write(canonical(v)+'\n')
def putrows(p,rs):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(''.join(canonical(r)+'\n' for r in rs),encoding='utf-8')
def session():
 s=requests.Session();s.trust_env=False;return s
def status(phase,**kw):
 v={'at':now(),'phase':phase,**kw};tmp=HERE/'progress.tmp';put(tmp,v);os.replace(tmp,HERE/'progress.json');print(canonical(v),flush=True)


def ensure_runtime():
 s=session();owner=HERE/'runtime/owner.json'
 if owner.exists():
  o=readj(owner);p=psutil.Process(o['pid']);assert abs(p.create_time()-o['create_time'])<.1,'Owner PID reused'
  assert 'ollama.exe' in ' '.join(p.cmdline()).lower();s.get(BASE+'/api/version',timeout=10).raise_for_status();return s
 assert not any(c.status=='LISTEN' and c.laddr.port==PORT for c in psutil.net_connections(kind='tcp')),'Dedicated port occupied'
 env=os.environ.copy();env.update(OLLAMA_HOST=f'127.0.0.1:{PORT}',OLLAMA_MODELS='E:/Ollama/models',OLLAMA_LLM_LIBRARY='cuda_v12',OLLAMA_NUM_PARALLEL='1',OLLAMA_MAX_LOADED_MODELS='1',OLLAMA_LOAD_TIMEOUT='10m',OLLAMA_KEEP_ALIVE='30m',OLLAMA_DEBUG='1')
 owner.parent.mkdir(exist_ok=True)
 with (owner.parent/'ollama.log').open('ab') as log:
  p=subprocess.Popen(['rtk','proxy','E:/Ollama/app/ollama.exe','serve'],env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW)
 put(owner,{'pid':p.pid,'create_time':psutil.Process(p.pid).create_time(),'base_url':BASE,'at':now()})
 for _ in range(60):
  assert p.poll() is None,'Owned runtime exited'
  try:s.get(BASE+'/api/version',timeout=1).raise_for_status();return s
  except requests.RequestException:time.sleep(.5)
 raise RuntimeError('Runtime did not become ready')

def load_model(s):
 expected=readj(S1/'model_identity.json');actual=s.post(BASE+'/api/show',json={'model':bp.MODEL},timeout=20);actual.raise_for_status();info=actual.json()
 assert sha(MANIFEST)==expected['manifest_sha256']
 for k in ['details','template','model_info']:assert info[k]==expected['show'][k],('model identity',k)
 assert sorted(line.split() for line in info.get('parameters','').splitlines() if line.strip())==expected['show']['parameters']
 version=s.get(BASE+'/api/version',timeout=10).json();assert version==expected['version']
 assert sha('E:/Ollama/app/ollama.exe')==expected['ollama_exe_sha256']
 assert sha('E:/Ollama/app/lib/ollama/llama-server.exe')==expected['runner_exe_sha256']
 path=HERE/'runtime/model_identity.json'
 if not path.exists():
  assert sha(BLOB)==bp.BLOB_SHA256
  put(path,{'at':now(),'reference_identity_sha256':sha(S1/'model_identity.json'),'manifest_sha256':bp.MANIFEST_SHA256,'verified_blob_sha256':bp.BLOB_SHA256,'version':version,'model':bp.MODEL})
 r=s.post(BASE+'/api/generate',json={'model':bp.MODEL,'stream':False,'keep_alive':'30m','options':bp.OPTIONS},timeout=(5,600));r.raise_for_status()
 status('Gemma_loaded',model=bp.MODEL,available_ram_gb=round(psutil.virtual_memory().available/2**30,2))

def owned_processes():
 owner=readj(HERE/'runtime/owner.json');p=psutil.Process(owner['pid']);assert abs(p.create_time()-owner['create_time'])<.1
 return [p]+p.children(recursive=True)

def runner_info():
 found=[]
 for p in owned_processes():
  try:
   cmd=p.cmdline()
   if p.name().lower()=='llama-server.exe' and '--model' in cmd and Path(cmd[cmd.index('--model')+1]).resolve()==BLOB.resolve():found.append({'pid':p.pid,'port':int(cmd[cmd.index('--port')+1]),'create_time':p.create_time()})
  except psutil.Error:continue
 assert len(found)==1,found
 return found[0]

class TokenCounter:
 def __init__(self):
  self.base='http://127.0.0.1:'+str(runner_info()['port']);self.s=session();self.path=HERE/'token_counts.jsonl';self.cache={}
  if self.path.exists():self.cache={r['text_sha256']:r['count'] for r in rows(self.path)}
 def count(self,text):
  h=hashlib.sha256(text.encode()).hexdigest()
  if h not in self.cache:
   r=self.s.post(self.base+'/tokenize',json={'content':text,'add_special':False,'parse_special':False},timeout=15);r.raise_for_status();tokens=r.json()['tokens'];assert isinstance(tokens,list) and all(isinstance(x,int) for x in tokens)
   self.cache[h]=len(tokens);append(self.path,{'text_sha256':h,'count':len(tokens),'model_manifest_sha256':bp.MANIFEST_SHA256})
  return self.cache[h]

def unload(s):
 r=s.post(BASE+'/api/generate',json={'model':bp.MODEL,'keep_alive':0,'stream':False},timeout=(5,90));r.raise_for_status()
 assert not s.get(BASE+'/api/ps',timeout=10).json()['models']
 append(HERE/'runtime/events.jsonl',{'at':now(),'action':'unloaded'})

def call(s,body,key,role):
 rid=digest({'freeze_sha256':sha(HERE/'freeze.json'),'model_identity_sha256':sha(HERE/'runtime/model_identity.json'),'payload':body});folder=HERE/'raw'/rid
 if (folder/'result.json').exists():
  old=readj(folder/'result.json');assert old['payload_sha256']==digest(body) and old['response_sha256']==sha(folder/'response.ndjson');return old
 assert not folder.exists(),'Indeterminate/failed request retained; do not auto-retry'
 folder.mkdir(parents=True);put(folder/'payload.json',body);put(folder/'started.json',{'at':now(),'key':key,'role':role,'request_id':rid,'payload_sha256':digest(body),'freeze_sha256':sha(HERE/'freeze.json')})
 parts=[];final=None;start=time.perf_counter()
 with (folder/'response.ndjson').open('xb') as out:
  with s.post(BASE+'/api/chat',data=canonical(body).encode(),headers={'Content-Type':'application/json'},stream=True,timeout=(5,600)) as response:
   response.raise_for_status()
   for line in response.iter_lines():
    if not line:continue
    out.write(line+b'\n');out.flush();event=json.loads(line)
    if event.get('error'):raise RuntimeError(event['error'])
    parts.append(event.get('message',{}).get('content',''))
    if event.get('done'):assert final is None;final=event
 assert final and final['model']==bp.MODEL and final.get('eval_count',0)>0
 assert final.get('prompt_eval_count',0)+128<=4096,'Insufficient frozen output margin'
 raw=''.join(parts)
 try:obj=json.loads(raw)
 except ValueError:obj=None
 record={'request_id':rid,'key':key,'role':role,'payload_sha256':digest(body),'response_sha256':sha(folder/'response.ndjson'),'raw':raw,'object':obj,'usage':{k:final.get(k) for k in ['prompt_eval_count','eval_count','done_reason','total_duration','load_duration','prompt_eval_duration','eval_duration']},'wall_s':time.perf_counter()-start,'at':now()}
 put(folder/'result.json',record);return record

def close_runtime():
 if not (HERE/'runtime/owner.json').exists() or (HERE/'runtime/closed.json').exists():return
 s=session()
 try:unload(s)
 except requests.RequestException:pass
 procs=owned_processes();pids=[p.pid for p in procs]
 for p in reversed(procs):
  try:p.terminate()
  except psutil.NoSuchProcess:pass
 _,alive=psutil.wait_procs(procs,timeout=8)
 assert not alive,'Owned processes did not exit'
 put(HERE/'runtime/closed.json',{'at':now(),'terminated_owned_pids':pids,'other_services_untouched':True})
