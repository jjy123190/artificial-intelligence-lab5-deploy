import os,json,pathlib,time
os.environ['HF_HUB_OFFLINE']='1'
from faster_whisper import WhisperModel
ROOT=pathlib.Path(__file__).parent;WORK=ROOT.parent
PLAN=json.loads((ROOT/'voice_plan.json').read_text(encoding='utf8'));OUT=ROOT/'asr';OUT.mkdir(exist_ok=True)
model=WhisperModel(str(WORK/'models'/'whisper-small'),device='cpu',compute_type='int8',cpu_threads=3)
for line in PLAN['videos']['web90']['lines']:
 p=OUT/(line['id']+'.json');fn=ROOT/'audio'/'current_speed'/(line['id']+'.wav')
 if p.exists() and p.stat().st_mtime>fn.stat().st_mtime:continue
 st=time.time();ss,info=model.transcribe(str(fn),language='zh',beam_size=5,vad_filter=True,initial_prompt='豪萨语，检索，C加，完全匹配率，二百九十九，九十七，超过三十，事实性评价。')
 segs=[{'start':s.start,'end':s.end,'text':s.text} for s in ss]
 data={'id':line['id'],'expected':line['say'],'recognized':''.join(s['text'] for s in segs),'segments':segs,'seconds':round(time.time()-st,2)}
 p.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8');print(json.dumps({k:v for k,v in data.items() if k!='segments'},ensure_ascii=False),flush=True)
print('ASR_COMPLETE',flush=True)
