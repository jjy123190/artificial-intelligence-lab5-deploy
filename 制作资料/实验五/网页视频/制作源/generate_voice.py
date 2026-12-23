import asyncio,argparse,hashlib,json,pathlib,subprocess,time
import numpy as np
import soundfile as sf
import edge_tts
ROOT=pathlib.Path(__file__).parent
PLAN=json.loads((ROOT/'voice_plan.json').read_text(encoding='utf8'))
RAW=ROOT/'audio'/'raw'; WAV=ROOT/'audio'/'processed'
RAW.mkdir(parents=True,exist_ok=True);WAV.mkdir(parents=True,exist_ok=True)
p=argparse.ArgumentParser();p.add_argument('--trial',action='store_true');p.add_argument('--ids',default='');args=p.parse_args()
lines=[l for spec in PLAN['videos'].values() for l in spec['lines']]
if args.trial:lines=lines[:1]
if args.ids:lines=[l for l in lines if l['id'] in args.ids.split(',')]
def process_audio(mp3,wav):
 tmp=wav.with_name(wav.stem+'_untrimmed.wav')
 cmd=['ffmpeg','-hide_banner','-loglevel','error','-y','-i',str(mp3),'-af','highpass=f=65,loudnorm=I=-18:TP=-2:LRA=11','-ar','48000','-ac','1','-c:a','pcm_s16le',str(tmp)]
 result=subprocess.run(cmd,capture_output=True,text=True,encoding='utf8',errors='replace')
 if result.returncode:raise RuntimeError(result.stderr[-3000:])
 a,sr=sf.read(tmp,dtype='float32');hop=480
 energy=np.array([np.sqrt(np.mean(a[i:i+hop]**2)) for i in range(0,len(a),hop)])
 active=np.where(energy>max(.001,float(energy.max())*.008))[0]
 if not len(active):raise ValueError('Empty speech')
 st=max(0,int(active[0]*hop-.08*sr));en=min(len(a),int((active[-1]+1)*hop+.18*sr))
 a=a[st:en];fade=min(240,len(a)//10);a[:fade]*=np.linspace(0,1,fade);a[-fade:]*=np.linspace(1,0,fade)
 sf.write(wav,a,sr,subtype='PCM_16');tmp.unlink()
 return {'duration':len(a)/sr,'sample_rate':sr,'peak':float(abs(a).max()),'trim_start':st/sr,'trim_end':en/sr}
async def main():
 if not (ROOT/'voice_metadata.json').exists():
  voices=await asyncio.wait_for(edge_tts.list_voices(),timeout=40)
  selected=[v for v in voices if v.get('ShortName')==PLAN['voice']]
  if not selected or selected[0].get('Gender')!='Male':raise RuntimeError('Selected male voice is unavailable')
  (ROOT/'voice_metadata.json').write_text(json.dumps(selected[0],ensure_ascii=False,indent=2),encoding='utf8')
  print('SELECTED_VOICE',json.dumps(selected[0],ensure_ascii=False),flush=True)
 sem=asyncio.Semaphore(3)
 async def generate(line):
  async with sem:
   mp3=RAW/(line['id']+'.mp3');wav=WAV/(line['id']+'.wav');record=RAW/(line['id']+'.json')
   digest=hashlib.sha256(json.dumps([line['say'],PLAN['voice'],PLAN['rate'],PLAN['pitch']],ensure_ascii=False).encode()).hexdigest()
   if wav.exists() and record.exists() and json.loads(record.read_text(encoding='utf8')).get('input_sha256')==digest:
    print('CACHED',line['id'],flush=True);return
   print('GENERATING',line['id'],flush=True);start=time.time()
   comm=edge_tts.Communicate(line['say'],PLAN['voice'],rate=PLAN['rate'],pitch=PLAN['pitch'],volume=PLAN['volume'],boundary='WordBoundary',connect_timeout=15,receive_timeout=45,max_retries=2)
   await asyncio.wait_for(comm.save(str(mp3),str(RAW/(line['id']+'_boundaries.jsonl'))),timeout=100)
   stats=await asyncio.to_thread(process_audio,mp3,wav)
   data={**line,**stats,'voice':PLAN['voice'],'rate':PLAN['rate'],'pitch':PLAN['pitch'],'input_sha256':digest,'generation_seconds':round(time.time()-start,2)}
   record.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
   print('GENERATED',json.dumps(data,ensure_ascii=False),flush=True)
 await asyncio.gather(*(generate(l) for l in lines))
 print('GENERATION_COMPLETE',len(lines),flush=True)
asyncio.run(main())
