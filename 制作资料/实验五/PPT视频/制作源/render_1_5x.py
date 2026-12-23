import pathlib,json,subprocess,argparse,time,copy
import soundfile as sf
ROOT=pathlib.Path(__file__).parent
PLAN=json.loads((ROOT/'voice_plan.json').read_text(encoding='utf8'))
SOURCE=pathlib.Path(PLAN['source_work']);BASE=pathlib.Path(PLAN['output'])
SPEED=PLAN['relative_speed'];DURATION=PLAN['duration']
p=argparse.ArgumentParser();p.add_argument('--kind',choices=['ppt90','web90'],required=True);args=p.parse_args();kind=args.kind
spec=PLAN['videos'][kind]
for d in [BASE,BASE/'字幕',BASE/'配音',BASE/'预览']:d.mkdir(parents=True,exist_ok=True)
def run(cmd,logname=None):
 if logname:
  with (ROOT/logname).open('w',encoding='utf8') as log:r=subprocess.run(cmd,stdout=log,stderr=log)
  if r.returncode:raise RuntimeError((ROOT/logname).read_text(encoding='utf8')[-5000:])
 else:
  r=subprocess.run(cmd,capture_output=True,text=True,encoding='utf8',errors='replace')
  if r.returncode:raise RuntimeError(r.stderr[-5000:])
def clock(t,ass=False):
 unit=100 if ass else 1000;n=round(t*unit);h,n=divmod(n,3600*unit);m,n=divmod(n,60*unit);s,f=divmod(n,unit)
 return f'{h}:{m:02}:{s:02}.{f:02}' if ass else f'{h:02}:{m:02}:{s:02},{f:03}'
source_tl=json.loads((SOURCE/(kind+'_timeline.json')).read_text(encoding='utf8'))
tl=copy.deepcopy(source_tl)
assert source_tl['duration']/SPEED==DURATION
tl.update(title=spec['title'],file=spec['filename'],label=spec['label'],duration=DURATION,relative_speed=SPEED,source_duration=source_tl['duration'])
for scene in tl['scenes']:
 for field in ['start','end','duration']:scene[field]/=SPEED
 for line in scene['lines']:
  for field in ['start','end','duration']:line[field]/=SPEED
(ROOT/(kind+'_timeline.json')).write_text(json.dumps(tl,ensure_ascii=False,indent=2),encoding='utf8')
header=(SOURCE/(kind+'.ass')).read_text(encoding='utf-8-sig').split('Dialogue:')[0]
ass=header;srt='';i=0
for scene in tl['scenes']:
 for line in scene['lines']:
  i+=1;end=min(line['end']+.25/SPEED,DURATION)
  srt+=f"{i}\n{clock(line['start'])} --> {clock(end)}\n{line['caption']}\n\n"
  caption=line['caption'].replace('\n','\\N').replace('{','〔').replace('}','〕')
  ass+=f"Dialogue: 0,{clock(line['start'],True)},{clock(end,True)},Narration,,0,0,0,,{caption}\n"
(BASE/'字幕'/(spec['label']+'.srt')).write_text(srt,encoding='utf-8-sig')
(ROOT/(kind+'.ass')).write_text(ass,encoding='utf-8-sig')
meta=';FFMETADATA1\ntitle='+spec['title']+'\ncomment=普通话青年男声合成配音；相对上一版语速1.5倍；音高保持不变；字幕依据实验记录\n'
for scene in tl['scenes']:meta+=f"[CHAPTER]\nTIMEBASE=1/1000\nSTART={round(scene['start']*1000)}\nEND={round(scene['end']*1000)}\ntitle={scene['chapter']}\n"
metafile=ROOT/(kind+'_chapters.ffmeta');metafile.write_text(meta,encoding='utf8')
source_wave=SOURCE/(kind+'_narration.wav');wave=ROOT/(kind+'_narration.wav')
assert sf.info(source_wave).duration==source_tl['duration']
run(['ffmpeg','-hide_banner','-loglevel','error','-y','-i',str(source_wave),'-af',f'atempo={SPEED},apad=whole_dur={DURATION},atrim=duration={DURATION}','-ar','48000','-ac','1','-c:a','pcm_s16le',str(wave)])
assert sf.info(wave).duration==DURATION
source_video=pathlib.Path(PLAN['source_output'])/spec['source_filename'];target=BASE/spec['filename']
start=time.time();print('ENCODING',target,flush=True)
cmd=['ffmpeg','-hide_banner','-nostdin','-y','-i',str(source_video),'-i',str(wave),'-f','ffmetadata','-i',str(metafile),'-map','0:v:0','-map','1:a:0','-map_metadata','2','-map_chapters','2','-vf',f'setpts=(PTS-STARTPTS)/{SPEED},fps=24,format=yuv420p','-c:v','libx264','-preset','fast','-crf','17','-threads','3','-c:a','aac','-b:a','160k','-ar','48000','-movflags','+faststart','-t',str(DURATION),'-progress',str(ROOT/(kind+'_encode_progress.txt')),str(target)]
run(cmd,kind+'_encode.log')
run(['ffmpeg','-hide_banner','-loglevel','error','-y','-i',str(wave),'-c:a','aac','-b:a','160k',str(BASE/'配音'/(spec['label']+'.m4a'))])
if kind=='ppt90':
 first=tl['scenes'][0]['lines'][0]
 run(['ffmpeg','-hide_banner','-loglevel','error','-y','-ss',str(first['start']),'-i',str(wave),'-t',str(first['duration']+.15),'-c:a','aac','-b:a','160k',str(BASE/'配音'/'1.5倍语速试听.m4a')])
report={'source_file':str(source_video),'file':str(target),'relative_speed':SPEED,'source_duration':source_tl['duration'],'duration':DURATION,'voice_seconds':round(sum(l['duration'] for s in tl['scenes'] for l in s['lines']),3),'sentences':i,'bytes':target.stat().st_size,'encode_seconds':round(time.time()-start,2)}
(ROOT/(kind+'_retime_report.json')).write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps(report,ensure_ascii=False),flush=True)
