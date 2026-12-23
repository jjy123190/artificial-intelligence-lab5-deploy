import argparse,json,pathlib,subprocess,hashlib,time
import numpy as np
ROOT=pathlib.Path(__file__).parent;WORK=ROOT.parent
PLAN=json.loads((ROOT/'voice_plan.json').read_text(encoding='utf8'));OUT=pathlib.Path(PLAN['output']);SPEC=PLAN['videos']['web90']
p=argparse.ArgumentParser();p.add_argument('--preview',action='store_true');args=p.parse_args()
def run(c,log=None):
 if log:
  with (ROOT/log).open('w',encoding='utf8') as f:r=subprocess.run(c,cwd=WORK,stdout=f,stderr=f)
  if r.returncode:raise RuntimeError((ROOT/log).read_text(encoding='utf8')[-6000:])
  return r
 r=subprocess.run(c,cwd=WORK,capture_output=True)
 if r.returncode:raise RuntimeError(r.stderr.decode('utf8',errors='replace')[-6000:])
 return r
base='scale=1728:864:flags=lanczos,pad=1920:1080:96:80:color=0xf8f3ea,drawbox=x=0:y=944:w=1920:h=136:color=0x32261f:t=fill,drawbox=x=0:y=944:w=1920:h=3:color=0x8b3e1d:t=fill,drawbox=x=0:y=78:w=1920:h=2:color=0xddc9b9:t=fill'
if args.preview:
 text=(ROOT/'web90.ass').read_text(encoding='utf-8-sig');header=text.split('Dialogue:')[0]
 def sec(t):
  h,m,s=t.split(':');return int(h)*3600+int(m)*60+float(s)
 for label,t,src in [('methods',22,ROOT/'smoke'/'06-method-c-plus.png'),('case26',70.4,ROOT/'smoke'/'23-case26-scope.png'),('closing',83,ROOT/'closing.png')]:
  a=header
  for l in text.splitlines():
   if not l.startswith('Dialogue:'):continue
   cols=l.split(',',9)
   if sec(cols[1])<=t<sec(cols[2]):cols[1]='0:00:00.00';cols[2]='0:00:01.00';a+=','.join(cols)+chr(10)
  name='preview_'+label+'.ass';(ROOT/name).write_text(a,encoding='utf-8-sig')
  vf=base+',subtitles=网页逻辑重构/'+name+':fontsdir=fonts,format=rgb24'
  run(['ffmpeg','-hide_banner','-loglevel','error','-y','-i',str(src),'-vf',vf,'-frames:v','1',str(ROOT/('preview_'+label+'.png'))])
 print('COMPOSITION_PREVIEWS_READY',flush=True)
 raise SystemExit
rec=json.loads((ROOT/'recording.json').read_text(encoding='utf8'));src=pathlib.Path(rec['video'])
r=run(['ffmpeg','-hide_banner','-loglevel','error','-i',str(src),'-t','10','-vf','fps=25,scale=16:8:flags=fast_bilinear','-pix_fmt','rgb24','-f','rawvideo','-'])
frames=np.frombuffer(r.stdout,dtype=np.uint8).reshape(-1,8,16,3);green=((frames[:,:,:,1]>225)&(frames[:,:,:,0]<40)&(frames[:,:,:,2]<40)).mean(axis=(1,2));ids=np.where(green>.94)[0]
assert len(ids)>=5,'No recording sync marker';trim=float((ids[-1]+1)/25)
sync={'trim_seconds':trim,'green_frames':ids.tolist(),'scan_fps':25,'source':str(src)};(ROOT/'recording_sync.json').write_text(json.dumps(sync,indent=2),encoding='utf8')
print('SYNC',trim,flush=True)
vf='setpts=PTS-STARTPTS,fps=24,'+base+',subtitles=网页逻辑重构/web90.ass:fontsdir=fonts,fade=t=in:st=0:d=0.25:color=0xf8f3ea,fade=t=out:st=89.35:d=0.65:color=0xf8f3ea,format=yuv420p'
st=time.time();target=OUT/SPEC['filename'];print('ENCODING',str(target),flush=True)
run(['ffmpeg','-hide_banner','-nostdin','-y','-ss',str(trim),'-i',str(src),'-i',str(ROOT/'web90_narration.wav'),'-f','ffmetadata','-i',str(ROOT/'web90_chapters.ffmeta'),'-map','0:v:0','-map','1:a:0','-map_metadata','2','-map_chapters','2','-vf',vf,'-c:v','libx264','-preset','fast','-crf','18','-threads','3','-c:a','aac','-b:a','160k','-ar','48000','-movflags','+faststart','-t','90','-progress',str(ROOT/'encode_progress.txt'),str(target)],'encode.log')
run(['ffmpeg','-hide_banner','-loglevel','error','-y','-i',str(ROOT/'web90_narration.wav'),'-c:a','aac','-b:a','160k',str(OUT/'配音'/'网页演示_逻辑清晰版.m4a')])
print('ENCODE_COMPLETE',json.dumps({'file':str(target),'bytes':target.stat().st_size,'seconds':round(time.time()-st,2)}),flush=True)
