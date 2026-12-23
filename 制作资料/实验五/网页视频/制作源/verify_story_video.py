import json,pathlib,subprocess,hashlib
import numpy as np
import soundfile as sf
from PIL import Image,ImageDraw,ImageFont
ROOT=pathlib.Path(__file__).parent;WORK=ROOT.parent
PLAN=json.loads((ROOT/'voice_plan.json').read_text(encoding='utf8'));OUT=pathlib.Path(PLAN['output']);TL=json.loads((ROOT/'web90_timeline.json').read_text(encoding='utf8'));VIDEO=OUT/TL['file'];QA=ROOT/'qa';QA.mkdir(exist_ok=True)
def run(c):
 r=subprocess.run(c,capture_output=True)
 if r.returncode:raise RuntimeError(r.stderr.decode('utf8',errors='replace')[-5000:])
 return r
probe=json.loads(run(['ffprobe','-v','error','-show_format','-show_streams','-show_chapters','-of','json',str(VIDEO)]).stdout)
v=next(s for s in probe['streams'] if s['codec_type']=='video');a=next(s for s in probe['streams'] if s['codec_type']=='audio')
assert abs(float(probe['format']['duration'])-90)<.05
assert (v['width'],v['height'],v['r_frame_rate'],v['codec_name'],a['codec_name'])==(1920,1080,'24/1','h264','aac')
assert int(v['nb_frames'])==2160;assert len(probe['chapters'])==6
report={'file':str(VIDEO),'duration':float(probe['format']['duration']),'resolution':[1920,1080],'fps':24,'frames':2160,'chapters':probe['chapters'],'subtitles':[],'actions':[]}
def extract(t,name):
 p=QA/(name+'.png');run(['ffmpeg','-hide_banner','-loglevel','error','-y','-ss',str(t),'-i',str(VIDEO),'-frames:v','1',str(p)]);return p
font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',38);sheetfont=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',25);frames=[];prev=-1
for s in TL['scenes']:
 for l in s['lines']:
  assert s['start']<=l['start']<l['end']<s['end'];assert l['start']>prev;prev=l['end']
  widths=[font.getlength(t) for t in l['caption'].splitlines()];assert len(widths)<=2 and max(widths)<1680
  t=l['start']+l['duration']*.55;p=extract(t,l['id']);arr=np.asarray(Image.open(p));band=arr[955:1076];mask=(band[:,:,0]>190)&(band[:,:,1]>190)&(band[:,:,2]>190);yy,xx=np.where(mask)
  assert len(xx)>200 and xx.min()>90 and xx.max()<1830 and yy.min()>3 and yy.max()+955<1066,(l['id'],len(xx))
  report['subtitles'].append({'id':l['id'],'time':round(t,3),'bounds':[int(xx.min()),int(yy.min()+955),int(xx.max()),int(yy.max()+955)],'max_text_width':round(max(widths),1)})
  frames.append((p,s['chapter']))
rec=json.loads((ROOT/'recording.json').read_text(encoding='utf8'));events=json.loads(pathlib.Path(rec['log']).read_text(encoding='utf8'))['events'];seen={e['label']:e for e in events}
assert len(events)==26
for e in events:assert e['end']<90 and e['start']>=e['planned']-.1
for label in ['case18-evidence','case18-short-answer','case26-scope','conclusion']:
 e=seen[label];t=e['end']+.3;p=extract(t,'action_'+label);report['actions'].append({'label':label,'time':round(t,3),'frame':str(p)})
assert seen['case18-evidence']['end']<54.812
assert seen['case18-short-answer']['end']<61.923
assert seen['case26-scope']['end']<72.852
assert seen['conclusion']['end']<74.15
run(['ffmpeg','-hide_banner','-v','error','-i',str(VIDEO),'-f','null','-'])
wave,sr=sf.read(ROOT/'web90_narration.wav',dtype='float32');assert sr==48000 and len(wave)==90*48000 and np.isfinite(wave).all() and abs(wave).max()<.95
r=run(['ffmpeg','-hide_banner','-loglevel','error','-i',str(VIDEO),'-map','0:a:0','-ac','1','-ar','48000','-f','f32le','-']);decoded=np.frombuffer(r.stdout,dtype=np.float32);assert np.isfinite(decoded).all() and abs(decoded).max()<.99
n=min(len(wave),len(decoded));corr=float(np.corrcoef(wave[:n],decoded[:n])[0,1]);assert corr>.98
last_spoken=TL['scenes'][-1]['lines'][-1]['end'];assert 90-last_spoken>2.5
report['audio']={'duration':len(wave)/sr,'source_peak':float(abs(wave).max()),'delivered_peak':float(abs(decoded).max()),'clipped_samples':int((abs(decoded)>=.999).sum()),'source_delivered_correlation':corr,'last_line_end':last_spoken,'closing_pause_seconds':90-last_spoken}
endhold=extract(88.5,'ending_hold');reference=np.asarray(Image.open(ROOT/'closing.png')).astype(float);actual=np.asarray(Image.open(endhold))[80:944,96:1824].astype(float);mae=float(abs(actual-reference).mean());assert mae<8,mae
final=extract(89.958,'final_fade');last=np.asarray(Image.open(final)).astype(float);target=np.array([248,243,234]);fade_error=float(abs(last-target).mean());assert fade_error<8,fade_error
report['ending']={'held_summary_image_mae':mae,'faded_last_frame_mae':fade_error,'fade_start':89.35,'fade_duration':.65}
checks={}
for id,words in {'intro':['现在展示实验成果'],'results_abc':['三十六','八十九','一百一十七'],'results_plus':['一百二十五','四十一点八一','八'],'case18_evidence':['九十七'],'case26_change':['超过三十','三十'],'next':['二百零四','数量限定','事实性评价']}.items():
 d=json.loads((ROOT/'asr'/(id+'.json')).read_text(encoding='utf8'));checks[id]=all(w in d['recognized'] for w in words);assert checks[id],(id,d['recognized'])
report['asr_key_checks']=checks
w,h=640,360;rows=(len(frames)+1)//2;sheet=Image.new('RGB',(w*2,rows*(h+43)),'#f8f3ea');draw=ImageDraw.Draw(sheet)
for i,(p,label) in enumerate(frames):
 x=i%2*w;y=i//2*(h+43);sheet.paste(Image.open(p).resize((w,h),Image.Resampling.LANCZOS),(x,y));draw.text((x+12,y+h+7),str(i+1).zfill(2)+' '+label,font=sheetfont,fill='#32261f')
sheet.save(OUT/'预览'/'网页演示_分镜核对.jpg',quality=91)
poster=extract(44,'poster');Image.open(poster).save(OUT/'预览'/'网页演示_封面.jpg',quality=94)
report['bytes']=VIDEO.stat().st_size;report['sha256']=hashlib.sha256(VIDEO.read_bytes()).hexdigest();report['voice']={'voice':PLAN['voice'],'rate':PLAN['rate'],'pitch':PLAN['pitch'],'tempo':PLAN['post_tempo']}
(ROOT/'web90_qa_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
(OUT/'成片检查记录.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps({k:report[k] for k in ['file','duration','frames','audio','ending','asr_key_checks','bytes']},ensure_ascii=False),flush=True);print('VIDEO_QA_PASSED',len(report['subtitles']),'captions',len(report['actions']),'key actions',flush=True)
