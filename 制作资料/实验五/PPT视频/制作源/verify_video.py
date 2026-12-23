import pathlib,json,subprocess,argparse,hashlib,numpy as np,soundfile as sf
from PIL import Image,ImageDraw,ImageFont
ROOT=pathlib.Path(__file__).parent;WORK=ROOT.parent;PLAN=json.loads((ROOT/'voice_plan.json').read_text(encoding='utf8'));BASE=pathlib.Path(PLAN['output']);QA=ROOT/'qa';QA.mkdir(exist_ok=True)
p=argparse.ArgumentParser();p.add_argument('--kind',choices=['ppt90','web90'],required=True);args=p.parse_args();kind=args.kind
TL=json.loads((ROOT/(kind+'_timeline.json')).read_text(encoding='utf8'));video=BASE/TL['file']
font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',38);label_font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',23)
def run(cmd):
 r=subprocess.run(cmd,capture_output=True,text=True,encoding='utf8',errors='replace')
 if r.returncode:raise RuntimeError(r.stderr[-5000:])
 return r
probe=json.loads(run(['ffprobe','-v','error','-show_format','-show_streams','-show_chapters','-of','json',str(video)]).stdout)
v=next(x for x in probe['streams'] if x['codec_type']=='video');a=next(x for x in probe['streams'] if x['codec_type']=='audio')
assert abs(float(probe['format']['duration'])-PLAN['duration'])<.05
assert (v['width'],v['height'],v['r_frame_rate'],v['codec_name'],a['codec_name'])==(1920,1080,'24/1','h264','aac')
assert int(v['nb_frames'])==round(PLAN['duration']*24)
assert len(probe['chapters'])==len(TL['scenes'])
report={'file':TL['file'],'duration':float(probe['format']['duration']),'resolution':[v['width'],v['height']],'fps':24,'frames':int(v['nb_frames']),'codec':['h264','aac'],'chapters':len(probe['chapters']),'subtitle_checks':[],'action_checks':[]}
frames=[]
def extract(t,fn):
 fp=QA/fn;run(['ffmpeg','-hide_banner','-loglevel','error','-y','-ss',str(t),'-i',str(video),'-frames:v','1','-q:v','2',str(fp)]);return fp
for scene in TL['scenes']:
 for line in scene['lines']:
  assert scene['start']<=line['start']<line['end']<scene['end']
  widths=[font.getlength(s) for s in line['caption'].splitlines()]
  assert 1<=len(widths)<=2 and max(widths)<1690,(line['id'],widths)
  t=line['start']+line['duration']*.45;fp=extract(t,kind+'_'+line['id']+'.jpg')
  arr=np.asarray(Image.open(fp));band=arr[977:1075];mask=(band[:,:,0]>175)&(band[:,:,1]>175)&(band[:,:,2]>175);yy,xx=np.where(mask)
  assert len(xx)>120 and xx.min()>80 and xx.max()<1840 and yy.max()<96,(line['id'],len(xx))
  report['subtitle_checks'].append({'id':line['id'],'time':t,'max_width':round(max(widths)),'bounds':[int(xx.min()),int(yy.min()+977),int(xx.max()),int(yy.max()+977)]})
  frames.append((fp,scene['chapter']))
if kind=='web90':
 rec=json.loads((WORK/'web90_recording.json').read_text());log=json.loads(pathlib.Path(rec['log']).read_text())
 chosen={'three-splits','expand-source','quantity-scope','download-results'}
 for event in log['events']:
  assert event['actual']/PLAN['relative_speed']<PLAN['duration'],(event['label'],event['actual'])
  if event['label'] in chosen:
   t=min((event['actual']+.5)/PLAN['relative_speed'],PLAN['duration']-.4);fp=extract(t,kind+'_action_'+event['label']+'.jpg');report['action_checks'].append({'label':event['label'],'time':t,'path':str(fp)})
 report['recording_sync']=json.loads((WORK/'web90_sync.json').read_text())
# Decode the delivered file, including both streams, to verify its full length.
run(['ffmpeg','-hide_banner','-v','error','-i',str(video),'-f','null','-'])
wave,sr=sf.read(ROOT/(kind+'_narration.wav'),dtype='float32');assert len(wave)/sr==PLAN['duration'] and np.isfinite(wave).all() and abs(wave).max()<.95
report['audio']={'sample_rate':sr,'duration':len(wave)/sr,'peak':float(abs(wave).max()),'clipped_samples':int((abs(wave)>=.999).sum())}
decoded=subprocess.check_output(['ffmpeg','-hide_banner','-loglevel','error','-i',str(video),'-map','0:a:0','-ac','1','-ar','48000','-f','f32le','-']);delivered=np.frombuffer(decoded,dtype=np.float32)
assert np.isfinite(delivered).all() and abs(delivered).max()<.999
report['audio']['delivered_aac_peak']=float(abs(delivered).max());report['voice']={'name':PLAN['voice'],'rate':PLAN['rate'],'pitch':PLAN['pitch'],'relative_speed':PLAN['relative_speed'],'post_tempo':PLAN['post_tempo'],'effective_rate':PLAN['effective_rate']}
report['bytes']=video.stat().st_size;report['sha256']=hashlib.sha256(video.read_bytes()).hexdigest()
w,h=640,360;rows=(len(frames)+1)//2;sheet=Image.new('RGB',(w*2,rows*(h+43)),'#f8f3ea');draw=ImageDraw.Draw(sheet)
for i,(fp,title) in enumerate(frames):
 x=i%2*w;y=i//2*(h+43);sheet.paste(Image.open(fp).resize((w,h),Image.Resampling.LANCZOS),(x,y));draw.text((x+12,y+h+6),f'{i+1:02d}  {title}',font=label_font,fill='#32261f')
label='PPT' if kind=='ppt90' else '网页';sheet.save(BASE/'预览'/(label+'_字幕与画面核对.jpg'),quality=90)
poster=extract((4 if kind=='ppt90' else 12)/PLAN['relative_speed'],kind+'_poster.jpg');Image.open(poster).save(BASE/'预览'/(label+'_封面.jpg'),quality=94)
(ROOT/(kind+'_qa_report.json')).write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps({k:report[k] for k in ['file','duration','frames','chapters','audio','bytes']},ensure_ascii=False));print('CAPTIONS_OK',len(report['subtitle_checks']),'ACTION_FRAMES',len(report['action_checks']))
