import json,pathlib,subprocess,math
import numpy as np
import soundfile as sf
from PIL import Image,ImageDraw,ImageFont
ROOT=pathlib.Path(__file__).parent;WORK=ROOT.parent
PLAN=json.loads((ROOT/'voice_plan.json').read_text(encoding='utf8'));OUT=pathlib.Path(PLAN['output']);SR=48000
for p in [ROOT/'audio'/'current_speed',OUT/'字幕',OUT/'配音',OUT/'预览'] : p.mkdir(parents=True,exist_ok=True)
def run(c):
 r=subprocess.run(c,capture_output=True,text=True,encoding='utf8',errors='replace')
 if r.returncode:raise RuntimeError(r.stderr[-5000:])
 return r
spec=PLAN['videos']['web90'];wavs={};stats=[]
for l in spec['lines']:
 src=ROOT/'audio'/'processed'/(l['id']+'.wav');dst=ROOT/'audio'/'current_speed'/(l['id']+'.wav')
 run(['ffmpeg','-hide_banner','-loglevel','error','-y','-i',str(src),'-af','atempo=1.09,atempo=1.5','-ar',str(SR),'-ac','1','-c:a','pcm_s16le',str(dst)])
 w,sr=sf.read(dst,dtype='float32');assert sr==SR;wavs[l['id']]=w;stats.append({'id':l['id'],'duration':len(w)/sr,'peak':float(np.max(np.abs(w)))})
starts={'intro':.60,'methods_ab':7.60,'methods_c':14.05,'methods_plus':19.60,'results_scope':26.25,'results_abc':34.15,'results_plus':40.90,'case18_evidence':48.10,'case18_answer':56.30,'case26_change':63.80,'case26_meaning':69.00,'conclusion':74.00,'next':80.40}
scenes=[{'id':'goal','start':0,'end':7,'stage':0,'chapter':'实验目标'}, {'id':'methods','start':7,'end':25.5,'stage':1,'chapter':'四种方法'}, {'id':'results','start':25.5,'end':46.8,'stage':2,'chapter':'同题结果'}, {'id':'case18','start':46.8,'end':62.7,'stage':3,'chapter':'案例：97与短答整理'}, {'id':'case26','start':62.7,'end':73.5,'stage':3,'chapter':'案例：保留数量限定'}, {'id':'conclusion','start':73.5,'end':90,'stage':4,'chapter':'结论与下一步'}]
wave=np.zeros(SR*90,dtype=np.float32)
for s in scenes:
 s['lines']=[]
 for l in spec['lines']:
  if l['scene']!=s['id']:continue
  start=starts[l['id']];w=wavs[l['id']];end=start+len(w)/SR
  assert s['start']<=start and end<s['end']-.1,(l['id'],end,s['end'])
  a=round(start*SR);assert not wave[a:a+len(w)].any();wave[a:a+len(w)]=w
  s['lines'].append({**l,'start':start,'end':end,'duration':len(w)/SR})
assert np.isfinite(wave).all() and np.max(np.abs(wave))<.95
sf.write(ROOT/'web90_narration.wav',wave,SR,subtype='PCM_16')
tl={'file':spec['filename'],'title':spec['title'],'duration':90,'voice':PLAN['voice'],'tempo':[1.09,1.5],'scenes':scenes}
(ROOT/'web90_timeline.json').write_text(json.dumps(tl,ensure_ascii=False,indent=2),encoding='utf8')
def clock(t,ass=False):
 u=100 if ass else 1000;n=round(t*u);h,n=divmod(n,3600*u);m,n=divmod(n,60*u);sec,f=divmod(n,u)
 return f'{h}:{m:02}:{sec:02}.{f:02}' if ass else f'{h:02}:{m:02}:{sec:02},{f:03}'
ass='''[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 2
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Narration,Microsoft YaHei,38,&H00FFFFFF,&H00FFFFFF,&H001F2632,&H001F2632,0,0,0,0,100,100,0,0,1,0,0,2,110,110,26,1
Style: Header,Microsoft YaHei,28,&H001F2632,&H001F2632,&H00EAF3F8,&H00EAF3F8,-1,0,0,0,100,100,0,0,1,0,0,5,0,0,0,1
Style: Stage,Microsoft YaHei,26,&H001F2632,&H001F2632,&H00EAF3F8,&H00EAF3F8,0,0,0,0,100,100,0,0,1,0,0,5,0,0,0,1
Style: Shapes,Microsoft YaHei,20,&H001D3E8B,&H001D3E8B,&H001D3E8B,&H001D3E8B,0,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
'''
# ASS overrides use literal backslashes.
bs=chr(92)
def event(layer,start,end,style,text):return f'Dialogue: {layer},{clock(start,True)},{clock(end,True)},{style},,0,0,0,,{text}'+chr(10)
ass+=event(2,0,90,'Header','{'+bs+'an4'+bs+'pos(96,39)}豪萨语 RAG · 实验成果')
labels=['01 目标','02 方法','03 结果','04 案例','05 结论'];xs=[700,944,1188,1432,1676]
for s in scenes:
 for j,(label,x) in enumerate(zip(labels,xs)):
  if j==s['stage']:
   ass+=event(1,s['start'],s['end'],'Shapes','{'+bs+f'an7{bs}pos({x-92},13){bs}p1'+ '}m 0 0 l 184 0 184 52 0 52'+ '{'+bs+'p0}')
  color='FFFFFF' if j==s['stage'] else ('1D3E8B' if j<s['stage'] else '78858E')
  ass+=event(2,s['start'],s['end'],'Stage','{'+bs+f'pos({x},39){bs}c&H{color}&'+'}'+label)
 for j in range(4):ass+=event(2,s['start'],s['end'],'Stage','{'+bs+f'pos({(xs[j]+xs[j+1])//2},39){bs}c&H9BA6AE&'+'}→')
srt='';md=['# 网页演示配音与字幕稿','','时长：90秒。清朗男声，沿用当前1.5倍语速版本的语速与音高。','', '主线：实验目标 → 四种方法 → 同题结果 → 案例解释 → 结论与下一步。',''];i=0
for s in scenes:
 md.extend([f'## {s["start"]:g}–{s["end"]:g}秒｜{s["chapter"]}',''])
 for k,l in enumerate(s['lines']):
  i+=1;next_start=s['lines'][k+1]['start'] if k+1<len(s['lines']) else s['end'];capend=min(l['end']+.38,next_start-.12,s['end']-.05)
  caption=l['caption'].replace(chr(10),bs+'N')
  ass+=event(3,l['start'],capend,'Narration',caption)
  srt+=f'{i}'+chr(10)+f'{clock(l["start"])} --> {clock(capend)}'+chr(10)+l['caption']+chr(10)*2
  md.extend(['配音：'+l['say'],'','字幕：'+l['caption'].replace(chr(10),' / '),''])
(ROOT/'web90.ass').write_text(ass,encoding='utf-8-sig');(OUT/'字幕'/'网页演示_逻辑清晰版.srt').write_text(srt,encoding='utf-8-sig');(OUT/'网页配音与分镜稿.md').write_text(chr(10).join(md),encoding='utf8')
meta=';FFMETADATA1'+chr(10)+'title='+spec['title']+chr(10)+'comment=普通话青年男声合成配音；90秒；目标、方法、结果、案例、结论'+chr(10)
for s in scenes:meta+=f'[CHAPTER]\nTIMEBASE=1/1000\nSTART={round(s["start"]*1000)}\nEND={round(s["end"]*1000)}\ntitle={s["chapter"]}\n'.replace('\n',chr(10))
(ROOT/'web90_chapters.ffmeta').write_text(meta,encoding='utf8')
# Closing frame, using the website palette.
bg='#f8f3ea';ink='#32261f';accent='#8b3e1d';muted='#806c5e';paper='#fffdf9';line='#ddc9b9'
image=Image.new('RGB',(1728,864),bg);d=ImageDraw.Draw(image)
def font(size,bold=False):return ImageFont.truetype('C:/Windows/Fonts/msyhbd.ttc' if bold else 'C:/Windows/Fonts/msyh.ttc',size)
d.rounded_rectangle((92,56,274,101),radius=22,fill='#f1dfd3');d.text((118,64),'实验结论',font=font(25,True),fill=accent)
d.text((92,135),'C＋：125 / 299题完全匹配',font=font(61,True),fill=ink)
d.text((94,223),'完全匹配率 41.81%   ·   固定测试题与评估规则',font=font(28),fill=muted)
cards=[('翻译＋英文检索','89 → 117','单语检索 → 翻译＋英文检索'),('C＋的增量','117 → 125','在C初答上增加8题完全匹配'),('额外生成开销','204 次','C＋短答整理的独立调用')]
for j,(label,value,desc) in enumerate(cards):
 x=92+j*528;d.rounded_rectangle((x,309,x+488,559),radius=18,fill=paper,outline=line,width=2)
 d.text((x+30,338),label,font=font(27,True),fill=accent);d.text((x+30,388),value,font=font(55,True),fill=ink);d.text((x+30,491),desc,font=font(24),fill=muted)
d.line((94,612,1634,612),fill=line,width=2)
d.text((94,643),'下一步',font=font(30,True),fill=accent)
d.text((94,695),'保留数量限定  ·  核对证据  ·  补充事实性评价',font=font(36,True),fill=ink)
d.text((94,783),'从方法对比到逐题证据，让结果有解释，让改进有依据。',font=font(23),fill=muted)
image.save(ROOT/'closing.png');image.save(OUT/'预览'/'网页演示_结论画面.png')
report={'speech_seconds':sum(s['duration'] for s in stats),'audio_seconds':90,'last_speech_end':scenes[-1]['lines'][-1]['end'],'peak':float(np.abs(wave).max()),'lines':stats}
(ROOT/'audio_timing_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8');print(json.dumps(report,ensure_ascii=False),flush=True)
