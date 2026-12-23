from pathlib import Path
import json, csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
ROOT=Path(__file__).resolve().parent
P=json.loads((ROOT/'palette.json').read_text(encoding='utf8'))
E=json.loads((ROOT/'assets/experiment.json').read_text(encoding='utf8'))
D=ROOT/'assets'
for f in ['C:/Windows/Fonts/msyh.ttc','C:/Windows/Fonts/msyhbd.ttc','C:/Windows/Fonts/segoeui.ttf']:
    if Path(f).exists(): font_manager.fontManager.addfont(f)
plt.rcParams.update({'font.family':['Microsoft YaHei','Segoe UI','DejaVu Sans'],'font.size':13,'axes.labelsize':13,'axes.titlesize':17,'axes.titleweight':'bold','figure.facecolor':P['paper'],'axes.facecolor':P['paper'],'text.color':P['ink'],'axes.labelcolor':P['muted'],'xtick.color':P['muted'],'ytick.color':P['muted'],'axes.edgecolor':P['border'],'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'grid.color':P['border'],'grid.alpha':.62,'svg.fonttype':'path','axes.unicode_minus':False})
M=E['methods']; ids=[m['id'] for m in M]; names=['A','B','C','C＋']; colors=[P[i] for i in ids]
def save(fig,name):
    for ext in ['png','svg']:
        fig.savefig(D/(name+'.'+ext),dpi=200,facecolor=P['paper'])
    plt.close(fig)
def base(ax):
    ax.set_axisbelow(True);ax.grid(axis='y',linewidth=.7);ax.tick_params(length=0,pad=9);ax.spines['bottom'].set_color(P['border'])
# Full split comparison.
fig,axs=plt.subplots(1,2,figsize=(13.8,4.9))
for ax,key,label,maxval,fmt in [(axs[0],'emPercent','完全匹配率 EM (%)',50,'{:.2f}'),(axs[1],'f1','Token F1',.64,'{:.4f}')]:
    x=np.arange(3);w=.18
    for i,m in enumerate(ids):
        vals=[next(r[key] for r in E['summary'] if r['split']==s and r['method']==m) for s in ['train','dev','test']]
        ax.bar(x+(i-1.5)*w,vals,w,color=P[m],zorder=3)
        if m=='C_plus':
            for xx,v in zip(x+(i-1.5)*w,vals):ax.text(xx,v+maxval*.018,fmt.format(v),ha='center',va='bottom',fontsize=12.5,color=P[m],fontweight='bold',zorder=5)
    ax.set_xticks(x,['Train · n=178','Dev · n=196','Test · n=299']);ax.set_ylim(0,maxval);ax.set_title(label,loc='left',pad=20);base(ax)
    if key=='emPercent':ax.set_yticks([0,10,20,30,40,50])
    else:ax.set_yticks([0,.1,.2,.3,.4,.5,.6])
fig.subplots_adjust(left=.055,right=.985,bottom=.15,top=.84,wspace=.22)
save(fig,'split_results')
# Fixed-order Test cumulative assessment.
fig,axs=plt.subplots(1,2,figsize=(13.8,4.85))
for ax,k,title in [(axs[0],'EM','累计 EM (%)'),(axs[1],'F1','累计 Token F1')]:
    points=E['curves']['test'];xs=[q['position'] for q in points]
    ymax=max(q[i+'_'+k] for q in points for i in ids)
    for i in ids:
        ys=[q[i+'_'+k] for q in points]
        ax.plot(xs,ys,color=P[i],lw=2.7 if i=='C_plus' else 2.0,label=i.replace('_plus','＋'))
        ax.scatter([xs[-1]],[ys[-1]],s=24,color=P[i],zorder=6)
    ax.set_xlim(1,305);ax.set_ylim(0,100 if k=='EM' else 1);ax.set_xticks([1,50,100,150,200,250,299]);ax.set_xlabel('已评估题数（固定题目顺序）',labelpad=12);ax.set_title(title,loc='left',pad=19);base(ax)
fig.subplots_adjust(left=.055,right=.985,bottom=.19,top=.85,wspace=.20)
save(fig,'cumulative_test')
# The supplementary cumulative charts are kept as standalone editable SVG assets.
fig,axs=plt.subplots(2,2,figsize=(13.8,8.8))
for row,split in enumerate(['train','dev']):
    for col,k in enumerate(['EM','F1']):
        ax=axs[row,col];points=E['curves'][split];xs=[q['position'] for q in points]
        for i in ids:ax.plot(xs,[q[i+'_'+k] for q in points],color=P[i],lw=2.4 if i=='C_plus' else 1.8,label=i.replace('_plus','＋'))
        ax.set_xlim(1,len(points));ax.set_ylim(0,100 if k=='EM' else 1);ax.set_title(('Train' if row==0 else 'Dev')+' · 累计 '+('EM (%)' if k=='EM' else 'F1'),loc='left',pad=18);ax.set_xlabel('已评估题数');base(ax)
axs[0,0].legend(ncols=4,loc='upper right',frameon=False,fontsize=11)
fig.subplots_adjust(left=.06,right=.985,bottom=.10,top=.94,wspace=.20,hspace=.45)
save(fig,'cumulative_train_dev')
# Paired group bootstrap, error bars show saved 95% intervals.
fig,ax=plt.subplots(figsize=(8.8,4.7))
prs=[r for r in E['paired'] if r['split']=='test'];y=np.arange(4)[::-1]
for yy,r in zip(y,prs):
    x=r['emDeltaPP'];lo,hi=r['emCI95'];c=P[r['method']];ax.errorbar(x,yy,xerr=[[x-lo],[hi-x]],fmt='o',color=c,lw=2.5,capsize=5,markersize=8)
    ax.text(26,yy,f"{x:+.2f}  [{lo:.2f}, {hi:.2f}]",va='center',ha='left',fontsize=13.5,color=c,fontweight='bold')
ax.set_yticks(y,[r['method'].replace('_plus','＋')+' − '+r['reference'].replace('_plus','＋') for r in prs]);ax.tick_params(length=0,pad=12);ax.set_ylim(-.6,3.6);ax.set_xlim(-1,40);ax.set_xticks([0,5,10,15,20,25]);ax.set_xlabel('EM 差值（百分点）',labelpad=12);ax.axvline(0,color=P['border'],lw=1);ax.grid(axis='x',color=P['border'],linewidth=.6,alpha=.55);ax.spines['bottom'].set_bounds(0,25)
fig.subplots_adjust(left=.12,right=.99,bottom=.21,top=.94)
save(fig,'paired_em')
from PIL import Image
with Image.open(D/'website-results.png') as shot:
    shot.crop((0,0,shot.width,529)).save(D/'website-results-cropped.png')
print(json.dumps({'charts':8,'palette':P,'dataVersion':E['version']},ensure_ascii=False))
