"""Re-score all frozen individual predictions; export charts, data and a portable web bundle."""
import csv,io,json,math,itertools,shutil,sys
from pathlib import Path
import numpy as np
from runtime_support import HERE,ROOT,S1,sha,rows,put,putrows,readj,now,digest
from frozen_eval import metric,annotate
S15=HERE.parent/'阶段十五类型约束短答_20261222'
S16=HERE.parent/'阶段十六冻结验证测试_20261222'
EXP=ROOT/'实验'
OUT=HERE/'delivery'
WEB=ROOT/'仓库预览/artificial-intelligence-main/源码/web/public/lab05'
METHODS=[{'id':'A','name':'原生 LLM','short':'A · 原生 LLM','color':'#64748b','description':'豪萨语问题直接交给 Gemma，使用模型已有知识。'},
 {'id':'B','name':'豪萨语单语 RAG','short':'B · 单语 RAG','color':'#c77722','description':'原问题在固定豪萨语机译文库中做 E5 检索，再用豪萨语回答。'},
 {'id':'C','name':'翻译＋英文检索 RAG','short':'C · 英文检索 RAG','color':'#3478c1','description':'固定 NLLB 翻译问题，E5 检索英文证据，生成后转回豪萨语。'},
 {'id':'C_plus','name':'C＋短答整理／名称保护','short':'C＋ · 短答改进','color':'#087f72','description':'在 C 的初答上按问题类型整理短答，并保护符合条件的专名。'}]
SPLITS=[{'id':'train','name':'训练集','total':179,'labeled':178,'groups':171,'note':'固定方法在训练划分上的评估；1题无豪萨语标签，保留预测、不计入EM/F1。'},
 {'id':'dev','name':'验证集','total':196,'labeled':196,'groups':186,'note':'这196题曾用于开发和方案选择。'},
 {'id':'test','name':'测试集','total':299,'labeled':299,'groups':279,'note':'四方法使用同一299题；C＋在阶段十六评估前冻结，本轮补齐A/B固定基线。'}]
def csvfile(path,data):
 out=io.StringIO();w=csv.DictWriter(out,fieldnames=list(data[0]));w.writeheader();w.writerows(data);Path(path).write_text(out.getvalue(),encoding='utf-8-sig')
def natural(r):return int(r['key'].split(':')[-1])
def build():
 from run_supplement import verify
 verify();seal=readj(HERE/'prediction_seal.json');assert sha(HERE/'predictions.jsonl')==seal['sha256'];assert seal['rows']==956
 OUT.mkdir(exist_ok=True);put(HERE/'scoring_started.json',{'at':now(),'sealed_predictions_sha256':sha(HERE/'predictions.jsonl'),'method_changes_after_generation':False})
 gold={s['id']:{r['key']:r for r in rows(EXP/('data/heldout/test_labels.jsonl' if s['id']=='test' else 'data/'+s['id']+'.jsonl'))} for s in SPLITS}
 native=rows(HERE/'predictions.jsonl')+[dict(r,split='dev',group=r['split_group_id']) for r in rows(S1/'results/predictions_full.jsonl') if r['arm'] in ['A_native','B_monolingual']]
 preds=[]
 for r in native:
  m={'A_native':'A','B_monolingual':'B'}[r['arm']]
  preds.append({'split':r['split'],'method':m,'key':r['key'],'group':r['group'],'question':r['question'],'answer':r['answer_ha'],'answerEn':None,'answered':r['answered'],'answeredAuto':r.get('coverage_auto',annotate(r))['answered_auto'],'retrieved':r['retrieved_doc_ids'],'cited':r['citation_doc_ids'],'requestIds':[r['request_id']],'generationSeconds':r.get('generator_wall_s'),'extraGenerationSeconds':0,'extraRequest':False,'schemaValid':r.get('schema_valid',r.get('parsed',{}).get('schema_valid')),'finishReason':r.get('finish_reason',r.get('usage',{}).get('done_reason')),'renderingKind':None,'nameProtection':False})
 historical=[]
 for split,path in [('train',S15/'delivery/train/predictions.jsonl'),('dev',S15/'delivery/dev/predictions.jsonl'),('test',S16/'predictions.jsonl')]:
  oldC={r['key']:r for r in rows(S1/'results/predictions_full.jsonl') if r['arm']=='C_translation_E5'} if split=='dev' else {}
  for r in rows(path):
   for m,arm in [('C','baseline'),('C_plus','candidate')]:
    a=r[arm];extra=r.get('new_request') if m=='C_plus' else None
    preds.append({'split':split,'method':m,'key':r['key'],'group':r['group'],'question':r['question'],'questionMt':r.get('question_mt_en'),'answer':a['answer_ha'],'answerEn':a['answer_en'],'answered':a['answered'],'answeredAuto':a['coverage_auto']['answered_auto'],'retrieved':r['retrieved_doc_ids'],'cited':r['citation_doc_ids'],'requestIds':[r['source_request_id']]+([extra['request_id']] if extra else []),'generationSeconds':r.get('baseline_wall_s',oldC.get(r['key'],{}).get('generator_wall_s')),'extraGenerationSeconds':extra['wall_s'] if extra else 0,'extraRequest':bool(extra),'schemaValid':r.get('parsed',{}).get('schema_valid'),'finishReason':r.get('baseline_usage',{}).get('done_reason'),'renderingKind':r['rendering']['kind'] if m=='C_plus' else None,'nameProtection':r['rendering']['name_protection'] if m=='C_plus' else False})
  historical.append(path)
 for p in preds:
  g=gold[p['split']][p['key']];assert p['group']==g['split_group_id'] and p['question']==g['question']
  p['em'],p['f1']=metric(p['answer'],g['native_aliases'],abstain=not p['answered']);p['hasLabel']=bool(g['native_aliases']);p['goldInTop3']=g['gold_doc_id'] in p['retrieved'] if p['method']!='A' else None
 index={(p['split'],p['method'],p['key']):p for p in preds};assert len(index)==len(preds)==2696
 summaries=[];curves={};cases=[];audits=[]
 for split in SPLITS:
  s=split['id'];gs=gold[s];keys=[r['key'] for r in sorted(gs.values(),key=natural)];curves[s]=[]
  assert len(gs)==split['total'] and sum(bool(r['native_aliases']) for r in gs.values())==split['labeled']
  assert len({g['split_group_id'] for g in gs.values()})==split['groups']
  for method in METHODS:
   m=method['id'];rs=[p for p in preds if p['split']==s and p['method']==m];assert len(rs)==len(gs) and {p['key'] for p in rs}==set(gs)
   valid=[r for r in rs if r['hasLabel']];hits=sum(r['em'] for r in valid);answered=sum(r['answeredAuto'] for r in rs);retrieval=sum(bool(r['goldInTop3']) for r in rs) if m!='A' else None
   sums={'split':s,'method':m,'total':len(rs),'labeled':len(valid),'emCount':hits,'emPercent':100*hits/len(valid),'f1':sum(r['f1'] for r in valid)/len(valid),'answeredAuto':answered,'coveragePercent':100*answered/len(rs),'retrievalHits3':retrieval,'retrievalRecall3':100*retrieval/len(rs) if retrieval is not None else None,'uniqueCalls':len({v for r in rs for v in r['requestIds']}),'extraCalls':len({r['requestIds'][-1] for r in rs if r['extraRequest']}),'extraGenerationSeconds':sum({r['requestIds'][-1]:r['extraGenerationSeconds'] for r in rs if r['extraRequest']}.values()),'missingLabels':len(rs)-len(valid),'retrievalMissEMMiss':sum(r['em']==0 and r['goldInTop3'] is False for r in valid) if m!='A' else None,'retrievedButEMMiss':sum(r['em']==0 and r['goldInTop3'] is True for r in valid) if m!='A' else None,'partialOverlapMiss':sum(r['em']==0 and r['f1']>0 for r in valid),'noOverlapMiss':sum(r['em']==0 and r['f1']==0 for r in valid)}
   summaries.append(sums)
   audits.append({'split':s,'method':m,'questionCount':len(rs),'labeledCount':len(valid),'orderedKeysSha256':digest(keys),'samePopulation':True})
  cumulative={m['id']:[0,0.] for m in METHODS};n=0
  for i,key in enumerate(keys,1):
   g=gs[key];labeled=bool(g['native_aliases']);n+=int(labeled);point={'position':i,'key':key,'labeledSoFar':n,'progressPercent':100*i/len(keys)}
   answers={}
   for m in METHODS:
    r=index[s,m['id'],key]
    if labeled:cumulative[m['id']][0]+=r['em'];cumulative[m['id']][1]+=r['f1']
    point[m['id']+'_EM']=100*cumulative[m['id']][0]/n if n else None;point[m['id']+'_F1']=cumulative[m['id']][1]/n if n else None
    answers[m['id']]={k:r[k] for k in ['answer','answerEn','em','f1','answeredAuto','retrieved','cited','goldInTop3','renderingKind','nameProtection']}
   curves[s].append(point)
   cases.append({'key':key,'split':s,'group':g['split_group_id'],'question':g['question'],'questionMt':index[s,'C',key].get('questionMt'),'references':g['native_aliases'],'goldDocId':g['gold_doc_id'],'goldTitle':g['article_title'],'answers':answers,'improvedVsC':answers['C_plus']['em'] is not None and answers['C_plus']['em']>answers['C']['em'],'improvedVsB':answers['C_plus']['em'] is not None and answers['C_plus']['em']>answers['B']['em']})
  for m in METHODS:
   sm=next(v for v in summaries if v['split']==s and v['method']==m['id']);last=curves[s][-1];assert math.isclose(last[m['id']+'_EM'],sm['emPercent'],abs_tol=1e-12);assert math.isclose(last[m['id']+'_F1'],sm['f1'],abs_tol=1e-12)
 # Historical values must survive a full independent row-level scoring pass.
 expected={'dev':{'A':(26,.1594),'B':(61,.4330),'C':(79,.5275511961648485),'C_plus':(84,.5487625528353889)},'train':{'C':(68,None),'C_plus':(73,None)},'test':{'C':(117,None),'C_plus':(125,None)}}
 for s,ms in expected.items():
  for m,(hits,f1) in ms.items():
   sm=next(v for v in summaries if v['split']==s and v['method']==m);assert sm['emCount']==hits,(s,m,sm)
   if f1 is not None:assert abs(sm['f1']-f1)<(0.00005 if m in ['A','B'] else 1e-12)
 for s,path in [('train',S15/'delivery/train/results.json'),('dev',S15/'delivery/dev/results.json'),('test',S16/'results.json')]:
  old=readj(path)['summary']
  for m,a in [('C','baseline'),('C_plus','candidate')]:
   sm=next(v for v in summaries if v['split']==s and v['method']==m);assert sm['emCount']==old[a]['EM_count'];assert math.isclose(sm['f1'],old[a]['F1'],abs_tol=1e-12)
 pairs=[]
 for split in SPLITS:
  s=split['id'];groups=sorted({g['split_group_id'] for g in gold[s].values()});draws=np.random.default_rng(20261219).integers(0,len(groups),size=(10000,len(groups)))
  for method,reference in [('B','A'),('C','B'),('C_plus','B'),('C_plus','C')]:
   values=[];gains=losses=f1gains=f1losses=0
   for group in groups:
    keys=[k for k,g in gold[s].items() if g['split_group_id']==group and g['native_aliases']];d=[]
    for key in keys:
     a=index[s,method,key];b=index[s,reference,key];d.append((a['em']-b['em'],a['f1']-b['f1']));gains+=int(d[-1][0]>0);losses+=int(d[-1][0]<0);f1gains+=int(d[-1][1]>1e-12);f1losses+=int(d[-1][1]<-1e-12)
    values.append([len(d),sum(x[0] for x in d),sum(x[1] for x in d)])
   arr=np.array(values,float);sums=arr[draws].sum(axis=1);keep=sums[:,0]>0;total=arr.sum(axis=0)
   pairs.append({'split':s,'method':method,'reference':reference,'emDeltaPP':100*total[1]/total[0],'f1Delta':total[2]/total[0],'emCI95':np.quantile(100*sums[keep,1]/sums[keep,0],[.025,.975]).tolist(),'f1CI95':np.quantile(sums[keep,2]/sums[keep,0],[.025,.975]).tolist(),'emGains':gains,'emLosses':losses,'f1Gains':f1gains,'f1Losses':f1losses,'groups':len(groups),'replicates':10000,'seed':20261219,'interval':'paired article-group percentile bootstrap; descriptive for exposed Dev'})
 bundle={'version':'2026-12-22-four-methods-v1','generatedAt':now(),'model':'gemma4:e2b','seed':20261219,'methods':METHODS,'splits':SPLITS,'summary':summaries,'paired':pairs,'curves':curves,'cases':cases,'audit':{'passed':True,'samePopulation':audits,'historicalReplayed':True,'oldArtifactsUnchanged':True,'newPredictionsSealedAt':seal['sealed_at'],'newPredictionsSHA256':seal['sha256'],'newGenerationRows':956,'newUniqueCalls':seal['unique_calls'],'freezeSHA256':sha(HERE/'freeze.json'),'parameterUpdates':0,'testSelectedParameters':False,'factEvaluator':None},'notes':['四种方法采用冻结模型推理，曲线表示累计评估指标，横轴不是训练epoch。','训练集179题中178题有豪萨语标签，四方法使用同一分母；验证集196题，测试集299题。','同一图中的方法按完全相同的题目顺序累计；跨划分图以已评估题目比例为横轴。','验证集已用于开发。Test299在阶段十六已评估，本轮只补固定A/B基线。','检索使用同一705篇来源文档；B使用固定豪萨语机译文库，C使用英文文库。','C＋沿用C的检索与初答，并对符合条件的回答增加一次短答处理；额外调用单列。','EM/F1衡量答案匹配，独立事实性指标H_auto尚缺。'], 'downloads':{'summary':'/lab05/summary.csv','predictions':'/lab05/scores.jsonl','data':'/lab05/experiment.json','protocol':'/lab05/PROTOCOL.md','results':'/lab05/RESULTS.md'}}
 put(OUT/'experiment.json',bundle);putrows(OUT/'scores.jsonl',preds);csvfile(OUT/'summary.csv',summaries)
 csvfile(OUT/'paired.csv',[{**r,'emCI95':json.dumps(r['emCI95']),'f1CI95':json.dumps(r['f1CI95'])} for r in pairs])
 csvfile(OUT/'curves.csv',[dict(split=s,**r) for s,rr in curves.items() for r in rr])
 put(OUT/'audit.json',bundle['audit']);shutil.copy2(HERE/'PROTOCOL.md',OUT/'PROTOCOL.md')
 corpus={r['doc_id']:{'title':r['title'],'text':r['text']} for r in rows(EXP/'data/corpus.jsonl')}
 for r in rows(EXP/'results/translation_v15_20261218/corpus_ha_final.jsonl'):
  corpus[r['doc_id']].update({'titleHa':r['title'],'textHa':r['text']})
 assert len(corpus)==705 and all('textHa' in d for d in corpus.values())
 put(OUT/'corpus.json',corpus)
 return bundle

def charts(bundle):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#cbd5e1','axes.labelcolor':'#334155','text.color':'#233047','xtick.color':'#64748b','ytick.color':'#64748b','axes.grid':True,'grid.color':'#e7edf2','grid.alpha':.8})
 out=OUT/'charts';out.mkdir(exist_ok=True)
 def save(fig,name):
  fig.savefig(out/(name+'.png'),dpi=180,bbox_inches='tight',facecolor='white');fig.savefig(out/(name+'.svg'),bbox_inches='tight',facecolor='white');plt.close(fig)
 fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
 for ax,metric_,ylabel in [(axes[0],'emPercent','EM（%）'),(axes[1],'f1','Token F1')]:
  for m in METHODS:
   ys=[next(r for r in bundle['summary'] if r['split']==s['id'] and r['method']==m['id'])[metric_] for s in SPLITS]
   ax.plot(range(3),ys,'o-',label=m['short'],color=m['color'],linewidth=2.4,markersize=5)
   for x,y in enumerate(ys):ax.annotate(f'{y:.2f}' if metric_=='emPercent' else f'{y:.3f}',(x,y),xytext=(5,6),textcoords='offset points',fontsize=8,color=m['color'])
  ax.set_xticks(range(3),['训练集（178标签）','验证集（196题）','测试集（299题）']);ax.set_ylabel(ylabel);ax.set_xlabel('数据划分（各方法在同一划分上同题评估）');ax.set_ylim((0,65) if metric_=='emPercent' else (0,.75));ax.legend(fontsize=8,loc='upper left')
 fig.suptitle('四种固定方法在训练、验证、测试划分上的表现',fontsize=15,fontweight='bold');save(fig,'split_comparison')
 for s in SPLITS:
  fig,axes=plt.subplots(1,2,figsize=(13,4.6),layout='constrained');rr=bundle['curves'][s['id']]
  for ax,suffix,ylabel in [(axes[0],'EM','累计 EM（%）'),(axes[1],'F1','累计 Token F1')]:
   for m in METHODS:ax.plot([r['position'] for r in rr],[r[m['id']+'_'+suffix] for r in rr],label=m['short'],color=m['color'],linewidth=1.7,alpha=.95)
   ax.set_xlabel('已评估题数（固定题目编号顺序）');ax.set_ylabel(ylabel);ax.set_ylim((0,100) if suffix=='EM' else (0,1));ax.legend(fontsize=8,loc='upper right')
  fig.suptitle(s['name']+' · 四方法同坐标累计评估（非训练收敛曲线）',fontsize=14,fontweight='bold');save(fig,'cumulative_'+s['id'])
 colors=['#7655a8','#d18b2f','#087f72']
 for suffix,ylabel in [('EM','累计 EM（%）'),('F1','累计 Token F1')]:
  fig,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained')
  for ax,m in zip(axes.flat,METHODS):
   for s,color in zip(SPLITS,colors):
    rr=bundle['curves'][s['id']];ax.plot([r['progressPercent'] for r in rr],[r[m['id']+'_'+suffix] for r in rr],label=s['name'],color=color,linewidth=1.7)
   ax.set_title(m['name'],fontsize=11);ax.set_xlabel('该划分已评估题目比例（%）');ax.set_ylabel(ylabel);ax.set_ylim((0,100) if suffix=='EM' else (0,1));ax.legend(fontsize=8)
  fig.suptitle('训练／验证／测试同坐标累计评估 · '+suffix+'（非epoch曲线）',fontsize=15,fontweight='bold');save(fig,'three_splits_'+suffix.lower())

if __name__=='__main__':
 b=build();charts(b);print(json.dumps({'summary':b['summary'],'paired_test':[p for p in b['paired'] if p['split']=='test']},ensure_ascii=False,indent=2))
