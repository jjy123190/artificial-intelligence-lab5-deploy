export function build(p,E,P,base){
  const W=1280,H=720,F='Microsoft YaHei',FL='Segoe UI';
  const S=[], meta=[];
  p.theme.defaultFont=F;
  const rect=(s,x,y,w,h,fill=P.paper,line=P.border,round=false)=>s.shapes.add({geometry:round?'roundRect':'rect',position:{left:x,top:y,width:w,height:h},fill,line:{fill:line||'none',width:line?1:0}});
  const txt=(s,text,x,y,w,h,size=24,color=P.ink,bold=false,align='left',face=F)=>s.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0},text:{text,style:{fontSize:size,typeface:face,color,bold,alignment:align,verticalAlignment:'middle'}}});
  const rule=(s,x,y,w,color=P.border,h=1)=>rect(s,x,y,w,h,color,null);
  const pill=(s,text,x,y,w,color=P.primary,bg=P.primarySoft)=>{rect(s,x,y,w,30,bg,null,true);txt(s,text,x-2,y-1,w+4,32,14,color,true,'center');};
  const arrow=(s,x,y,w=30,color=P.primary)=>s.shapes.add({geometry:'rightArrow',position:{left:x,top:y,width:w,height:16},fill:color,line:{fill:'none',width:0}});
  function foot(s,i,source=''){rule(s,64,674,1152);txt(s,'实验五 · 豪萨语 RAG',54,680,220,23,12,P.muted);txt(s,source,260,680,830,23,12,P.muted,false,'right');txt(s,String(i).padStart(2,'0')+' / 20',1120,680,108,23,12,P.muted,false,'right',FL);}
  function slide(section,title,subtitle,source,notes){const s=p.slides.add({width:W,height:H,background:{fill:P.bg}});S.push(s);txt(s,section,54,18,1154,28,14,P.primary,true);txt(s,title,54,57,1172,76,36,P.ink,true);if(subtitle)txt(s,subtitle,54,132,1166,37,18,P.muted);foot(s,S.length,source);s.speakerNotes.text=notes+'\n\n资料来源：'+source;meta.push({number:S.length,section,title,subtitle,source,notes:s.speakerNotes.text});return s;}
  function note(s,text,y=608,color=P.primary,bg=P.primarySoft){rect(s,64,y,1152,46,bg,null,true);txt(s,text,76,y,1126,46,20,color,true);}
  function legend(s,y=177,x=72){for(const [i,m] of E.methods.entries()){rect(s,x+i*274,y+12,12,12,P[m.id],null,true);txt(s,m.short,x+16+i*274,y,250,34,17,P.ink);}}
  const image=(s,name,x,y,w,h,alt)=>s.images.add({path:base+'/assets/'+name,alt,position:{left:x,top:y,width:w,height:h},fit:'contain'});
  const metric=(s,value,label,x,y,w=300,color=P.primary)=>{txt(s,value,x,y,w,85,56,color,true);txt(s,label,x,y+85,w,40,19,P.muted);};
  const test=Object.fromEntries(E.summary.filter(r=>r.split==='test').map(r=>[r.method,r]));
  const caseBy=n=>E.cases.find(c=>c.key==='hau:test:'+n);
  // 01 Cover: a clear result, the same website palette and method colors.
  {
    const s=p.slides.add({width:W,height:H,background:{fill:P.bg}});S.push(s);
    rect(s,64,58,54,6,P.primary,null);txt(s,'人工智能课程实验  /  实验五',54,83,680,34,17,P.primary,true);
    txt(s,'豪萨语检索增强问答',54,161,760,93,49,P.ink,true);txt(s,'实验流程与结果汇报',54,249,740,78,41,P.ink,true);
    txt(s,'从双语表示与校验，到四种冻结推理流程的同题比较',55,348,720,69,23,P.muted);
    txt(s,'AfriQA  ·  705 篇来源文档\n2026 年 12 月 22 日',55,490,700,89,21,P.muted);
    rect(s,850,143,366,437,P.paper,P.border,true);pill(s,'TEST · 299 题',886,173,288,P.primary,P.surface);
    txt(s,'41.81%',877,228,312,109,66,P.C_plus,true,'center',FL);txt(s,'C＋ 完全匹配率',883,333,300,40,23,P.ink,true,'center');
    rule(s,887,398,292);txt(s,'相对 C 多命中 8 题',888,418,286,49,24,P.primary,true,'center');txt(s,'EM +2.68 个百分点\nF1 0.5064',887,471,293,72,22,P.muted,false,'center');
    foot(s,1,'来源：阶段十八 summary.csv、paired.csv');s.speakerNotes.text='本次汇报围绕豪萨语问答展开：用户以豪萨语提问，知识主要保存于英语文档。先介绍数据和历史三模块方案，再讲当前四种冻结流程的统一比较，最后用逐题案例解释收益与代价。当前C＋在299题测试集命中125题，EM为41.81%；相对C增加8题。';meta.push({number:1,section:'封面',title:'豪萨语检索增强问答｜实验流程与结果汇报',notes:s.speakerNotes.text});
  }
  // 02 Task and questions.
  {
    const s=slide('01  问题与目标','把豪萨语问题与可追溯证据连起来','实验同时观察检索、答案匹配与作答成本。','课程实验报告 §1、§4','任务来自AfriQA豪萨语问答。知识库有705篇来源文档。单语路线使用相同文档ID的固定豪萨语机器译文，跨语路线使用固定问题译文检索英语。三个实验问题分别对应方法总体效果、答案处理的作用，以及额外调用与错误变化。');
    const xs=[64,466,868];const labels=['豪萨语问题','英语来源文档','豪萨语短答案'];const sub=['保留原问题与固定译文','Top3 检索 · 保存来源 ID','对照别名 EM 与 token F1'];
    for(let i=0;i<3;i++){rect(s,xs[i],200,348,149,P.paper,P.border,true);pill(s,String(i+1).padStart(2,'0'),xs[i]+22,217,44);txt(s,labels[i],xs[i]+18,252,312,47,27,P.ink,true);txt(s,sub[i],xs[i]+18,300,314,31,17,P.muted);if(i<2)arrow(s,xs[i]+363,265,26);}
    rule(s,64,393,1152);
    const qs=[['证据是否有效','同一批问题比较 A、B、C、C＋'],['增益出现在哪一步','检索召回与生成后处理分开观察'],['收益需要多少代价','同时记录追加调用、退步题与事实范围']];
    qs.forEach((q,i)=>{txt(s,'Q'+(i+1),xs[i]-10,422,66,48,30,P.primary,true,undefined,FL);txt(s,q[0],xs[i]+55,426,281,40,24,P.ink,true);txt(s,q[1],xs[i]+55,477,275,85,21,P.muted);});
  }
  // 03 Data and execution sequence.
  {
    const s=slide('02  数据与执行流程','同一问题、同一分母，先封存预测再评分','AfriQA 豪萨语；来源组用于去重与成对重采样。','PROTOCOL.md；summary.csv；audit.json','训练划分有179个输入，178个有豪萨语参考答案。没有标签的一题仍保留预测，答案指标以178为分母，检索指标以179为分母。Dev196已用于开发。Test299的C/C＋在阶段十六已评估，本轮补齐固定A/B。新策略后续需要新的独立保留集。所有方法使用相同题目集合与顺序；新增预测在读取标签评分前封存。');
    const ds=[['Train','179 / 178','输入 / 有标签','171 个来源组'],['Dev','196 / 196','输入 / 有标签','186 个来源组'],['Test','299 / 299','输入 / 有标签','279 个来源组']];
    ds.forEach((d,i)=>{const x=64+390*i;rect(s,x,186,372,206,P.paper,P.border,true);txt(s,d[0],x+16,194,320,40,21,i===2?P.primary:P.muted,true,undefined,FL);txt(s,d[1],x+14,232,330,82,48,P.ink,true,undefined,FL);txt(s,d[2],x+18,306,316,35,18,P.muted);txt(s,d[3],x+18,351,316,30,18,P.muted);});
    txt(s,'执行顺序',54,414,400,40,23,P.ink,true);
    const steps=['隔离标签','冻结代码与输入','运行四方法','封存预测','统一评分'];
    steps.forEach((v,i)=>{const x=64+i*237;rect(s,x,467,204,61,i===3?P.primary:P.surface,null,true);txt(s,v,x,471,204,51,21,i===3?P.paper:P.ink,true,'center');if(i<4)arrow(s,x+213,489,16,P.muted);});
    txt(s,'705 篇同源文档  ·  674 个问题  ·  2696 条逐题评分',54,554,1162,46,23,P.primary,true);
    txt(s,'Dev 已用于开发；Test 复用既有 C/C＋预测并补齐固定 A/B。',54,612,1166,31,18,P.muted);
  }
  // 04 Historical architecture.
  {
    const s=slide('03  历史方案 v16','先训练共享表示与校验，再检验端到端收益','三个模块依次处理语言对齐、候选排序和生成后支持检查。','课程实验报告 §2–3；reranker_aligned_v5.py；support_repair_v16.py','历史方案冻结multilingual-e5-small和Gemma主体。查询适配器是384→8→384的低秩残差映射，使用文档与双语InfoNCE训练。R5只重排前20候选并保留3篇。支持分类器使用2318维输入，隐藏层32，阈值0.4，与规则一起决定保留或修正。校验失败最多修正一次，仍失败则规范拒答。当前C＋使用另一条冻结答案整理流程。');
    const blocks=[['01','双语共享表示','冻结 multilingual-e5-small','384 维向量\nrank-8 查询残差适配器'],['02','正负文档对比重排','正例来源 + 3 个弱负例','文档与双语 InfoNCE\nTop20 重排 → Top3'],['03','事实支持检查','外部支持分类器 + 规则','隐藏层 32 · 阈值 0.4\n最多一次反馈修正']];
    blocks.forEach((d,i)=>{const x=64+391*i;rect(s,x,194,370,255,P.paper,P.border,true);pill(s,d[0],x+20,210,47);txt(s,d[1],x+15,255,335,52,25,P.ink,true);txt(s,d[2],x+15,312,335,40,19,P.primary,true);txt(s,d[3],x+15,364,335,65,21,P.muted);if(i<2)arrow(s,x+376,311,12);});
    rect(s,64,483,1152,99,P.surface,null,true);txt(s,'初答',77,507,120,44,24,P.ink,true,'center');arrow(s,218,520,38);txt(s,'支持与规则检查',271,507,260,44,24,P.ink,true,'center');arrow(s,548,520,38);txt(s,'通过：保留\n失败：修正一次',604,489,287,81,22,P.primary,true,'center');arrow(s,911,520,38);txt(s,'仍失败\n规范拒答',976,490,215,79,22,P.ink,true,'center');
    txt(s,'历史训练模块：查询适配器与支持分类器；E5、Gemma 主体保持冻结。',54,608,1158,40,20,P.muted);
  }
  // 05 Historical negative result, kept explicit.
  {
    const s=slide('03  历史方案的观察','检索排序改善，完整校验降低了作答覆盖','分别保留 Dev196 检索结果与同批 Dev12 生成结果。','课程实验报告 §5–7；历史 v16 离线复算','左侧为Dev196来源文档Recall@3，R5从直接跨语的63.78%提高到78.57%，单语B为78.06%。这组数据用于检索方案选择。右侧为同一批Dev12，E对比重排加入校验成为G后，F1从0.3406降为0.2239，回答从11/12降为5/12。G的EM是1/12，B为2/12。保留这项负结果，因为它影响对完整三模块方案的判断。历史36条英文辅助核查用于诊断，不能替代豪萨语事实性评价。');
    rect(s,64,189,551,390,P.paper,P.border,true);txt(s,'Dev196 · 文档 Recall@3',80,199,510,47,25,P.ink,true);const rs=[['直接跨语',63.78,P.A],['密度校正',72.45,P.B],['对比重排 R5',78.57,P.primary],['单语 B',78.06,P.muted]];
    rs.forEach((r,i)=>{const y=270+i*69;txt(s,r[0],78,y-6,154,40,18,P.ink);rect(s,248,y+6,233,21,P.surface,null);rect(s,248,y+6,233*r[1]/100,21,r[2],null);txt(s,r[1].toFixed(2)+'%',485,y-5,117,42,21,r[2],true,undefined,FL);});
    rect(s,639,189,577,390,P.paper,P.border,true);txt(s,'同批 Dev12 · E → G',656,199,529,47,25,P.ink,true);txt(s,'对比重排',804,260,175,37,19,P.muted,true,'center');txt(s,'＋完整校验',990,260,192,37,19,P.primary,true,'center');
    const rows=[['F1','0.3406','0.2239'],['回答数','11 / 12','5 / 12'],['EM','2 / 12','1 / 12']];rows.forEach((r,i)=>{let y=304+i*71;rule(s,665,y-3,527);txt(s,r[0],660,y,148,57,20,P.muted);txt(s,r[1],794,y,184,57,30,P.ink,true,'center',FL);txt(s,r[2],987,y,192,57,30,P.primary,true,'center',FL);});
    note(s,'完整 G 拒答 7 / 12；单语 B 的 EM 为 2 / 12。',608);
  }
  // 06 Controlled current pipelines.
  {
    const s=slide('04  当前四方法','四种冻结流程逐步引入证据与答案整理','同一批问题、同一来源语料；完整流程的差异同时包含翻译与证据语言。','PROTOCOL.md；课程实验报告 §4','A直接用原豪萨语问题询问Gemma。B以原豪萨语问题在固定豪萨语机译文库检索Top3并回答。C使用固定NLLB问题译文，在英文E5文库检索后生成英文初答，再转成豪萨语。C＋复用C的检索与初答，追加类型约束短答及名称保护。四组当前评估均为冻结推理，参数更新为0。C＋没有启用历史支持分类器和反馈修正。');
    const rows=[['A','原生 LLM',['豪萨语原问题','无外部证据','Gemma 回答','豪萨语答案']],['B','豪萨语单语 RAG',['豪萨语原问题','豪萨语文库 · Top3','Gemma 回答','豪萨语答案']],['C','翻译＋英文检索',['固定 NLLB 问题译文','英文 E5 · Top3','英文初答','转为豪萨语']],['C_plus','短答整理／名称保护',['复用 C 的检索','复用 C 的英文初答','类型约束短答','名称保护与转换']]];
    rows.forEach((r,i)=>{const y=190+i*101,c=P[r[0]];rect(s,64,y,1152,84,P.paper,i===3?P.C_plus:P.border,true);rect(s,64,y,6,84,c,null);txt(s,r[0].replace('_plus','＋'),81,y+3,73,43,27,c,true,undefined,FL);txt(s,r[1],81,y+43,226,31,17,P.muted);r[2].forEach((q,j)=>{const x=318+j*224;txt(s,q,x,y+11,211,62,20,j===2&&i===3?P.C_plus:P.ink,i===3&&j>=2,'center');if(j<3)arrow(s,x+208,y+36,12,c);});});
    note(s,'本轮参数更新 0；C 与 C＋使用完全相同的检索结果和初答。',610,P.C_plus,'#e6f1ea');
  }
  // 07 Current C-plus internals.
  {
    const s=slide('04  C＋的处理细节','在同一初答上整理短答，并保护专名','输入包含原豪萨语问题、固定问题译文与已保存的英文答案。','阶段十五 run_experiment.py：eligible、decide、localize','eligible要求已有非空、非拒答初答，且不是纯数字或Yes/No。符合条件时至多一次短答编辑调用，输出keep、extract或boolean，以及答案类型。非布尔抽取要求答案是原文连续子串；格式不合法或越界时回退原答案。之后数字直接复制，匹配问题及类型门控的专名保留，普通文本按固定NLLB转换；未改变且未保护的答案沿用C的豪萨语输出。各组件的独立贡献需通过消融分开估计。');
    const vals=[['复用 C','检索证据 + 英文初答'],['短答整理','满足条件时调用一次'],['检查候选','格式与范围约束'],['输出转换','数字 / 专名 / 普通文本']];
    vals.forEach((a,i)=>{const x=64+i*292;rect(s,x,205,270,127,P.paper,P.border,true);txt(s,String(i+1).padStart(2,'0'),x+9,214,55,33,17,P.primary,true,undefined,FL);txt(s,a[0],x+12,252,240,37,25,P.ink,true);txt(s,a[1],x+12,292,245,28,16,P.muted);if(i<3)arrow(s,x+275,260,12);});
    const branches=[['数字','97 → 97','直接保留数字字面量'],['专名','Muhammad → Muhammad','问题与答案类型共同触发'],['普通文本','英文短答 → 豪萨语','复用或固定 NLLB 转换']];
    branches.forEach((a,i)=>{const x=64+i*390;rect(s,x,391,372,169,P.surface,null,true);pill(s,a[0],x+22,408,87,P.C_plus,'#e6f1ea');txt(s,a[1],x+16,451,338,52,i===1?22:23,P.ink,true);txt(s,a[2],x+16,508,339,38,18,P.muted);});
    note(s,'短答编辑读取问题与英文初答；格式或范围不符时保留原答案。',610);
  }

  // 08 Metrics and fixed evaluation conditions.
  {
    const s=slide('05  评价协议','用答案匹配、文档召回和成对差值定位变化','指标共用冻结预测；答案分母与检索分母分别记录。','PROTOCOL.md；summary.csv；paired.csv','EM先规范化答案，再与豪萨语参考别名集合比较；token F1取与参考答案的词元重叠分数。Recall@3检查标注来源文档是否进入前三。Train答案指标分母178、检索分母179；Dev和Test分别为196和299。成对区间按来源文章组抽样，Test为279组，重复10000次、种子20261219。当前独立豪萨语事实性指标H_auto未赋值，后续以豪萨语原文核查补齐。生成主体为gemma4:e2b；三篇证据共用1536个实际Gemma token的预算。');
    const cards=[['EM','完全匹配率','规范化输出与参考别名逐一比较','判断是否命中目标答案'],['F1','Token F1','按词元计算精确率与召回率','观察部分匹配与冗余文本'],['R@3','来源文档召回','标注来源是否进入 Top3','定位检索入口的遗漏']];
    cards.forEach((a,i)=>{const x=64+390*i;rect(s,x,191,372,209,P.paper,P.border,true);txt(s,a[0],x+12,200,120,63,36,P.primary,true,undefined,FL);txt(s,a[1],x+127,211,225,49,23,P.ink,true);txt(s,a[2],x+13,280,344,57,21,P.ink);txt(s,a[3],x+13,351,344,34,18,P.muted);});
    rect(s,64,429,1152,105,P.surface,null,true);txt(s,'成对比较',78,442,218,62,25,P.ink,true);txt(s,'279 个来源组',292,441,278,58,29,P.primary,true);txt(s,'10,000 次重采样',580,442,310,55,27,P.ink,true);txt(s,'95% 区间',921,442,269,55,27,P.ink,true);
    txt(s,'固定项：Gemma 主体、NLLB 译文、Top3、1536-token 证据预算。',54,552,1172,41,22,P.muted);
    note(s,'事实性评价：H_auto 尚未赋值；下一轮增补豪萨语原文核查。',610);
  }
  // 09 Main Test result with editable shapes and values.
  {
    const s=slide('06  Test 主结果','C＋在 299 题上命中 125 题','四方法使用同一题目集合；条形长度表示 EM。','阶段十八 summary.csv','从A到B，加入豪萨语证据后EM从12.04%提高到29.77%；C的翻译与英文检索流程达到39.13%；C＋达到41.81%。C＋比B多命中36题，比C多命中8题。F1保持同样排序。这里比较的是完整冻结流程，B和C同时改变问题翻译及证据语言。');
    const heads=[['方法',78,268],['EM',365,464],['命中 / 299',867,161],['Token F1',1037,163]];heads.forEach(h=>txt(s,h[0],h[1],193,h[2],38,18,P.muted,true));
    const labels={A:'A  原生 LLM',B:'B  单语 RAG',C:'C  英文检索 RAG',C_plus:'C＋  短答改进'};
    E.methods.forEach((m,i)=>{const r=test[m.id],y=245+i*83,c=P[m.id];if(i===3)rect(s,64,y-7,1152,76,'#e6f1ea',null,true);txt(s,labels[m.id],79,y,278,61,25,c,true);rect(s,377,y+19,361,22,P.surface,null);rect(s,377,y+19,361*r.emPercent/45,22,c,null);txt(s,r.emPercent.toFixed(2)+'%',738,y,128,61,26,c,true,'right',FL);txt(s,String(r.emCount),882,y,147,61,31,P.ink,true,'center',FL);txt(s,r.f1.toFixed(4),1042,y,162,61,30,P.ink,true,'center',FL);});
    note(s,'C＋相对 B 多命中 36 题；相对 C 多命中 8 题，F1 增加 0.0210。',610,P.C_plus,'#e6f1ea');
  }
  // 10 Paired estimates and generation cost.
  {
    const s=slide('06  增益与成本','C＋新增 8 个 EM 命中，追加 204 次调用','Test · 来源组配对 bootstrap 的 95% 区间。','paired.csv；summary.csv；课程实验报告 §6','左图使用保存的来源文章组配对重采样区间。C＋相对C的EM差值为2.68个百分点，95%区间1.00至4.68；F1差值为0.0210，区间0.0065至0.0378。逐题有8个EM提升、0个EM退步，17个F1提升、6个F1退步。初答有298次唯一调用，C＋追加204次，总计502次；增量生成耗时80.05秒来自运行记录，不包括翻译和模型加载。初答记录生成耗时151.06秒。');
    rect(s,64,193,693,386,P.paper,P.border,true);image(s,'paired_em.png',69,204,682,364,'Test四组配对EM差值及95%来源组bootstrap区间');
    rect(s,783,193,433,386,P.paper,P.border,true);txt(s,'C＋ 相对 C',797,207,395,43,25,P.C_plus,true);txt(s,'204',800,262,204,76,52,P.primary,true,undefined,FL);txt(s,'次追加调用',996,284,195,38,21,P.muted);
    txt(s,'80.05',800,343,204,76,49,P.primary,true,undefined,FL);txt(s,'秒记录生成时间',996,365,199,40,19,P.muted);rule(s,807,438,383);
    txt(s,'EM：8 提升 / 0 退步',799,455,389,40,23,P.ink,true);txt(s,'F1：17 提升 / 6 退步',799,502,389,40,23,P.muted);
    note(s,'图中耗时按生成调用记录汇总，不含翻译和模型加载。',610);
  }
  // 11 Complete split comparison.
  {
    const s=slide('06  三划分复核','三个划分均呈现 A < B < C < C＋的排序','图中标注 C＋数值；完整 12 行结果见附录。','阶段十八 summary.csv','Train和Dev复用相应冻结输入，三划分的EM与F1排序一致。C＋的Train EM为41.01%，Dev为42.86%，Test为41.81%；F1分别为0.5141、0.5488、0.5064。Train以178个有标签问题计算。此图用于检查方法结果在不同划分的表现，Dev参与过开发。');
    legend(s,174);rect(s,64,215,1152,380,P.paper,null,true);image(s,'split_results.png',65,215,1150,380,'Train Dev Test四方法EM与Token F1分组柱状图');
    note(s,'C＋ 的 Test EM 为 41.81%，对应 125 / 299 个完全匹配答案。',612,P.C_plus,'#e6f1ea');
  }
  // 12 Cumulative evaluation curves.
  {
    const s=slide('06  累计评估曲线','按固定顺序累计到 299 题，终点与主表一致','每加入一道题，重新计算当前前缀的 EM 与 F1。','阶段十八 curves.csv；experiment.json','横轴是已评估题数，曲线描述固定题目顺序下累计分数的变化；当前四方法参数更新为0。前段题数少，单题对累计平均值的影响较大。到299题时，四条曲线末端对应主结果表：A 12.04%、B 29.77%、C 39.13%、C＋41.81%。六组累计图和所有逐点数据保存在交付目录。');
    legend(s,174);rect(s,64,215,1152,380,P.paper,null,true);image(s,'cumulative_test.png',65,215,1150,380,'固定题序的Test累计EM和Token F1曲线');
    note(s,'读图：横轴为已评估题数；前段单题对累计平均值的影响更大。',612);
  }
  // 13 Representative gains.
  {
    const s=slide('07  逐题案例','短答整理与专名保护带来可定位的匹配收益','两例的 C 已包含正确事实；C＋改变最终答案形式。','scores.jsonl：hau:test:18、22；corpus.json','第18题问加拿大大学数，参考为97。C已有97这一事实，但完整句子的F1只有0.25，C＋抽取97后EM和F1都为1。第22题问伊斯兰教最后的先知，C的英文初答就是Muhammad，转为豪萨语后成为Muhammadu；名称保护恢复参考拼写Muhammad。A和B在第22题已经命中，所以该例说明C到C＋的输出变化。来源片段分别为As of 2021, there are 97 universities in Canada，以及Muhammad is the last of the prophets sent by God。');
    for(const [i,n] of [18,22].entries()){const c=caseBy(n),x=64+i*588;rect(s,x,188,564,405,P.paper,P.border,true);pill(s,'TEST '+n,x+22,203,108,P.primary,P.surface);txt(s,i===0?'数量题：保留答案核心':'人名题：保留来源拼写',x+15,248,529,40,25,P.ink,true);txt(s,c.question,x+16,294,530,46,21,P.muted,false,'left',FL);rule(s,x+25,349,514);txt(s,'C',x+15,368,55,39,21,P.C,true);txt(s,c.answers.C.answer,x+70,358,474,62,25,P.ink,false,'left',FL);txt(s,'C＋',x+15,434,60,47,21,P.C_plus,true);txt(s,c.answers.C_plus.answer,x+70,425,472,66,i===0?39:32,P.C_plus,true,'left',FL);txt(s,'EM  0 → 1',x+16,503,225,43,24,P.C_plus,true,undefined,FL);txt(s,'F1  '+c.answers.C.f1.toFixed(2)+' → 1.00',x+252,503,283,43,23,P.muted,false,'right',FL);txt(s,'来源：'+c.goldTitle,x+16,555,530,26,15,P.muted);}
    note(s,'来源文档均已进入 Top3；最终输出的长度与拼写发生变化。',615);
  }
  // 14 Failure and factual scope.
  {
    const s=slide('07  逐题案例','词面得分与事实范围需要分别核查','专名处理可能保留英文连接词；数字抽取可能丢失限定语。','scores.jsonl：hau:test:145、26；corpus.json','第145题参考为Larry Page da Sergey Brin。C为Larry Page da kuma Sergey Brin，F1为0.9091；C＋保留整段英文人名后得到Larry Page and Sergey Brin，F1降为0.8000，两者EM均为0。第26题参考为30，C＋抽取30后EM提升，但来源写的是over 30，初答也保留这一限定。因此还要核查抽取是否改变原命题范围。其他数量案例还涉及地域范围和豪萨语拼写；这些都要进入原文事实核查。');
    rect(s,64,191,564,405,P.paper,P.border,true);pill(s,'TEST 145',85,206,117,P.primary,P.surface);txt(s,'英文连接词降低豪萨语匹配',80,250,528,47,25,P.ink,true);txt(s,'参考：Larry Page da Sergey Brin',80,305,526,42,21,P.muted);
    txt(s,'C',80,366,63,36,21,P.C,true);txt(s,'Larry Page da kuma Sergey Brin',143,349,456,62,23,P.ink,false,'left',FL);txt(s,'C＋',80,434,65,36,21,P.C_plus,true);txt(s,'Larry Page and Sergey Brin',143,418,456,61,23,P.ink,false,'left',FL);rule(s,88,505,514);txt(s,'F1  0.9091 → 0.8000',80,525,531,51,30,P.primary,true,undefined,FL);
    rect(s,652,191,564,405,P.paper,P.border,true);pill(s,'TEST 26',674,206,109,P.primary,P.surface);txt(s,'数值命中，同时丢失 “over”',668,250,529,47,25,P.ink,true);txt(s,'参考：30',668,305,524,42,21,P.muted);txt(s,'初答',669,366,91,37,21,P.C,true);txt(s,'There are over 30 newspapers…',761,349,424,65,24,P.ink,false,'left',FL);txt(s,'C＋',669,434,85,39,21,P.C_plus,true);txt(s,'30',761,420,424,65,36,P.C_plus,true,undefined,FL);rule(s,676,505,514);txt(s,'EM  0 → 1',668,525,514,51,30,P.C_plus,true,undefined,FL);
    note(s,'核查单位：答案中的实体、数量限定、时间范围与问题所问关系。',615);
  }
  // 15 Localize next-stage work without inventing a causal split.
  {
    const s=slide('08  错误定位','174 道未完全匹配题，优先检查证据进入答案的路径','C＋ · Test299 · 按来源文档是否进入 Top3 划分。','summary.csv；scores.jsonl；课程实验报告 §8','C＋有174道EM未命中题，其中134题的标注来源已经在Top3内，40题来源未进入Top3。两部分组成全部EM未命中题。另有56题存在部分词面重叠，这与来源命中划分交叉。来源文档被检索到不等于包含答案的段落被1536-token证据预算保留，因此下一步需要分别记录来源召回、答案段是否进入输入窗口以及生成是否得到支持。现有计数是定位线索，具体错误原因要按题核查。');
    txt(s,'未完全匹配：174 题',54,185,1165,53,27,P.ink,true);
    const hitw=1152*134/174;rect(s,64,258,hitw,85,P.primary,null);rect(s,64+hitw,258,1152-hitw,85,P.B,null);txt(s,'134 题 · 来源已进入 Top3',81,269,hitw-30,64,31,P.paper,true);txt(s,'40 题 · 未命中',64+hitw+2,276,1152-hitw-4,48,24,P.paper,true,'center');
    txt(s,'56 题存在部分词面重叠（EM = 0、F1 > 0），与上方分类交叉。',54,368,1160,48,23,P.muted);
    const checks=[['来源召回','标注来源进入 Top3？'],['段落入窗','含答案片段进入提示？'],['生成支持','答案关系与来源一致？']];checks.forEach((a,i)=>{const x=64+390*i;rect(s,x,454,372,116,P.paper,P.border,true);txt(s,a[0],x+15,465,338,44,26,P.ink,true);txt(s,a[1],x+15,516,338,38,21,P.muted);if(i<2)arrow(s,x+376,504,11);});
    note(s,'下一轮把“来源命中 → 答案段入窗 → 生成支持”三项逐题保存。',612);
  }
  // 16 Minimal follow-up matrix.
  {
    const s=slide('09  下一轮实验','围绕证据段、答案类型、事实性和调用成本做最小实验','每次固定比较条件，记录明确的通过指标。','课程实验报告 §9：下一步实验矩阵','第一，在相同Top3和1536个实际token预算下比较文档前缀与相关片段选择，判断答案段是否进入提示。第二，用短答整理开关与名称保护开关构成2×2消融，逐项估计贡献并检查EM、F1与数量限定。第三，建立豪萨语原文事实核查，报告支持率、作答覆盖与条件错误率。第四，在训练来源组内比较短答触发范围，同时记录追加调用和端到端耗时。新策略在训练来源组内选择并冻结，再用新的独立保留集确认。');
    const cols=[64,237,748],width=[173,511,468];rect(s,64,192,1152,46,P.surface,null,true);['检查位置','最小改动','主要判据'].forEach((t,i)=>txt(s,t,cols[i]+6,197,width[i]-12,34,20,P.primary,true));
    const rows=[['证据片段','同预算：文档前缀 vs 相关片段','答案段入窗率、EM / F1'],['答案类型','2 × 2：短答整理 × 名称保护','独立增益、限定语保留'],['事实核查','豪萨语原文 + 来源关系核查','支持率、覆盖率、条件错误率'],['调用成本','比较短答编辑的触发范围','准确率、追加调用、端到端时间']];
    rows.forEach((r,i)=>{const y=249+i*79;rect(s,64,y,1152,69,i%2?P.surface:P.paper,null,true);r.forEach((t,j)=>txt(s,t,cols[j]+6,y+4,width[j]-12,59,j===0?23:21,j===0?P.primary:P.ink,j===0));});
    note(s,'在 Train 来源组内选择并冻结新策略，再用独立保留集确认。',612);
  }
  // 17 Website integration, same data and palette.
  {
    const s=slide('10  展示与交付','网页把汇总、曲线与逐题证据连成同一条查看路径','同一份冻结 experiment.json 驱动实验五的五个展示模块。','实验五网页实机截图；experiment.json','展示地址为http://127.0.0.1:8876/#/labs/lab05/comparison。建议先选Test查看四方法结果，再切到累计曲线，随后展示18、22和145题，最后打开协议与改进方向。页面切换读取固定结果，不触发模型推理。PPT沿用网页的暖米色背景、陶土色强调、深棕色正文，以及A灰、B橙、C蓝、C＋绿四种方法颜色。');
    rect(s,64,198,950,438,P.paper,P.border,true);image(s,'website-results-cropped.png',73,207,932,421,'本地实验五网站测试集四方法结果截图');
    txt(s,'演示顺序',1030,205,184,43,24,P.primary,true);const nav=['对比结果','累计曲线','逐题案例','固定协议','改进方向'];nav.forEach((t,i)=>{pill(s,String(i+1),1038,277+i*67,34,P.primary,P.surface);txt(s,t,1072,272+i*67,144,43,21,P.ink,i===0);});
  }
  // 18 End with conclusions and a concrete next experiment.
  {
    const s=slide('11  结论','冻结跨语流程带来可复现的词面收益','Test299 的完整流程对照，为下一轮消融提供固定参照。','summary.csv；paired.csv；历史 Dev12 记录','结论分三层：加入证据使A到B的EM提高；固定翻译加英文检索流程C高于B；C＋在同一初答上增加8个EM命中，并追加204次调用。历史三模块的重排改善了检索，但完整校验降低了小样本作答覆盖。下一轮先确认证据段入窗，再做短答与名称保护的2×2消融，并同步补豪萨语事实核查与端到端成本。');
    const vals=[['A','12.04%'],['B','29.77%'],['C','39.13%'],['C_plus','41.81%']];vals.forEach((a,i)=>{const x=64+i*292;rect(s,x,198,270,139,i===3?'#e6f1ea':P.paper,i===3?P.C_plus:P.border,true);txt(s,a[0].replace('_plus','＋'),x+16,209,229,34,22,P[a[0]],true);txt(s,a[1],x+15,253,234,62,43,P[a[0]],true,undefined,FL);if(i<3)arrow(s,x+275,263,12,P.muted);});
    rect(s,64,379,561,197,P.paper,P.border,true);txt(s,'已有证据',79,393,525,43,26,P.primary,true);txt(s,'C＋比 C 多命中 8 题\n追加 204 次生成调用\n历史完整校验降低作答覆盖',79,444,521,113,25,P.ink);
    rect(s,649,379,567,197,P.paper,P.border,true);txt(s,'下一步先做',664,393,531,43,26,P.C_plus,true);txt(s,'固定预算的证据段选择\n短答 × 名称保护的 2 × 2 消融\n豪萨语事实核查与调用成本',664,444,527,113,25,P.ink);
    note(s,'先确认答案依据进入输入，再检验各处理步骤贡献了多少收益。',614);
  }
  // 19 Full result table.
  {
    const s=slide('附录 A  完整结果','三划分、四方法的完整 EM / F1 与来源召回','答案分母：Train178、Dev196、Test299。','阶段十八 summary.csv','该表直接由experiment.json的12行summary生成。Train检索分母为179，答案分母为178。A不使用检索，因此Recall@3记为破折号。C与C＋复用同一检索结果，各划分Recall@3完全一致。所有显示值按保存的原始浮点值四舍五入。');
    const xx=[64,170,468,655,818,985],ww=[106,298,187,163,167,231];rect(s,64,183,1152,41,P.surface,null);['划分','方法','EM 命中','EM (%)','Token F1','Recall@3 (%)'].forEach((t,i)=>txt(s,t,xx[i]+2,184,ww[i]-4,39,17,P.primary,true,i>1?'center':'left'));
    const lname={A:'A · 原生 LLM',B:'B · 单语 RAG',C:'C · 英文检索 RAG',C_plus:'C＋ · 短答改进'};
    E.summary.forEach((r,i)=>{const y=225+i*31.5;rect(s,64,y,1152,31.5,r.method==='C_plus'?'#e6f1ea':Math.floor(i/4)%2?P.surface:P.paper,null);if(i%4===0)rule(s,64,y,1152,P.border);const values=[i%4===0?r.split[0].toUpperCase()+r.split.slice(1):'',lname[r.method],r.emCount+' / '+r.labeled,r.emPercent.toFixed(2),r.f1.toFixed(4),r.retrievalRecall3===null?'—':r.retrievalRecall3.toFixed(2)];values.forEach((t,j)=>txt(s,t,xx[j]+2,y-1,ww[j]-4,33,17,j===1?P[r.method]:P.ink,r.method==='C_plus',j>1?'center':'left',j===0||j>1?FL:F));});
    txt(s,'Train 的 Recall@3 按 179 个输入计算；C 与 C＋共用 Top3 检索。',54,618,1168,34,19,P.muted);
  }
  // 20 Reproducibility, exact settings, and sources.
  {
    const s=slide('附录 B  参数与来源','参数、输入与结果文件支持离线复算','复算入口读取已保存预测；完整讲稿附逐页说明。','PROTOCOL.md；课程实验报告 §2–4、§10','当前生成模型gemma4:e2b，A/B冻结回放与C＋短答配置：num_ctx4096，num_predict128，temperature0，seed20261219，top_k64，top_p0.95，num_batch128，num_thread4；E5为multilingual-e5-small、384维、冻结。证据Top3共用1536个实际Gemma token。历史rank-8适配器：文档InfoNCE+0.25双语InfoNCE+2倍残差惩罚，温度0.05，AdamW学习率0.001、weight_decay0.1，Dev196选epoch30及beta1；支持分类器2318→32→1，dropout0.15，3种子集成，阈值0.4，10轮，lr0.001、weight_decay0.05。历史生成上限256，seed20261216。复现命令在课程作业交付_20261219目录执行；新增输出应写至新目录。来源文献按原报告保留：Ogundepo et al., AfriQA, Findings of EMNLP 2023, DOI 10.18653/v1/2023.findings-emnlp.997；Wang et al., Multilingual E5 Text Embeddings, arXiv:2402.05672；NLLB Team et al., No Language Left Behind, arXiv:2207.04672。');
    rect(s,64,190,561,206,P.paper,P.border,true);txt(s,'当前四方法：冻结推理',79,201,526,41,25,P.primary,true);txt(s,'Gemma4:e2b · temperature 0\n上下文 4096 · 生成上限 128\nE5 384 维 · Top3 · 1536-token 证据\n固定 NLLB 译文 · seed 20261219',79,252,527,126,21,P.ink);
    rect(s,649,190,567,206,P.paper,P.border,true);txt(s,'历史 v16：小模块训练',664,201,531,41,25,P.primary,true);txt(s,'查询适配器：384 → 8 → 384\nInfoNCE 温度 0.05 · 学习率 0.001\n支持头：2318 → 32 → 1 · 阈值 0.4\nE5 与 Gemma 主体冻结',664,252,527,126,21,P.ink);
    txt(s,'数据：summary.csv · paired.csv · scores.jsonl · curves.csv · corpus.json',54,413,1171,38,20,P.ink);
    txt(s,'配置：PROTOCOL.md；方法源码与逐页来源见讲稿。',54,456,1171,36,20,P.muted);
    txt(s,'技术来源：AfriQA（2023） · Multilingual E5（2024） · NLLB（2022）',54,499,1171,38,20,P.muted);
    rect(s,64,555,1152,94,P.surface,null,true);txt(s,'在原交付目录运行离线复算',78,559,1118,32,17,P.muted);txt(s,'rtk proxy python -B -X utf8 复现/reproduce_stage18.py',78,593,1118,43,24,P.primary,true,undefined,F);
  }
  if(S.length!==20) throw new Error('Expected 20 slides, got '+S.length);
  return {slides:S.length,meta};
}
