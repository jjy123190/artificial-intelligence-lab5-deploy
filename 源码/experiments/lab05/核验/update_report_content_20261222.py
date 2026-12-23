from pathlib import Path
import json, copy, re
ROOT=Path(__file__).resolve().parent.parent
REVIEW=ROOT/'报告更新审阅_20261222'
BASE=json.loads((REVIEW/'original_report_content.json').read_text(encoding='utf-8'))
EXP=json.loads((ROOT/'数据/四方法补测_20261222/experiment.json').read_text(encoding='utf-8'))
ORIGINAL=(REVIEW/'original_report.md').read_text(encoding='utf-8').splitlines()
D=copy.deepcopy(BASE)
for pi,pg in enumerate(D['pages']):
 for bi,b in enumerate(pg['blocks']):
  b['origin']=f'{pi}:{bi}'
  if 'text' in b:
   b['originalText']=b['text']
   for li,line in enumerate(ORIGINAL,1):
    if b['text']==line: b['originalLine']=li;break
  if b['kind']=='table':
   m=re.match(r'表 (\d+)',b['caption'])
   b['key']='old_'+m.group(1)

SEMICOLONS={9:[1],17:[1],29:[1,2],33:[1],39:[1],51:[1],59:[1],65:[1],80:[1],86:[1],110:[1],151:[1],153:[1],162:[1],166:[1],180:[1],184:[1],213:[1],221:[1],225:[1],235:[1],245:[1,2],259:[2],261:[1]}
for pg in D['pages']:
 for b in pg['blocks']:
  li=b.get('originalLine')
  if li in SEMICOLONS:
   n=0;out=[]
   for ch in b['text']:
    if ch=='；':
     n+=1;ch='。' if n in SEMICOLONS[li] else ch
    out.append(ch)
   b['text']=''.join(out);b['rule']='F7 分号拆句（已确认位置）'

def P(text,**kw):return dict(kind='p',text=text,**kw)
def H(text):return dict(kind='h2',text=text)
def CODE(text):return dict(kind='code',text=text)
def T(key,caption,headers,rows,widths):return dict(kind='table',key=key,caption=caption,headers=headers,rows=rows,widths=widths)
def IMG(name,caption,desc):return dict(kind='image',path='图表/四方法补测_20261222/'+name+'.png',caption=caption,alt=desc)
def change(pi,bi,text,rule='现阶段事实更新；anti-defensive-writing：结果前置、范围集中'):
 b=D['pages'][pi]['blocks'][bi];b['text']=text;b['rule']=rule

def page(title,blocks,level=2):return dict(title=title,level=level,blocks=blocks)

change(0,0,'课程实验报告　｜　豪萨语问答与英语知识库　｜　2026 年 12 月 22 日','现阶段事实更新：报告日期')
change(0,2,'本实验使用 AfriQA 豪萨语问答与 705 篇固定来源文档，比较原生 LLM、豪萨语单语 RAG、翻译后英文检索 RAG（C）及加入短答整理和名称保护的 C＋。四方法在测试集同一批 299 题上的 EM 分别为 12.04%、29.77%、39.13% 和 41.81%，F1 分别为 0.1511、0.3920、0.4855 和 0.5064。')
change(0,3,'C＋相对 C 多命中 8 题，EM 提高 2.68 个百分点，F1 提高 0.0210。按 279 个问题来源组进行 10000 次成对 bootstrap，EM 差值的 95% 区间为 [1.00, 4.68] 个百分点。训练集按 178 个有标签问题评分，验证集与测试集分别为 196、299 题，同一划分内四方法的题目和分母一致。C＋在测试集额外使用 204 次短答调用。')
change(0,4,'题目要求的历史三模块方案先构建双语共享表示，再做正负文档对比重排，生成后进行事实校验与有界修正。该方案的检索排序有所改善，但在同批 Dev12 上，完整方法 EM 为 1/12，单语 RAG 为 2/12，完整方法拒答 7/12。当前 C＋采用冻结推理流程，独立豪萨语事实性评价仍待补充。','事实更新；B5 长枚举改为执行关系；S10 统一核查名称；AD 保留历史负结果')
change(0,7,'主结果来自阶段十八补齐后的 Train／Dev／Test 四方法评估。阶段十六已评估 Test299 的 C/C＋，本轮补齐冻结 A/B，没有使用 Test 选择参数。第 2、3 节保留 v16 训练模块，第 6 至 8 节分别呈现当前结果与历史诊断。曲线按固定题目顺序累计 EM/F1，冻结推理的参数更新次数为 0。')
change(1,3,'Lewis 等提出将参数化生成模型与可检索的非参数知识结合，在知识密集型任务中使用外部文档 [2]。可追溯的外部文档便于检查回答依据，但检索命中不等于答案被正确使用。本文采用检索后生成的工程流程，未复现原论文的端到端潜文档边缘化训练。','S10 同义重命名：统一为可追溯的外部文档')
change(1,4,'Multilingual E5 通过多语言对比预训练与监督微调学习文本表示 [3]，适合提供共享向量空间。本实验冻结其 small 编码器，历史三模块方案仅训练低秩查询残差适配器。因此，该部分验证的是小样本适配效果。NLLB 为低资源语言翻译提供通用技术路线 [4]，本实验使用已有固定译文。翻译误差可能传递到检索与生成，回译一致性本身不能证明翻译正确。','F7 两处分号拆句；事实更新：区分历史训练和冻结推理')
change(1,6,'Self-RAG 将检索、生成及反思结合，通过专门训练的反思标记控制生成 [5]。本实验的历史方案采用外部支持分类器和规则，在生成后给出失败原因，最多触发一次修正。Self-RAG 的反思标记训练与这里的外部校验是不同实现。FActScore 将长文本拆为原子事实并判断知识源支持 [6]。本实验对短答案做固定参考冲突核查，保留其证据与判定记录。','F7 分号拆句；AD 直接介绍实现，集中交代与文献的差别')
change(1,7,'这几条路线共同提示：应先区分检索相关性与证据支持，再分别检查事实正确性和语言表达。某个说法没有出现在检索材料中，可能只是材料不足；一条有合法引用的答案，也可能仍然回答了错误的问题。本文先报告检索召回和词面匹配，再结合输出约定、参考冲突与拒答覆盖率解释失败来源。','B5 两处长枚举：保留指标并连接评价关系')
change(2,0,'本节与第 3 节说明已训练的 v16 历史方案。系统先将豪萨语问题与英语文档映射到共享空间，再从候选文档中选择前三篇供生成器使用。对比训练提高相关文档相对于噪声文档的得分。答案事实性由后续评价另行检查。','事实更新；F7 分号拆句；AD 集中方法范围')
D['pages'][2]['blocks'][1]['caption']='图 1 历史三模块方案与一次反馈修正'
D['pages'][2]['blocks'][1]['alt']='历史 v16 流程：共享编码、对比重排、答案生成与事实校验，失败后最多修正一次。'
change(2,10,D['pages'][2]['blocks'][10]['text'].replace('该选择使用过 Dev196，后文不能将其视为独立泛化结果。','该选择使用过 Dev196，检索结果属于开发评价。'),'F7 分号拆句；AD 将选模范围写在方法处')
change(3,7,D['pages'][3]['blocks'][7]['text']+' 当前 C＋沿用 C 的检索和初答，增加短答整理与名称保护，没有启用本节的支持分类器和修正流程。','F7 分号拆句；事实更新：当前 C＋与历史完整方法分开')

# Section 4: preserve grouping rules, replace stale Test status and settings.
old_data_group=D['pages'][4]['blocks'][2]
D['pages'][4]['blocks']=[
 P('实验数据来自 AfriQA 豪萨语子集。清理后的训练分区有 179 个输入，其中 178 个有豪萨语参考答案。验证集为 196 题，测试集为 299 题。知识库含 705 篇英语文档，豪萨语机器译文使用相同文档 ID。另有 1 条隔离样本不进入评分。'),
 T('data','数据用途与评价范围',['范围','输入／有标签','来源组','用途'],[
 ['Train','179／178','171','固定方法评估；历史训练监督'],['Dev','196／196','186','开发与检索选模；冻结结果复算'],['Test','299／299','279','四方法同题评估'],['历史 Dev12','12 × 8 条件','同批问题','v16 主对照与消融'],['历史 Dev24','24 × 2 条件','单独一批','v16 E/G 配对诊断']],[1.0,1.25,.65,3.9]),
 old_data_group,
 P('四方法在每个划分使用相同问题 ID 和固定顺序，输入集合及顺序已用 SHA-256 核对。训练集唯一缺少豪萨语标签的问题保留四个预测，EM/F1 统一按 178 题计算。Recall@3 按完整输入数计算，Train 的分母为 179。'),
 P('此前 26/196、61/196、79/196、84/196 四组计数均属于 Dev。本轮新增 A/B 的 Train179 与 Test299 输出，Dev196 重用阶段一同配置结果，C/C＋重用阶段十五与十六的冻结预测。Test299 在阶段十六已用于评估，本轮没有根据测试分数调整策略。'),
]
settings=page('当前四方法与冻结生成设置',[
 T('methods','当前四方法的处理流程',['方法','检索与回答流程'],[
 ['A 原生 LLM','豪萨语问题直接输入 Gemma，不提供外部文档。'],['B 豪萨语单语 RAG','原豪萨语问题检索固定豪萨语机译文库，使用 E5 排序的 Top3 证据。'],['C 翻译＋英文检索 RAG','固定 NLLB 译文问题检索英文 E5 文库，生成英文初答后转为豪萨语。'],['C＋短答整理／名称保护','复用 C 的检索与初答，对符合条件的回答增加一次短答处理，并保护符合规则的专名。']],[1.85,4.95]),
 P('当前 C 使用英文 E5 检索。历史表中的 C_BM25 使用翻译问题和 BM25，两者分别标记。A/B 与 C/C＋在问题翻译及证据语言上存在系统差异，四方法比较衡量完整处理流程。'),
 P('本轮 A/B 完全重放阶段一的冻结协议，使用已锁定的 gemma4:e2b，上下文 4096、输出上限 128、温度 0、seed=20261219、top_k=64、top_p=0.95、num_batch=128、num_thread=4。B 冻结 multilingual-e5-small，Top3 证据正文合计不超过 1536 个实际 Gemma token。问题译文与人工英文问题不进入 A/B 推理。'),
 P('生成前隔离参考答案，固定代码与数据摘要。新增 A/B 预测 956 条，实际独立调用 954 次，完全相同的冻结请求复用输出。942 条满足完整 JSON 约束，14 条未满足，另有 1 条触及输出上限，这些事件可能重叠。全部按冻结解析规则保留在评分分母中。预测先封存，再统一评分。'),
 P('历史 v16 的生成配置为 seed=20261216、输出上限 256、上下文 4096、温度 0、think=false。D、D′、E 使用相同固定机器翻译辅助，F/G 在 D/E 的同一初答上执行校验和最多一次修正。历史表使用原始豪萨语输出，另存本地化版本，不逐题选取更高分答案。'),
])
# Section 5
metric='文档 Recall@k 表示唯一标注 gold_doc_id 是否位于前 k 篇。只有一个标注文档，其他未标相关文档不算命中。豪萨语词面 EM 先做 NFKC、大小写归一化、标点及符号转空格，再与任一参考别名精确比较；token F1 使用词袋交集，并取各别名的最大值。有标签题全部保留在分母中，空答或冻结拒答标志对应零分。'
summary={(x['split'],x['method']):x for x in EXP['summary']}
rr=[]
for split,label in [('train','Train'),('dev','Dev'),('test','Test')]:
 b=summary[(split,'B')];c=summary[(split,'C')]
 rr.append([label,f"{b['retrievalHits3']}/{b['total']} ({b['retrievalRecall3']:.2f}%)",f"{c['retrievalHits3']}/{c['total']} ({c['retrievalRecall3']:.2f}%)"])
hist_retrieval=copy.deepcopy(D['pages'][5]['blocks'][3]);hist_retrieval['rows'][1][0]='C_BM25 翻译 BM25'
D['pages'][5]['blocks']=[H('指标定义'),P(metric),
 P('输出约定合格率检查字段和引用规则；回答覆盖率同时保留模型标志与保守文本拒答识别口径。它们反映格式和作答行为。EM/F1 衡量参考答案匹配，独立事实指标 H_auto 为空。第 7 节单独保留历史英文辅助核查。'),
 T('retrieval_current','当前三划分来源文档 Recall@3',['划分','B 单语 RAG','C 与 C＋'],rr,[1.0,2.9,2.9]),
 P('Test 上，英文检索的来源文档命中比单语检索多 42 题。C 和 C＋使用完全相同的检索结果，差异发生在生成后的答案处理。A 不检索，Recall@3 不适用。来源文档进入 Top3 只说明文档可被使用，实际答案段落是否在 1536 token 的证据预算内仍需检查。'),
 P('置信区间按 split_group_id 成对重采样，每次抽取与原划分同样数量的来源组并保留组内问题，重复 10000 次，seed=20261219，取差值分布的 2.5% 和 97.5% 分位数。Train、Dev 已用于开发，相关区间保留为描述统计。'),
]
historical_retrieval_page=page('历史三模块方案的检索诊断',[
 hist_retrieval,
 D['pages'][5]['blocks'][0] if False else P('历史 Dev196 检索表中的 D 为直接跨语 E5，D′ 加入密度校正，E 加入双语对比重排。该比较沿用原始记录，Dev 已用于选择重排检查点。'),
 P(BASE['pages'][5]['blocks'][4]['text']),
 P('在历史 Dev12 的同批回答对照中，B 的 Recall@3 为 9/12，E 为 7/12，G 沿用 E 的证据。全开发集检索略优与该小子集未占优可以同时成立，生成结果按各自实际样本单独报告。')])

# Section 6: current result tables and six figure groups.
method_names={'A':'A 原生 LLM','B':'B 豪萨语单语 RAG','C':'C 翻译＋英文检索 RAG','C_plus':'C＋短答整理／名称保护'}
mainrows=[]
for sp,label in [('train','Train'),('dev','Dev'),('test','Test')]:
 for m in ['A','B','C','C_plus']:
  x=summary[(sp,m)];mainrows.append([label,method_names[m],f"{x['emCount']}/{x['labeled']}",f"{x['emPercent']:.2f}%",f"{x['f1']:.4f}"])
old_acc=copy.deepcopy(D['pages'][6])
D['pages'][6]['blocks']=[
 H('三种划分的四方法结果'),
 P('表 <<table:main>> 使用每个划分的全部可评分问题。Train、Dev、Test 分别按 178、196、299 题评分。模型冻结后在训练划分上的评估用于描述数据表现，不表示重新训练。'),
 T('main','Train／Dev／Test 四方法答案匹配结果',['划分','方法','EM 命中数','EM','F1'],mainrows,[.65,2.65,1.10,1.10,1.30]),
 P('四方法在三种划分上均呈现 A、B、C、C＋的指标顺序。Test 上，B 比 A 多命中 53 题，C 比 B 多命中 28 题，C＋比 C 再多命中 8 题。C＋的 Dev 与 Test EM 相差 1.05 个百分点，测试 F1 比开发 F1 低 0.0423。'),
]
pairedrows=[]
for x in EXP['paired']:
 if x['split']!='test':continue
 label=f"{x['method'].replace('C_plus','C＋')} − {x['reference']}"
 pairedrows.append([label,f"+{x['emDeltaPP']:.2f}",f"[{x['emCI95'][0]:.2f}, {x['emCI95'][1]:.2f}]",f"+{x['f1Delta']:.4f}",f"[{x['f1CI95'][0]:.4f}, {x['f1CI95'][1]:.4f}]",f"{x['emGains']} / {x['emLosses']}"])
paired_page=page('测试集成对差值与生成成本',[
 T('paired','Test299 成对差值及来源组 bootstrap 区间',['比较','ΔEM\n百分点','EM 95%区间','ΔF1','F1 95%区间','EM 改善\n／退步'],pairedrows,[.78,.78,1.48,.74,1.62,1.40]),
 P('差值为同题方法得分相减，区间按 279 个来源组重采样。C＋相对 C 有 8 题从 EM=0 变为 1，没有反向变化，净增 2.68 个百分点。F1 在 17 题上升、6 题下降，平均增加 0.0210。区间描述这一固定样本的组间不确定性，数据使用历史见第 4 节。'),
 T('cost','Test299 的独立调用与记录生成耗时',['项目','C 初答','C＋追加短答'],[['独立调用次数','298','204'],['记录生成耗时','151.06 秒','80.05 秒'],['C＋累计调用','复用 C 的 298 次','合计 502 次']],[2.20,2.30,2.30]),
 P('生成耗时来自保存日志，不含问题翻译、答案翻译与模型加载。C＋的 204 次独立追加调用取得 8 个 EM 净增，成本评价需要同时考虑 F1 变化与事实性。当前短答整理和名称保护作为组合执行，各组件的独立贡献仍需消融。'),
])
figures_1=page('最终指标与训练划分累计评估',[
 P('图 2 至图 7 均由逐题记录计算。每种划分内四方法采用同一题目顺序，曲线横轴为已评估题数。跨划分对比改用已评估比例，训练集的缺失标签不计入累计 EM/F1。冻结推理没有参数更新，曲线不表示 epoch 或训练损失。'),
 IMG('split_comparison','图 2 三种划分的最终 EM 与 F1','同一坐标系比较 A、B、C、C＋在训练、验证、测试划分的 EM 与 F1。'),
 IMG('cumulative_train','图 3 训练划分四方法累计 EM 与 F1','训练179个输入中178个有标签；按固定顺序累计评估的四方法 EM 与 F1。'),
])
figures_2=page('验证与测试划分累计评估',[
 IMG('cumulative_dev','图 4 验证集四方法累计 EM 与 F1','Dev196 的四方法使用相同题目顺序，同轴比较累计 EM 与 F1。'),
 IMG('cumulative_test','图 5 测试集四方法累计 EM 与 F1','Test299 的四方法使用相同题目顺序，同轴比较累计 EM 与 F1。'),
 P('累计值在少量问题时更易受题目顺序影响。曲线末端与主结果表一致，方法差值以全部题目的成对统计为准。'),
])
figures_3=page('同一方法的三划分累计 EM',[
 IMG('three_splits_em','图 6 每种方法的 Train／Dev／Test 累计 EM','四个子图分别对应 A、B、C、C＋，每个子图在同一坐标系叠加三种划分，以完成比例对齐横轴。'),
 P('每个子图固定一种方法，三条线分别来自训练、验证和测试划分。横轴的比例便于比较不同样本量下的累计过程，不代表相同题目难度或学习进度。最终值由各划分完整样本计算。'),
])
figures_4=page('同一方法的三划分累计 F1',[
 IMG('three_splits_f1','图 7 每种方法的 Train／Dev／Test 累计 F1','四个子图分别对应 A、B、C、C＋，每个子图在同一坐标系叠加三种划分的累计 token F1。'),
 P('F1 同时保留部分词项重叠信息。测试集 C＋的 F1 为 0.5064，仍有 56 个 EM 未命中问题取得部分词项匹配。短答案更贴近参考形式时可以提高匹配指标，具体事实支持情况需结合证据核查。'),
])
old_acc['title']='历史 Dev12／Dev24 消融诊断';old_acc['level']=2
old_acc['blocks'][0]['text']='历史表中 A、B、G 分别为原生 LLM、普通单语 RAG 和 v16 完整方法。C_BM25 为固定翻译后 BM25，D 为直接跨语 E5，D′ 添加密度校正，E 添加双语对比重排，F 为 D 加事实校验，G 为 E 加同一校验策略。全部条件在相同 12 道开发问题上评价。'
old_acc['blocks'][1]['rows'][2][0]='C_BM25 翻译 BM25'
old_acc['blocks'][2]['text']='普通单语 RAG 的 EM 为 16.67%，原生 LLM 和完整方法均为 8.33%。E 的 F1 为 0.3406，加校验后的 G 降为 0.2239。回答覆盖率从 11/12 降为 5/12。G 相对 B 没有新增词面正确题，并少保留 1 道原本词面正确题。这 12 题已用于开发，差异用于描述历史失败。'
old_acc['blocks'][3]['text']='F 与 D 的 EM/F1 相同，非拒答从 10/12 减少到 5/12。校验删除了部分未匹配参考的输出，也降低了覆盖率。B 有 1 条内容明确拒答、结构标志却为 false 的输出，表中的 12/12 采用标志口径，第 7 节按内容将其单列。'
old_acc['blocks'][5]['text']='较早 24 题只提供 E/G 配对结果，单独保留，不与 Dev12 合并。两批结果均显示 v16 校验过于保守，输出约定改善没有抵消拒答造成的得分损失。当前 C＋的改进归属于冻结短答流程，历史三模块完整方法在这些可比样本上仍没有准确率优势。'

# Section 7: retain all historical fact-review counts and limits once.
change(7,0,'历史 v16 的 A/B/G 共 36 条英文辅助回答在生成后由一个 Codex 核查。核查时可见原始英文问题、固定参考答案和原始参考段落，未采用盲评。核查以这批固定材料为依据，保持历史参考，不判断豪萨语表达。完整分类、参考摘录和理由保存在附件。','B5 枚举改为操作说明；F7 分号拆句；AD 保留必要范围')
change(7,4,'G 保留 5 个英文辅助回答，拒答 7/12。其 0/5 是这 5 个回答在固定参考下的冲突计数。不同方法保留的回答集合不同，英文辅助回答也可能与豪萨语输出不一致，因此该核查用于定位参考冲突，豪萨语事实性需独立评价。','S10 统一英文辅助回答；F7 分号拆句；AD 压缩重复免责')
change(7,6,'当前四方法没有独立事实判定器输出，H_auto 记为 null。自动 EM/F1 反映参考答案匹配程度，历史英文辅助核查保存 36 条回答的分类、证据摘录和理由。资料不足的回答保留为 U，拒答单列为 R。后续评价同时记录作答覆盖率与事实冲突，分析答案形式变化和事实改善的关系。','F7 分号拆句；AD 范围集中；事实更新 H_auto')

# Section 8: complete all eight EM gains plus representative four-way contrasts.
old_cases=copy.deepcopy(D['pages'][8]);old_cases['title']='历史英文辅助核查与失败案例';old_cases['level']=2
old_cases['blocks'][0]['text']='表 <<table:old_7>> 汇总历史 Dev12 英文辅助核查，ID 为 hau:dev 的末段。S/C/U/R 与第 7 节定义一致。豪萨语原文和完整证据保存在历史数据附件中。'
case_lookup={x['key']:x for x in EXP['cases']}
gains=[x for x in EXP['cases'] if x['split']=='test' and x['improvedVsC']]
typer={'number':'数量短答','year':'年份短答','person':'人名保护','organization':'机构名保护','location':'地点短答'}
gainrows=[[x['key'].split(':')[-1],x['answers']['C']['answer'],x['answers']['C_plus']['answer'],typer[x['answers']['C_plus']['renderingKind']]] for x in gains]
D['pages'][8]['blocks']=[
 P('C＋相对 C 的 8 个测试 EM 改善题见表 <<table:gains>>。各题参考答案都与表中 C＋输出匹配，C/C＋的证据集合相同。网页案例页可查看四方法原始答案与来源文档。'),
 T('gains','Test 上 C＋相对 C 的全部 EM 改善题',['ID','C 的豪萨语输出','C＋输出／参考','处理类型'],gainrows,[.40,3.30,1.80,1.30]),
 P('上述变化主要涉及短答案范围和专名形式。案例 26 的来源使用 over 30，参考答案仅为 30；案例 200 的来源说 29 countries across multiple continents，而豪萨语问题包含 Afirika。这些 EM 改善仍需检查数量限定和地域范围，不能自动归为新增事实正确题。'),
 P('案例 121 按包内的历史资料与固定参考 Paris Saint-Germain 评分。报告中的时效性个案均保留数据采集时的参考，不以当前世界知识改写标签。'),
]
def four_case(n,key,caption):
 c=case_lookup[f'hau:test:{n}'];rows=[]
 for m in ['A','B','C','C_plus']:
  a=c['answers'][m];rows.append([m.replace('C_plus','C＋'),a['answer'],f"{a['em']} / {a['f1']:.4f}"])
 return T(key,caption,['方法','保存的豪萨语输出','EM / F1'],rows,[.55,4.95,1.30])
case_page=page('四方法答案与来源证据对照',[
 P('Test18 的问题为 Jami’a nawa ce a Kanada?，固定机器译文为 How many universities are there in Canada?，参考为 97。'),
 four_case(18,'case18','Test18 四方法答案'),
 P('来源 List of universities in Canada 的保存段落写道：As of 2021[update], there are 97 universities in Canada。B 和 C 都输出了 97，但附带句子导致 EM 为 0，C＋提取为短答案后达到 EM=1。来源 ID 为 p_aa1c80b0e309a6a07bee。'),
 P('Test22 的问题为 Wanene annabin karshe a musulunci?，固定机器译文为 Who was the last prophet in Islam?，参考为 Muhammad。'),
 four_case(22,'case22','Test22 四方法答案'),
 P('来源 Last prophet 的保存段落包含 Muhammad is the last of the prophets sent by God。C 的英文初答已是 Muhammad，转为豪萨语后保存为 Muhammadu，C＋的名称保护保留 Muhammad。该变化反映固定参考的拼写匹配。来源 ID 为 p_6e39d63be8ed1fe0d6b3。'),
])
failure_page=page('未改善与匹配退步的案例',[
 P('Test145 询问 Google 搜索技术的发明者，参考为 Larry Page da Sergey Brin。来源 Google 的保存段落列出 Larry Page and Sergey Brin。四方法均返回这两个人名，但连接词和名称保护影响了豪萨语匹配。'),
 four_case(145,'case145','Test145 名称保护后的 F1 下降'),
 P('C＋在该题保留整段英文人名串，把豪萨语连接词也换成 and，F1 从 0.9091 降至 0.8000。后续可在保留专名的同时翻译连接词，并在训练组内验证规则对其他人名题的影响。'),
 P('Test289 的参考为 Akwai kalar masu kula da baya guda hudu，来源 Defender (association football) 写道 There are four types of defenders。C 输出整句时 F1 为 0.2963，C＋缩为 huɗu 后 F1 为 0。hudu 与 huɗu 的拼写及答案长度共同影响匹配，该个案需要独立的别名与事实核查。'),
 P('Test11 的固定问题译文把 ilorin 译为 psychology，C/C＋的前三篇没有标注来源。C＋仍沿用 Usmanu Danfodiyo University，EM 没有改善。后处理可以整理已有答案，但这类检索与问题翻译错误需要在前面的环节解决。'),
])

# Section 9: current scope and evidence-led next experiments.
D['pages'][9]['blocks']=[
 H('当前实验可以支持的结论'),
 P('同题 Test299 上，C＋达到 125/299 的 EM 命中与 0.5064 的 F1，比单语 RAG 多命中 36 题，比 C 多命中 8 题。当前改进集中在冻结流程的答案处理。历史小规模双语对比适配改善了固定候选排序，但 v16 完整校验在同批 Dev12／Dev24 上降低覆盖率，负结果保留。'),
 H('主要局限'),
 P('第一，Dev196 用于过检索选模，历史 Dev12 与 Dev24 都经历开发观察。Test299 已在阶段十六评估，本轮只补固定基线。后续新策略需要独立保留集确认。第二，历史正负样本来自源 QA 和合成扰动。有些未标文档其实相关，源正例也未必充分支持问题所问关系，弱标签可能误导校验头。'),
 P(BASE['pages'][9]['blocks'][4]['text']),
 P('第五，历史校验器、规则和修正提示作为整体变化，三种随机种子属于同一训练资料的概率集成。当前 C＋的短答整理与名称保护也尚未分别消融。第六，唯一 gold 文档的召回只衡量标注命中，尚未测量实际进入提示词的答案段落覆盖率。'),
 T('errors','Test 上 RAG 方法的 EM 未命中分解',['方法','来源未进 Top3','来源已进 Top3','未命中合计'],[[m.replace('C_plus','C＋'),str(summary[('test',m)]['retrievalMissEMMiss']),str(summary[('test',m)]['retrievedButEMMiss']),str(299-summary[('test',m)]['emCount'])] for m in ['B','C','C_plus']],[1.05,1.90,1.90,1.95]),
 P('C＋的 174 道 EM 未命中题中，134 题已检索到来源，40 题未检索到来源。另外按词面重叠划分，有 56 题 F1 大于 0 但 EM 为 0。来源命中与部分词项匹配是两种交叉统计，不能相加当作独立错误类别。'),
]
improvement_page=page('现有条件下的改进方向',[
 P('下一步先对照原始答案与双语输出，再结合标注文档和逐题核查理由定位问题。问题翻译、证据片段和答案形式按同一题 ID 关联，方法与阈值在训练集内部按来源组选择。'),
 T('next','下一轮最小实验与判断依据',['优先项','具体实验','固定条件与记录'],[
 ['证据片段利用','对比文档前缀与问题相关片段；按来源组交叉验证。','固定 Top3 与 1536 token 预算，记录答案段落覆盖、EM/F1 和生成成本。'],
 ['短答与名称保护消融','固定 C 初答，分别移除短答整理、名称保护，再比较完整 C＋。','保持翻译来源与评分规则一致，逐题统计改善和退步。'],
 ['翻译和事实性','按人名、数值、时间、否定、单位与关系核查；建立独立人工样本或事实判定器。','保存支持证据与不确定项，报告作答覆盖率和条件错误率。'],
 ['调用成本','在训练组内比较短答触发范围。','同步报告准确率、追加调用及端到端耗时；新策略用独立保留集确认。']],[1.05,2.60,3.15]),
 P('历史三模块方案的后续消融可固定检索结果，分别移除对比适配、学习校验、规则和修正，每次只改变一个因素。本次四方法测试补齐了基线证据，也为这些改动提供了明确对照。新的训练或规则实验仍需重新冻结方法并保留独立评价资料。'),
])
# Section 10: working paths for offline score verification and live UI.
D['pages'][10]['blocks']=[
 H('当前四方法离线复算'),
 P('在交付目录运行下面的 Python 标准库脚本，可从 2696 条逐题记录重算三划分的 EM/F1 与 Recall@3，核对 12 行汇总、同题顺序和 674 个累计位置，并检查 12 组已保存成对统计的点估计。默认按封存摘要核对区间。安装 NumPy 后加 --bootstrap，可按 20261219 种子重新计算 10000 次来源组重采样区间。完整原始汇总实现保存在源代码/阶段十八/build_delivery.py。'),
 CODE('rtk proxy python -B -X utf8 复现/reproduce_stage18.py'),
 P('使用 Python 3.9 或以上版本。未安装 RTK 时去掉命令开头的 rtk proxy。输出写入复现/阶段十八复算结果，使用 --output-dir 可指定其他目录。该步骤不调用模型，不需要模型权重或网络。'),
 H('历史 v16 离线复算'),
 P('历史入口读取固定开发数据，重新计算 144 条正常回答的原始与本地化词面指标、5 种方法的 980 条 Top20 排序和 36 条主比较输出。机器参考分类与理由作为保存输入，复算核对其对应关系和计数。'),
 CODE('rtk proxy python -B -X utf8 复现/reproduce.py'),
 H('网页展示与文件完整性'),
 P('实验五页面为 [四方法结果与曲线](http://127.0.0.1:8876/#/labs/lab05/comparison)，包含三划分对比、累计曲线、逐题案例、协议与改进方向。页面从冻结 experiment.json 读取数据，切换方法和划分不触发模型推理。启动方式见 [实验五运行说明](../仓库预览/artificial-intelligence-main/源码/运行说明/实验五补测与展示.md)。'),
 CODE('rtk proxy python -B -X utf8 核验/verify_package.py'),
 P('核验脚本按 package_manifest.json 检查交付文件 SHA-256。新增 A/B 预测封存时间为 2026-12-22T13:08:19.199937+08:00，预测摘要如下。'),
 CODE(EXP['audit']['newPredictionsSHA256']),
]
completion_page=page('题目要求与交付范围',[
 T('task','原题要求与当前交付状态',['题目要求','交付内容','状态'],[
 ['低资源 NLP 与 RAG 幻觉检测综述','第 1 节及参考文献','已整理'],
 ['双语共享语义空间','冻结 E5 与 rank 8 查询适配器','历史方案已训练'],
 ['正负文档对比式重排','文档 InfoNCE 与双语 InfoNCE','已实现并评价'],
 ['事实校验与提示修正','BCE 与对比间隔，最多一次修正','历史方案已运行'],
 ['原生 LLM 与单语 RAG 对照','Train178／Dev196／Test299 四方法','已补齐并复算'],
 ['训练、验证、测试图表','六组最终／累计评估图','已保存 PNG、SVG'],
 ['准确率与召回分析','第 5、6、8 节与逐题数据','已完成'],
 ['幻觉分析','历史 36 条英文辅助核查','当前豪萨语事实性待补'],
 ['可运行前端与案例','实验五五个展示模块','构建与浏览器验收通过'],
 ['局限与下一步实验','第 9 节','已列出最小实验'],
 ],[1.78,3.24,1.78]),
 P('交付包含报告与方法源码，固定结果数据配有离线复算入口。图表 PNG 与 SVG 保存在图表/四方法补测_20261222，逐题输出与网页数据保存在数据/四方法补测_20261222。表格数值可追溯至这些记录与冻结配置。'),
 P('源代码保留历史三个模块、本地导入依赖、配置和小型已训练参数，并附阶段十八的补测与汇总脚本。预训练 E5、NLLB、Gemma 权重和原始大型运行缓存不随包提供。完整重训或重新生成需要原工作区与模型环境，须使用新的输出目录。'),
 P('平台提交所需姓名、学号与小组关联由提交人填写。本次交付提供本地报告与展示页面，未执行平台提交。'),
])
# Reference entries stay intact; only experimental source indexing is updated.
D['pages'][11]['blocks'].insert(7,P('当前四方法结果：数据/四方法补测_20261222/summary.csv、paired.csv、scores.jsonl、curves.csv、experiment.json 与 audit.json。固定方案：同目录 PROTOCOL.md。来源文档：corpus.json，共 705 篇。'))


# Logical order is unchanged: ten sections plus references. Extra pages are subsections.
D['pages']=[D['pages'][0],D['pages'][1],D['pages'][2],D['pages'][3],D['pages'][4],settings,D['pages'][5],historical_retrieval_page,D['pages'][6],paired_page,figures_1,figures_2,figures_3,figures_4,old_acc,D['pages'][7],D['pages'][8],case_page,failure_page,old_cases,D['pages'][9],improvement_page,D['pages'][10],completion_page,D['pages'][11]]
# Literal copied questions and table newline escapes.
case_page['blocks'][0]['text']=f"Test18 的问题为 {case_lookup['hau:test:18']['question']}，固定机器译文为 {case_lookup['hau:test:18']['questionMt']}，参考为 97。"
for pg in D['pages']:
 for b in pg['blocks']:
  if b['kind']=='table':
   b['headers']=[h.replace('\\n','\n') for h in b['headers']]

numbers={};idx=0
for pg in D['pages']:
 for b in pg['blocks']:
  if b['kind']=='table':
   idx+=1;numbers[b['key']]=idx;b['caption']='表 '+str(idx)+' '+re.sub(r'^表 \d+\s*','',b['caption'])
for pg in D['pages']:
 for b in pg['blocks']:
  if 'text' in b:b['text']=re.sub(r'<<table:([^>]+)>>',lambda m:str(numbers[m.group(1)]),b['text'])

# Save a complete block ledger, including facts that moved into new sections.
ledger=[];current={b['origin']:b for pg in D['pages'] for b in pg['blocks'] if 'origin' in b}
for pi,pg in enumerate(BASE['pages']):
 for bi,b in enumerate(pg['blocks']):
  oid=f'{pi}:{bi}';after=current.get(oid)
  old=b.get('text',b.get('caption',''))
  if after is None:
   ledger.append({'origin':oid,'section':pg['title'],'before':b,'after':None,'rule':'事实更新：原段由同章节当前结果替换或迁入历史小节；完整修订以对照报告为准'})
  elif b!= {k:v for k,v in after.items() if k not in {'origin','originalLine','originalText','rule','key','alt'}}:
   ledger.append({'origin':oid,'section':pg['title'],'before':b,'after':after,'rule':after.get('rule','现阶段事实更新：图表编号、历史方法标识与结果范围')})
for pg in D['pages']:
 for bi,b in enumerate(pg['blocks']):
  if 'origin' not in b:ledger.append({'origin':None,'section':pg['title'],'before':None,'after':b,'rule':'现阶段事实更新：来自已封存阶段十八结果、协议或保存个案'})
(ROOT/'核验/report_content.json').write_text(json.dumps(D,ensure_ascii=False,indent=2),encoding='utf-8')
(REVIEW/'changes.json').write_text(json.dumps(ledger,ensure_ascii=False,indent=2),encoding='utf-8')
(REVIEW/'table_map.json').write_text(json.dumps(numbers,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'sections':len(D['pages']),'tables':idx,'ledgerEntries':len(ledger)},ensure_ascii=False))
