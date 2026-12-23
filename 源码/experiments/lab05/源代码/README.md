# 方法源码阅读入口

scripts、configs 和 results 目录从已冻结 v16 工作区逐字节复制。来源与 SHA256 见“核验/copied_source_manifest.json”。为保留原实现，源码中的实验目录约定未修改。

|模块|主要文件|内容|
|---|---|---|
|双语共享编码与对比重排|[scripts/reranker_aligned_v5.py](scripts/reranker_aligned_v5.py)|冻结 E5 表示、rank 8 残差、正负文档与双语对比目标|
|事实支持模型|[scripts/support_repair_v16.py](scripts/support_repair_v16.py)|支持特征、三种子支持头、BCE 和间隔损失|
|事实校验与有界反馈|[scripts/verification_v16.py](scripts/verification_v16.py)|规则、支持概率、失败原因及修正检查|
|问答与修正调用|[scripts/qa_v15.py](scripts/qa_v15.py)|按配置建立输入、生成与一次修正；v16 复用此流程|
|检索与单语基线|[scripts/retrieval_v15.py](scripts/retrieval_v15.py)|对照检索条件与固定知识库|
|词面评价|[scripts/evaluate_v16.py](scripts/evaluate_v16.py)|正常输出、答案形式与批次的自动指标|
|语言处理|[scripts/translation_v15.py](scripts/translation_v15.py)、[scripts/localize_v16.py](scripts/localize_v16.py)|冻结机器翻译与统一答案本地化|
|发布配置|[configs/development_release_v16.json](configs/development_release_v16.json)|模型身份、文件关联、固定流程与分组|
|小型参数|results 目录|重排器参数与三种子支持参数|

本目录适合审阅实现，不能仅依靠本包重新训练大模型或重建全量缓存。离线复算报告表格使用上级目录的“复现/reproduce.py”，该入口只用 Python 标准库。

复建训练/生成环境另需原实验语料、模型权重和缓存；外部包涉及 torch、transformers、numpy、safetensors、ctranslate2 等，历史模型版本由所附锁文件记录。本包不自动下载安装任何模型，也不覆盖原发布目录。


## 当前阶段十八补测

阶段十八目录保留五个原始脚本及冻结、封存记录：

|文件|用途|
|---|---|
|baseline_protocol.py|冻结基线与请求协议|
|run_supplement.py|A/B 缺失划分补测与封存|
|runtime_support.py|运行支持、摘要及逐行记录|
|frozen_eval.py|固定拒答、归一化与词面评分|
|build_delivery.py|全量汇总、组 bootstrap 和图表导出|

这些原始脚本依赖原工作区的目录结构，build_delivery.py 还会向原网页目录导出数据。它们作为源码审阅材料保存，不是本交付包的直接运行入口。

便携复算入口为上级“复现/reproduce_stage18.py”。默认使用标准库；添加 --bootstrap 时使用 NumPy。该入口核对三划分的 2696 条评分、674 个累计位置、12 行汇总与 12 组成对统计，不执行生成。

“数据/阶段十八封存”额外保存 956 条新增原始预测和封存摘要。该目录及本目录的固定输入校验记录见“核验/input_manifest_stage18.json”。
