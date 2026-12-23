# 人工智能课程项目：实验五低资源语言 RAG

本仓库完整保留人工智能课程实验一至实验五的源码、数据、报告和演示材料。部署入口聚焦实验五，展示豪萨语问答任务中四种方法在相同数据划分上的评估结果，并提供评估曲线、逐题案例、实验方案和改进方向。

## 实验五完成情况

实验五围绕低资源豪萨语问答，完成原生 LLM、豪萨语单语 RAG、翻译后英文检索 RAG，以及加入短答整理与名称保护的 RAG 四种方法对比。四种方法使用相同的 Train、Dev、Test 题目顺序和评分口径。当前 Test299 结果中，四种方法的 EM 分别为 12.04%、29.77%、39.13% 和 41.81%；C＋方法比 C 方法多命中 8 题，F1 从 0.4855 提升到 0.5064。实验包包含正式报告、方法源码、冻结预测、逐题评分、图表和离线复算程序。

部署后可从实验五页面查看四方法对比、评估曲线、逐题案例、实验方案和后续提升方向。首页入口为 `#/labs/lab05/comparison`。实验五页面读取仓库内已保存的数据，不需要模型权重、密钥或在线推理服务。

### 部署到静态托管平台

以 Vercel 为例，将本仓库连接到平台，并使用以下项目设置：

| 设置 | 值 |
| --- | --- |
| Root Directory | `源码/web` |
| Build Command | `npm run build` |
| Output Directory | `dist` |
| Install Command | `npm ci` |

部署完成后打开网站首页，再选择实验五；也可直接访问 `/#/labs/lab05/comparison`。实验五及其数据位于 `源码/web` 工程内。其他实验的交互功能依赖 Python 本地 API 服务，完整本地启动方式见[源码运行说明](源码/README.md)。

本地预览前端：

```powershell
cd 源码/web
npm ci
npm run build
npm run preview
```

## 实验一至四

课程项目其余实验继续保留在本仓库，实验内容如下：

| 实验 | 内容 | 入口 |
| --- | --- | --- |
| 实验一 | 知识图谱、产生式规则、框架表示、知识增强与关系查询 | [`源码/experiments/lab01`](源码/experiments/lab01/) |
| 实验二 | 确定性与不确定性推理、归结、Bayes、模糊推理及混合复核 | [`源码/experiments/lab02`](源码/experiments/lab02/) |
| 实验三 | BFS、A*、MCTS、遗传算法、路径价值学习和 LLM 辅助搜索 | [`源码/experiments/lab03`](源码/experiments/lab03/) |
| 实验四 | mini-ImageNet 小样本图像分类与特征校准 | [`源码/experiments/lab04`](源码/experiments/lab04/) |

报告、PPT、视频和各实验的提交材料索引见[交付材料目录](deliverables/README.md)。完整网站启动与各实验复现说明见[源码 README](源码/README.md)。

## 实验五资料

- [实验五正式报告、PPT、PDF 和演示视频](deliverables/README.md#实验五)
- [实验五源码、结果数据及离线复算说明](源码/experiments/lab05/README.md)
- [前端展示与数据说明](源码/运行说明/实验五补测与展示.md)
- [讲稿、字幕与制作源](制作资料/实验五/README.md)

## 项目结构

```text
artificial-intelligence-lab5-deploy/
├─ 源码/                 # 五个实验的程序、数据、前端和复现工具
├─ deliverables/         # 实验一至五报告及演示交付物
├─ 制作资料/             # PPT、图表和演示视频制作资料
├─ README.md             # 实验五优先的项目与部署说明
└─ 打开网站.cmd          # Windows 本地统一入口
```
