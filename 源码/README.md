# 人工智能课程项目源码

第33组 · 软件工程5班
组长：梁镇贤；组员：陈宗波、温文辉、陈宇冲、刘亦达。

本目录包含实验一至实验五的代码、实验数据、网页和复算入口。实验五包含豪萨语 RAG 方法源码、四方法评估页面、封存预测与图表。实验四按课程指定题目研究图像小样本学习，和前三个股权实验共用网站入口，数据与评价范围独立。报告与演示材料不参与网站运行。

## 1. 启动网站

### Windows双击启动

1. 将整个 `源码` 文件夹放在可写的普通目录中。
2. 安装Python 3.11或以上版本，双击 `打开网站.cmd`。
3. 在首页选择实验一至实验五。
4. 使用结束后双击 `停止网站.cmd`。

启动器会检查Python及网页依赖；首次安装缺失依赖需要联网。再次打开时会核对运行服务的代码指纹；如果源码或网页构建已更新，会在原端口重新加载本项目服务，避免网页与API不匹配。`web/dist` 已包含构建后的网页，正常浏览不需要Node.js。网站使用项目专属进程和本机状态，案例编辑不会覆盖原始CSV。

### 命令行启动

在本目录打开PowerShell：

```powershell
python -m pip install -r 运行说明/网页依赖锁定.txt
python -B -X utf8 main.py web --port 8876
```

浏览器访问 `http://127.0.0.1:8876/#/home`。也可执行 `powershell -NoProfile -ExecutionPolicy Bypass -File .\start_web.ps1 -Port 8876`。

## 2. 五个实验入口

| 实验 | 网站入口 | 实现与功能 |
| --- | --- | --- |
| 实验一 | `#/labs/lab01` | `experiments/lab01`；知识表示比较、知识增强、规则推理与关系查询 |
| 实验二 | `#/labs/lab02` | `experiments/lab02`；确定性、不确定性、混合推理、算法优化和实测对比 |
| 实验三 | `#/labs/lab03` | `experiments/lab03`；多跳搜索、GA与路径学习、LLM辅助、对比分析及搜索树回放 |
| 实验四 | `#/labs/lab04` | `experiments/lab04`；小样本图像分类、模型说明、性能评估 |
| 实验五 | `#/labs/lab05/comparison` | `web/src/lab-five`；四方法对比、评估曲线、逐题案例、实验口径与提升空间 |

五个实验共用 `backend` 和 `web`。实验四的 `GET /api/labs/lab04/product/catalog` 只返回模型、协议和消融配置，不带成绩；`POST /api/labs/lab04/product/preview` 按 `shots` 和 `seed` 返回每类一张实际参考图，不运行分类；`POST /api/labs/lab04/product/run` 运行内置图片，`POST /api/labs/lab04/product/upload` 运行上传图片。页面只把实际运行的逐张预测作为成绩；内部审计与研究归档仍保留。

网页默认使用 ResNet12＋局部匹配、5-shot、任务编号 `20261124`。分类列表有 13 种 256 维方案，包含用于校准消融的完整特征校准参照。先在“图像分类”运行选中方案，再到“模型对比”查看相同图片的表现和 11 项配对消融。自定义任务需提供 5 个类别的参考图（每类 1 或 5 张），可上传 1–75 张查询图。真实类别可选，只有已标注部分计分。普通上传默认不作查询均衡。选择“完整特征校准”还可查看本次参考和查询特征的均值距离、方差差异以及分类前后的原型位移；这些距离不是准确率。

## 3. 目录结构

```text
源码/
├─ main.py                 # 网站与实验命令入口
├─ backend/                # API、输入校验、隔离任务和网页服务
├─ core/                   # 图谱、逻辑、规则及证据公共模块
├─ experiments/
│  ├─ lab01/
│  ├─ lab02/
│  ├─ lab03/
│  ├─ lab04/
│  └─ lab05/                # 豪萨语RAG源码、数据、报告图表与离线复算
├─ web/src/                # 前端源码
├─ web/dist/               # 已构建网页
├─ web/public/lab05/       # 四方法封存结果、曲线和来源文档
├─ data/                   # 原始输入与固定配置
├─ outputs/lab01/          # 实验一结果
├─ outputs/lab02/          # 实验二结果
├─ outputs/lab03/          # 实验三结果与核验归档
├─ outputs/lab04/          # 实验四轻量权重、演示池和真实评测结果
├─ 资料/实验三/            # 报告图表、逐步轨迹和原始记录
├─ 资料/可选拓展/          # 等式证明与三积木规划样例
├─ tests/                  # 自动化测试
├─ scripts/                # 初始化、运行及辅助工具
├─ 运行说明/               # 环境与复现说明
├─ 核查提交文件.py         # 文件完整性核验
└─ 文件校验清单.json       # 文件大小与SHA-256
```

## 4. 实验与结果复核

基础命令：

```powershell
python -B -X utf8 main.py lab01
python -B -X utf8 main.py lab02 demo
python -B -X utf8 main.py lab03 demo --method bfs
python -B -X utf8 main.py lab03 demo --method hybrid
python -B -X utf8 main.py lab04 results
python -B -X utf8 main.py lab04 verify
python -B -X utf8 main.py lab04 demo --method calibrated --shots 1
```

文件及结果核验：

```powershell
python -B -X utf8 核查提交文件.py
python -B -X utf8 资料/可选拓展/verify_examples.py
python -B -X utf8 -m unittest discover -s tests -t . -v
python -B -X utf8 -m experiments.lab03.verification
```

文件核验与给定拓展样例不训练模型。完整测试和实验三证据复核需要计算依赖，安装方式见 `运行说明/环境与复现.md`；验证过程不下载大模型权重、不调用收费API。结果与运行环境摘要见 `运行说明/验证结果.json`。

## 5. LLM与实验边界

网站可回放我们保存的Qwen真实评分和隐藏表示分类结果。回放不等于现场重新调用LLM，不需要密钥、模型权重、PyTorch或Transformers；相关计算依赖只用于完整证据复核、重训练或真实本地推断。

数据包含教学合成图和虚构示例。搜索排序、路径有效性和证据合法性分别检查，预算耗尽不等于图中无解；LLM评分和解释不能替代独立证据核验。

`outputs/lab03` 中的基线ZIP用于对照证据核验，保留对应源码与结果指纹。它们是实验输入，不是额外的源码提交目录。

修改源码或重新生成结果后，文件校验清单不再代表修改后的版本。运行时产生的 `.venv`、`.state`、`outputs/runtime` 和缓存属于本机状态，不属于清单中的交付原件。

## 实验四推理环境

本地网站使用已发布权重和样例，运行内置任务或上传图片都不需要下载完整训练集。Python 环境需要 PyTorch、NumPy、Pillow 和 SciPy。在同一 Python 环境中执行：

```powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r experiments/lab04/requirements.txt scipy
```

在 `源码` 中双击 `打开网站.cmd` 或执行 `powershell -NoProfile -ExecutionPolicy Bypass -File .\start_web.ps1 -Entry lab04`。网站起始状态不显示成绩，默认演示可选用任务 `20261124`；更换图片后分数与排名可能改变。普通上传支持单张查询；仅在确认查询图片按类等量采集时启用“查询均衡”。课程实测端侧平台为 Windows CPU，未对手机或 NPU 作性能承诺。

[网站演示、Word 和 PPT](../deliverables/README.md#实验四) · [模型与训练复现](experiments/lab04/README.md) · [同骨干校准消融研究](experiments/lab04/UNIFIED256.md)。原始训练日志和批量评测记录仍可用于研究复核，不是网站打开时应显示的成绩。

## 实验五评估展示

[启动、数据文件与验收说明](运行说明/实验五补测与展示.md)。页面默认展示四方法的 Test299，另可切换 Train178 和 Dev196。四方法在各划分使用相同题目及顺序。曲线支持同一划分四方法比较，以及同一方法的训练、验证、测试比较。

展示数据已经包含在 `web/public/lab05` 和 `web/dist/lab05`，正常浏览不需要运行 Ollama、E5 或 NLLB。[experiments/lab05](experiments/lab05/README.md)保存课程实验包，包含方法源码、冻结预测、评分、图表和离线复算脚本。运行以下命令核对逐题结果与交付文件：

```powershell
python -B -X utf8 experiments/lab05/复现/reproduce_stage18.py
python -B -X utf8 experiments/lab05/核验/verify_package.py
```

[正式报告、PPT 与两段视频](../deliverables/README.md#实验五) · [讲稿、字幕与制作源](../制作资料/实验五/README.md)。
