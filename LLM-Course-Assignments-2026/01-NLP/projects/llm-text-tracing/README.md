# 大模型生成文本检测与溯源系统

这是《大模型原理与技术》方向 01（NLP）的三人课程项目，选题表第 15 行登记题目为「大模型生成文本检测与溯源系统」。在网页里可以用中文询问标注案例、检测方法或实验结果，追问上一轮，并打开回答引用的原始资料。文本检测页可以对输入给出三分类预测，并为预测为纯机器生成的文本给出候选模型家族。[课程实验报告](REPORT.md)

## 实验结果

**首尾方案在两个测试集上都领先吗？** 在问答页输入“测试 A、B 和验证集的联合得分分别是多少？”，可以看到首尾检测配字符溯源在测试 A 子集领先字符基线 0.0184，在测试 B 子集落后 0.0312。展开表下的三条引用可以核对原始记录。差值用未舍入的分数计算。[结果与问答对照实验](REPORT.md#同时比较多个测试集)

![联合得分对比。表格分别列出测试 A、测试 B 和验证子集上的字符基线、首尾方案、差值及三条引用。](results/comparison_live.png)

试着问“样本 63、630 和 93 分别标注了哪个家族？”系统会给 63 和 93 分别附上 Google 和 Moonshot 的标注出处，并说明当前案例库未收录 630。在 **实验结果 → 多样本核对** 中可以切换 16 道题，查看两版回答和每个编号的引用。这个页面直接读取归档记录，安装基础依赖后就能打开。[多样本实验与评分方法](REPORT.md#一次核对多个样本)

![多样本核对页面。更新前只回答样本 63，更新后还标出未收录的 630 并列出 93 的家族和引用。](results/case_lists_demo.png)

| 实验问题 | 实际运行 | 发现 |
|---|---|---|
| 只问“那测试 A 呢？”，系统记得上一轮问的是哪个指标吗？ | 用同一模型回放 6 组自编对话，共 18 轮 | 答对轮数从 11 增至 18。缺少对应证据或提问背景的 6 轮中，正确拒答从 1 次增至 6 次。[跨测试集追问](REPORT.md#跨测试集追问) |
| 增加标注数据能改善家族溯源吗？ | 五档训练量、三个抽样种子，每次在同一批 19,760 篇上验证 | 训练量从 192 增至 3,072 篇，平均溯源 Macro-F1 从 0.2170 升至 0.4107。[学习曲线和逐档对照](REPORT.md#训练样本量与检测溯源) |
| 分数低的文本优先送审，能找到多少误判？ | 对测试 A、B 全部 27,350 篇评分，比较六种处理方式 | 以 0.70 为门槛，测试 B 有 7,308 篇送审，其中 3,852 篇原判错误。同样多篇随机送审，预期约含 2,796 篇错误。[完整对照和高分误判](REPORT.md#低置信度复核) |
| 长文找得到证据，缺证据时也能拒答吗？ | 两种材料长度、两个档案、四种证据条件，用两版检索分别重跑 | 证据在前、中、后时，两版均答对 12/12。移除目标后，正确拒答从 0/4 提高到 4/4。[同一批材料上的逐次对照](REPORT.md#长文证据的位置与缺失) |

![字符检测器在完整测试 A、B 上的覆盖率和准确率随复核门槛变化。右侧准确率只统计仍由模型自动判定的文本。](results/review_coverage.png)

在应用首页点 **查看实验结果与误判案例**，可以切换测试集和复核门槛，逐档查看三次训练结果。在 **长文证据定位** 中选择 **移除证据**，再切换两种检索方式，可以看到同一问题原先引用了哪句话，以及当前版本如何拒答。实验页读取随仓库提供的结果文件，安装基础依赖后即可打开。[原版误引截图](results/experiment_demo.png)

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## 用中文追问证据

在首页选择 **进入溯源证据问答**。先问「测试 A 的字符基线与首尾方案总分是多少？」，再问「那换成 B 呢？」。两次回答引用不同的实验资料。也可问「样本 63 在数据集里标成哪种写作？」，再追问「那它是哪个模型厂商的？」。页面会显示对应案例的编号、原文片段及资料链接。

也可以一次输入「对比样本 50、63 和 340 的写作方式」，再问「那第二个样本呢？」。列表按首次出现的顺序去重，未收录的编号保留原位置。命令行的多样本结果在 `cases` 数组中逐项给出 `id`、`citation`、`verified`、`missing` 和原文片段。单条回答的引用仍在顶层 `citation` 字段。

![先询问测试 A，再追问测试 B，网页给出各自的得分和原始证据链接](results/qa_demo.png)

索引包括 5,120 份依据公开训练标注自动整理的中文案例文档和 19 份项目证据卡。案例保留原文及语言，中文答案取自类别、家族或协作方式字段。31 个项目自编评测问题上，单轮检索答对 15 个，加入案例编号、多轮作用范围和证据校验后答对 26 个。两种方案共用同一 Qwen 因果语言模型。[问答方法与评估](REPORT.md#中文证据问答) · [逐题结果](results/qa_evaluation.json)

12 月 11 日复测时，之前 24 道自编题中剩下的两题都已答对。问“来源项和分类项各乘什么系数”会引用联合评分公式，问“默认的检测器用什么模型”会引用模型配置。另设的 12 道单轮题覆盖不同问法、容易混淆的实验结果和证据卡缺少的参数，正确回答或拒答从 7/12 增至 12/12。[评分公式与默认模型的检索实测](REPORT.md#评分公式与默认模型的检索) · [24 道题逐题记录](results/fact_challenge.json)

在 **实验结果 → 测试集对比 → 同时问多个子集** 中，选择任意一道题就能回看两版实答，无需下载模型。问答页支持同时查同一指标。命令行返回的 `splits` 数组按首次提及的顺序列出子集，每项有独立的 `scope`、`citation`、`verified` 和 `missing`。例如下面第一问只有测试 A 的证据卡能回答，测试 B 会单独提示证据不足。

建好索引后，可在项目根目录复跑 16 道对比题。将第二条命令的 `--project` 指向 [12 月 14 日版](https://github.com/PennyBurden/LLM-Course/tree/09021feac318e5dccf0f9d5e1e0e3ec73f0056ef/LLM-Course-Assignments-2026/01-NLP/projects/llm-text-tracing)的本地项目目录，另选输出文件，即可用同一题集和索引复测旧版。

```bash
python rag_qa.py ask "测试 A、B 的四段方案分别误报了多少篇协作文本？"
python research/evaluate_splits.py --project . --index runs/qa-index --model-dir models/Qwen2.5-0.5B --out runs/split-comparisons.json
```

要看连续切换测试集的效果，在 **实验结果 → 测试集对比 → 跨测试集追问** 里选一组对话和轮次。例如先问测试 B 漏检了几篇，再切到测试 A，最后回到 B。页面并排列出更新前后的实际回答和证据编号。下列命令使用本机下载的 Qwen 权重复跑这组对话。

```bash
python research/evaluate.py --project . --questions qa/split_followups.json --index runs/qa-index --model-dir models/Qwen2.5-0.5B --out runs/split-followups.json
```

复跑 12 道单轮题时，将上面命令的 `--questions` 换成 `qa/fact_attributes.json`，并将 `--out` 设为 `runs/fact-attributes.json`。两项实验共用已有索引。

多样本实验另需官方训练包核对公开标注。下列命令会回放 16 道题，并将索引内的 5,120 个编号两两配对检查检索顺序，结果写入 `runs/case-lists.json`。给 `--project` 指定 [12 月 11 日版本](https://github.com/PennyBurden/LLM-Course/tree/ab766c6f06b7fc1e621612b8858fd776b1989a70/LLM-Course-Assignments-2026/01-NLP/projects/llm-text-tracing)在本机的项目目录，可用同一题集和索引复测旧版。

```bash
python rag_qa.py ask "样本 63、630 和 93 分别标注了哪个家族？"
python research/evaluate_cases.py --project . --data data/dataset.zip --index runs/qa-index --out runs/case-lists.json
```

## 四段采样能多识别多少协作文本

从开头、两个中间位置和结尾各取最多 16 个 token，总共最多 64 个。先用四段的平均表示做检测，再用完全相同的文本和模型加入相邻段的差异。测试 A 的 264 篇人机协作文本中，两种方法分别找出 126 篇和 136 篇，同时误报从 61 篇增至 86 篇。首尾模型在同一批 768 篇上的联合得分最高，为 0.6890，网页默认选用它。[对照实验与误差分析](REPORT.md#四段采样与相邻差异) · [完整指标](results/segment_comparison.json)

在网页的 **检测模型** 中选择 **Qwen 四段均值 + 相邻差异**，粘贴文本后点击 **检测文本**。结果下方列出实际读取的原文位置、片段和相邻段的余弦距离。可以用这三个距离观察哪两段变化较大。

![四段检测演示，显示每个采样片段在原文中的字符位置以及三组相邻距离](results/segment_demo.png)

## 在这台电脑上演示

工作目录为本项目根目录。已训练的分类器位于 `runs/main/`，Qwen 权重位于 `models/Qwen2.5-0.5B/`。在本机终端启动后，打开终端显示的本地地址，输入文本并点击 **检测文本**。

```bash
.venv/bin/python -m streamlit run app.py
```

本机已经备好官方数据 `data/dataset.zip`、固定划分 `data/course-split/` 和官方测试答案 `data/test_labeled.zip`，可以离线重新训练和评分。

```bash
/opt/anaconda3/bin/python experiment.py --data data/course-split --out runs/local-repeat
/opt/anaconda3/bin/python heldout.py --run runs/local-repeat --input data/course-split --gold data/test_labeled.zip
```

![本地演示截图，显示输入文本、所选方法、检测结果及标准 JSON 输出](results/demo.png)

## 从干净环境复现

从个人课程 Fork 获取这一阶段的项目时，可只检出进展分支里的项目目录。

```bash
git clone --filter=blob:none --depth 1 --sparse --branch progress/text-tracing https://github.com/PennyBurden/LLM-Course.git
cd LLM-Course
git sparse-checkout set LLM-Course-Assignments-2026/01-NLP
cd LLM-Course-Assignments-2026/01-NLP/projects/llm-text-tracing
```

推荐 Python 3.11 至 3.13。本次实测版本见报告。先建立虚拟环境，再安装依赖。Windows 可在 PowerShell 运行 `.venv\Scripts\Activate.ps1` 激活环境。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-qwen.txt
```

下载赛题仓库中的 `dataset.zip` 和 `test_labeled.zip`，放入本地 `data/` 目录。程序可直接读取 ZIP。首次运行 Qwen 时，Transformers 会获取固定版本的官方权重。也可将已下载的同版模型放入 `models/Qwen2.5-0.5B/` 离线运行。[固定版本的赛题数据](https://github.com/ASCII-LAB/CCKS26-Task6-LLM-Generated-Text-Detect-Trace/tree/09833974f03ca83a52f43830f93913c9a5b26f20) · [Qwen 模型与版本](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987)

仅运行领域问答需要 `dataset.zip`、Qwen 权重和以下命令。索引默认写入 `runs/qa-index/`。要重建索引，可用 `--index` 指定新目录，启动网页时将 `TRACE_QA_INDEX` 指向它。

```bash
python rag_qa.py build --data data/dataset.zip
python rag_qa.py ask "样本 63 的生成模型家族是什么？"
python rag_eval.py
python -m qa.long_context
python -m streamlit run app.py
```

批量复核可将历次 `ask` 输出组成 JSON 数组传给 `--history`。传入 `--notes 文件.txt` 会把 UTF-8 材料全文送入模型，并按原文字符位置核对引用。问答评测和长上下文测试的默认输出分别为 `runs/qa-evaluation.json`、`runs/qa-long-context.json`。[固定问题与评判依据](qa/benchmark.json)

需要同时演示文本检测、家族预测和四段分析时，再运行下面的训练与评分步骤。

```bash
python experiment.py --data data/dataset.zip
python heldout.py --input data/dataset.zip --gold data/test_labeled.zip
python -m unittest discover -s tests -v
python -m streamlit run app.py
```

首次训练默认写入 `runs/main/`，包括分类器、逐条验证预测和指标。重复训练会生成带时间的目录，也可用 `--out` 指定一个新目录。评测其他轮次时用 `heldout.py --run 目录`。演示其他轮次时将环境变量 `TRACE_RUN_DIR` 设为该目录。Qwen 自动选择 CUDA、Apple MPS 或 CPU，也可用 `--device cpu` 指定设备。

生成四种基线模型后，在项目根目录执行以下命令即可复现四段实验。两个四段模型、逐条预测及 `summary.json` 写入 `runs/segments/`。网页会自动显示这两个新选项。再次训练时用 `--out` 指定新目录。

```bash
python segment_experiment.py --data data/dataset.zip --gold data/test_labeled.zip
python predict.py --model runs/segments/qwen-segment-change.joblib --text "这里填入待检测的文本。"
```

只跑字符基线时，安装 `requirements.txt` 并执行以下命令即可。已有旧课程固定划分的组员也可以把 `--data` 指向包含 `train.jsonl`、`dev.jsonl`、`dev_gold.jsonl` 的目录。

```bash
python experiment.py --data data/dataset.zip --baseline-only --out runs/baseline
```

报告图直接读取归档的 JSON 指标。安装 `matplotlib==3.10.0` 后，执行 `python results/plot_scores.py` 可重绘检测得分图和家族混淆矩阵，执行 `python results/plot_qa.py` 可重绘中文问答的检索召回曲线。

复跑训练样本量、人工复核和长文位置实验时，在项目根目录按下列顺序执行。第一条使用官方训练包，第二条使用已有字符模型及官方测试答案，第三条使用已建好的问答索引与 Qwen 权重。最后一条从归档数据重绘学习曲线和复核门槛图。

```bash
python learning_curve.py
python review_experiment.py
python -m qa.context_sweep
python -m results.plot_experiments
```

## 单条和批量推理

批量输入是 UTF-8 JSONL，每行包含整数 `id` 和字符串 `text`。同一批次的 ID 唯一。人类与协作预测的 `family` 为 `-1`。家族编号 0 至 7 依次对应 OpenAI、Alibaba、DeepSeek、ByteDance、Moonshot、Google、Anthropic 和 xAI。

```bash
python predict.py --model runs/main/qwen-detect-char-source.joblib --text "这里填入待检测的文本。"
python predict.py --model runs/main/qwen-detect-char-source.joblib --input input.jsonl --output runs/predictions.jsonl
```

## 三项任务完成记录

各项负责人与交接时要核对的内容见[报告首页的小组分工](REPORT.md#小组分工)。

| 工作 | 本地交付 | 结果记录 |
|---|---|---|
| 数据与证据 | 核对 126,150 条记录，在完整验证集分析八家族错判，并将 5,120 份训练案例和带出处的实验卡编入检索库 | [数据核验](results/data_and_families.json) · [证据索引](qa/index.py) |
| 检测与问答模型 | 对照首尾和四段表示，接入案例编号、多轮检索、Qwen 受约束生成和引用核验 | [四段实验](results/segment_comparison.json) · [问答实现](qa/engine.py) |
| 评估与演示 | 独立计数复核检测分数，按问答逐轮核对事实与引用，用真实浏览器复核追问、来源、拒答和清空对话 | [检测验收](results/reproduction.json) · [问答评估](results/qa_evaluation.json) · [问答实测](results/qa_demo.png) |

本机的复跑模型和两份逐条测试预测保存在 `runs/team-verified/`。下列命令可在项目根目录复核三项交付。模型与数据已就位时可以离线运行。

```bash
python audit_data.py --data data/dataset.zip --compare-split data/course-split --run runs/team-verified
python window_control.py --data data/course-split --run runs/team-verified
python verify_run.py --data data/course-split --reference runs/main --repeat runs/team-verified
```

在新电脑上复做验收时，先按上文生成 `runs/main`，再用 `experiment.py --out runs/team-verified` 独立训练第二次。用 `heldout.py --run runs/team-verified --out runs/team-verified/test_b.json` 配合同一套输入和答案生成独立测试记录。如果只有官方压缩包，三个复核脚本都支持 `--data data/dataset.zip`，数据核验命令可省略 `--compare-split`。

## 课程登记

选题表第 15 行已登记 **NLP · 大模型生成文本检测与溯源系统**。代码和带学号命名的报告位于个人课程 Fork 的 `LLM-Course-Assignments-2026/01-NLP/`，报告位于该方向的 `submissions/`。课程总说明还列有方向 Issue 报名、三人组队提前申请和向老师仓库提交 PR 的要求。[方向 01 要求](https://github.com/CAI-testbooks/LLM-Course/blob/main/LLM-Course-Assignments-2026/01-NLP/README.md) · [课程流程](https://github.com/CAI-testbooks/LLM-Course/blob/main/LLM-Course-Assignments-2026/README.md)
