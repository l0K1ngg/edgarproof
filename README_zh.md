<div align="center">

# EdgarProof

**面向 SEC 10-K 财报的可审计 Agentic RAG：每一条结论都经过校验，并引用到原文的精确字符区间。**

![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![mypy strict](https://img.shields.io/badge/mypy-strict-informational)
![Status](https://img.shields.io/badge/status-pre--alpha-orange)

[English](README.md) | 简体中文

<img src="docs/assets/ask.gif" alt="edgarproof ask：先用 XBRL 数据回答数值题，再回答带区间引用的文本题" width="760">

<sub>在普通 CPU 上用本地 4B 模型真实运行，不需要 API Key：先给出 XBRL 精确数值，再给出带引用的文本答案。</sub>

<img src="docs/assets/search-demo.svg" alt="edgarproof search 的真实输出：两段 MSFT FY2025 Item 7 原文，附字符区间引用" width="760">

<sub>在已建索引上运行 <code>edgarproof search</code> 的真实输出：每条结果都标注公司、财年、Item 以及在原文中的字符区间。</sub>

</div>

> [!IMPORTANT]
> **当前状态：第 4 / 7 个里程碑（pre-alpha）。**
>
> **已完成并通过测试：**
> - 20 家公司共 60 份 10-K 的摄取，外加 8.6 万条精确的 XBRL 财务数据
> - 混合检索与**真实的消融实验**（126 题黄金评测集）
> - 带结论校验和人工审核的 LangGraph Agent
> - 支持 SSE 的 HTTP API、MCP Server 和 Docker 打包
>
> **尚未完成：**
> - Agent 目前只用**本地小模型**（CPU 上的 Qwen3-4B）做过端到端评测，见[生成评测](#生成评测本地小模型基线)；
>   还没有大模型的数据。单元测试使用脚本化的 FakeLLM。
> - GraphRAG 仍在[路线图](#路线图)中，代码里还没有实现。

## 为什么做 EdgarProof？

大多数 RAG Demo 能"回答问题"，却说不清**每句话出自哪里**，也拿不出**数据证明每个组件真的有用**。
EdgarProof 围绕四个原则构建：

1. **可审计。** 生成节点必须输出带证据编号的原子结论（claim）。校验节点逐条核对结论与所引原文，
   不被支持的结论会被删除或交给人工审核（LangGraph `interrupt()`）。每个引用都是指向本地保存的
   财报文本的字符区间，可以用程序自动核验。
2. **可评测。** 126 道题的黄金评测集（含 28 道数值题，标准值来自 XBRL），每道题都有逐字摘录的证据区间，
   配合基于字符区间的检索指标和可开关的组件。每个设计决策都有消融实验，负面结果也照实公布
   （Markdown 表格反而*拉低*了效果；重排序对数值题有帮助、对比较题有害，见下文）。
3. **数字精确，而不是"猜"出来的。** 规划器会把"2025 年营收是多少"这类问题路由到 XBRL 财务数据工具，
   直接返回公司申报的数值及其 accession 和原始文件链接；文字类问题则走按 Item 标注的混合检索。
4. **本地优先、可插拔。** 摄取、向量化、检索和向量库都能在笔记本 CPU 上运行，不需要任何 API Key。
   Agent 支持任意 OpenAI 兼容接口（OpenAI、DeepSeek、通义千问、vLLM、Ollama……）。可以通过 CLI、
   REST API 或任意 MCP 客户端使用。

## 和常见做法的区别

常见的“和 SEC 财报聊天”Demo 就是一个检索器加一段提示词。下表是我们对这类做法的概括，不针对任何具体项目。

| | 常见财报聊天 Demo | EdgarProof |
| --- | --- | --- |
| 引用 | 文档或页面级 | 指向本地保存财报的字符区间，可程序核验 |
| 编造或错误结论 | 提示词要求“只用上下文” | 逐条结论校验，不被支持的结论被删除或交给人工 |
| 数字 | 从文本片段里读（纯文本检索在我们的数值题上召回率为 0.46） | XBRL 数据工具，附 accession 和链接；本地小模型下 9/9 对 6/9 |
| “财报里没有”的问题 | 很少测试 | 12 道陷阱题；本地模型基线 8/8 正确拒答 |
| 各组件是否有效 | 没有证据 | 126 题黄金集，检索消融（含负面结果） |
| 是否要付费 API | 通常要 | 摄取、检索和 4B 本地模型都能在 CPU 上跑；也支持任意 OpenAI 兼容接口 |
| 使用方式 | Notebook 或单一界面 | CLI、REST + SSE、MCP、Docker |

## 检索消融实验（真实数据）

语料：60 份 10-K（20 家公司 × 3 年，13,482 个 chunk）。题目：[`eval/datasets/golden.jsonl`](eval/datasets/golden.jsonl)
中 114 道可回答题，共 149 个黄金证据区间，覆盖 Item 1、1A、7、8。实验设置、分题型结果和局限见 [`eval/results/`](eval/results/README.md)。

| 检索方式 | Recall@10（开放） | 证据全命中@10（开放） | MRR@10（开放） | Recall@10（过滤） | 数值命中@5（开放 / 过滤） | 每次查询 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 0.560 | 0.509 | 0.351 | 0.743 | 0.429 / 0.571 | 7 |
| 向量检索 (bge-small) | 0.582 | 0.535 | 0.362 | 0.735 | 0.357 / 0.536 | 22 |
| **混合检索 (RRF，默认)** | **0.705** | **0.649** | **0.442** | **0.806** | 0.607 / 0.821 | 20 |
| 混合 + MiniLM 重排序 | 0.715 | 0.667 | 0.464 | 0.833 | 0.750 / 0.964 | 577 |

- **在修改后的黄金集上重跑。** 上次运行之后黄金集有修改：同一份财报中重复出现的黄金引文现在算作备选项，部分片段区间扩展为完整句子，12 道题补上了财年。召回率因此上升（混合检索开放 Recall@10 0.648 → 0.705），并不是检索本身变了。下文 Markdown 表格和 Item 8 的对比是在之前的黄金集上测得的。
- **开放 vs 过滤。**"开放"指不加元数据过滤；"过滤"指用标准答案中的公司和财年过滤，相当于一个完美的规划器（召回 +10 个点）。
- **证据全命中**要求一道题的*所有*黄金证据都出现在前 10 条结果中。**数值命中**（28 道数值题）指前 k 条中有来自正确财报、且包含申报数值的 chunk。
- **融合有效。** 混合检索优于任一单路检索。
- **重排序的效果取决于题型。** 它提升了数值题（过滤时数值命中@5 0.82 → 0.96），却拉低了比较题
  （过滤时 Recall@10 0.62 → 0.55），且每次多花约 530 ms，所以默认关闭；数值类子查询改由 XBRL 工具回答。
- **数字是文本检索的弱项**（数值题开放 Recall@10 为 0.46），这正是引入财务数据工具的原因。
- **Markdown 表格反而更差。** 把 10-K 表格渲染成 Markdown 后，混合检索 Recall@10 从 0.677 降到 0.624（112 题配对比较），因此默认仍用扁平行文本。

## 生成评测：本地小模型（基线）

这是 Agent 首批端到端数据，来自 CPU 上运行的小型开源模型，**不代表前沿大模型的水平**。请把它当作大模型应当超过的下限，而不是 EdgarProof 的上限。

- **模型。** Qwen3-4B-Instruct-2507，Q4_K_M 量化 GGUF，由 `llama-server` 提供（OpenAI 兼容接口，`--parallel 1`，16k 上下文）。规划、综合、校验和评分用的是同一个模型。
- **硬件。** 8 vCPU Intel Xeon，15 GB 内存，无 GPU（8 个推理线程）。
- **样本。** 126 道黄金题中的 50 道，确定性分层抽样（每类至少 8 道）：单跳 17、多跳 8、对比 8、数值 9、无法回答 8。命令：`edgarproof eval generation --sample 40 --name generation_local`（要求 40 题，受“每类至少 8 题”影响实际为 50 题）。Agent 设置：混合检索，不重排序，关闭人工审核。
- **打分。** 数值题用与 XBRL 标准值的确定性比对；其他题由大模型评委打分，但对可回答的题拒答一律判错，对无法回答的题拒答判对。

| Question type | n | Correct | Abstained | Citation hit (text answers) | Claims supported | Mean latency (s) | LLM calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| single_hop | 17 | 11/17 (65%) | 6 | 6/9 | 27/30 | 115 | 4.2 |
| multi_hop | 8 | 4/8 (50%) | 4 | 3/3 | 13/14 | 144 | 4.1 |
| comparison | 8 | 2/8 (25%) | 6 | 2/2 | 7/7 | 176 | 4.1 |
| numeric | 9 | 9/9 (100%) | 0 | n/a | 9/9 | 24 | 4 |
| unanswerable | 8 | 8/8 (100%) | 8 | n/a | 0/0 | 174 | 4 |
| **all** | 50 | 34/50 (68%) | 24 | 0.79 | 56/60 | 122 | 4.1 |

总体：**68% 正确**（42 道可回答题上为 62%），无法回答的题**拒答正确 8/8**，但可回答的题里有 **16/42（38%）被错误拒答**。引用命中率 0.79（文本答案引用的区间与标准区间重叠；基于 XBRL 数据的答案不计入）。结论支持率 93%。每题耗时中位数 130 秒、p95 为 236 秒，平均 4.1 次 LLM 调用、约 9,055 个 token。本地模型，零费用。

**XBRL 数据工具消融**（同样 9 道数值题，开/关该工具）：

| 数值题 (n=9) | 正确 | 数值匹配 | 拒答 | 平均耗时（秒） | 平均 token |
| --- | ---: | ---: | ---: | ---: | ---: |
| 使用 XBRL 数据工具（默认） | 9/9 | 9/9 | 0 | 24 | 1,977 |
| 仅文本检索 (`--no-facts`) | 6/9 | 6/9 | 2 | 101 | 8,600 |

不用数据工具时，小模型有 2 道数值题拒答，1 道给出了错误数字（从文本里取错了研发费用）；使用后所有数值答案都与 XBRL 一致，耗时约为四分之一、token 约为五分之一。

怎么看这些数字：

- **优势在于保证。** 对无法回答的题，校验环节没有放过任何编造的答案；Agent 偏谨慎，凡是它作答的题都被评为正确。代价是 38% 的错误拒答率：4B 模型常常规划出较差的子查询，或在跨文档对比时无法通过校验（对比题仅 25% 正确）。
- **样本小。** 每类只有 8 到 17 题，单类比例的置信区间很宽。样本固定、可复现，但相差几题属于噪声。
- **自评偏宽松。** 评委就是这个 4B 模型，倾向宽松；只有数值题的得分独立于它。下一步显然是换更强的评委和更大的模型。
- **重新打分说明。** 这次评测的第一遍运行早于“对可回答的题拒答判错”这条规则，评委曾给 16 次拒答判了对。已用 `edgarproof eval rescore eval/results/generation_local.json` 对保存的输出离线重新打分（不调用 LLM），总体准确率由 90% 降至 68%；消融那一组运行时已采用修正后的规则。

原始输出：[`eval/results/generation_local.json`](eval/results/generation_local.json)、[`generation_local_nofacts_numeric.json`](eval/results/generation_local_nofacts_numeric.json)。

### v2 运行、人工复核与严格复评

在规划器和提示词修改之后，用同样的 50 道题又跑了一次（`generation_local_v2`）。本地 4B 评委给它打了 43/50（86%），高于之前的 34/50（68%）。**人工复核不同意这个数字，因此 86% 不作为标题数字。** 两次运行的每个答案都对照标准答案和财报原文逐题检查过（[逐题复核](eval/results/generation_local_v2_audit.jsonl)；复核由 AI 代理完成，不是人工）。

| 正确数（共 50 题） | v1 | v2 |
| --- | ---: | ---: |
| 原始评委（偏宽松） | 34 (68%) | 43 (86%) |
| 严格复评（严格评分标准 + 标准数字检查） | 33 (66%) | 38 (76%) |
| **人工复核（标题数字）** | **32 (64%)** | **40 (80%)** |

按题型的复核正确数（括号内为原始评委）：

| 题型 | n | v1 复核 | v2 复核 |
| --- | ---: | ---: | ---: |
| single_hop | 17 | 11 (11) | 15 (14) |
| multi_hop | 8 | 2 (4) | 5 (7) |
| comparison | 8 | 2 (2) | 3 (5) |
| numeric | 9 | 9 (9) | 9 (9) |
| unanswerable | 8 | 8 (8) | 8 (8) |
| **全部** | 50 | **32 (34)** | **40 (43)** |

42 道可回答题中，复核结果为 v1 24/42、v2 32/42。错误拒答从 16/42 降到 4/42；无法回答的题两次都是 8/8 正确拒答。引用命中率从 0.79 升到 0.90，结论支持率从 93% 降到 83%，平均耗时从 122 秒升到 157 秒。

**评委为什么偏高。** v2 中评委把 5 个不完整的答案判为正确，尽管它自己的理由写着缺少关键部分：m09（缺 NVIDIA 研发人员 27,100）、m11（缺 Google Cloud 收入增长 10.1B 美元）、c03（缺 FY2024 的 29,600）、c17（缺 NIKE 2025 年 5 月的 77,800）、n03（缺 Costco FY2025 的 1,878M 美元）。它又把两个给出了标准答案、只是额外补充了正确细节的答案判错：s32 和 r05（r05 属于边界情况：给出了 26%，还附带了 2024 年的 27%）。v1 中它放过了 m01（缺总部信息，被说成“隐含”）和 m13（写成 139,800，应为 138,100）。评委与复核一致的题数：v1 为 48/50，v2 为 43/50。

**更严格的评委。** 新的评分标准要求多部分问题的每一部分都要回答，并且指标、分部、公司和期间必须是题目所问的。另外有一项确定性检查：标准答案中的数字如果没有出现在答案里，就判 0（年份、日期中的“日”、百分比和括号里的备选数字不计；允许单位换算和四舍五入）。`edgarproof eval rejudge <results.json>` 可以在不重跑 Agent 的情况下对已保存的答案重新评分，旧分数保留在 `correct_original` 中。严格复评与复核一致的题数：v1 为 49/50，v2 为 48/50。它仍然漏掉 m01（缺失的是文字而不是数字），也仍然因为额外细节把 s32 和 r05 判错。

**退步。** v2 的 s17 答错了：它回答的是 Meta 整体经营亏损，而不是 Reality Labs 的亏损（v1 是对的）。v2 的规划只用了 XBRL 数据工具，而该工具只有公司整体数据。现在点名分部的问题会改走文本检索；这一点有测试覆盖，但还没有在新的生成评测中测量。（下文 v3 已测量：s17 正确。）

这些运行之后黄金集有修改（12 道题补上了财年，部分区间被扩展），因此与以后的运行比较之前需要重新跑一次生成评测。

### v3 运行：分部路由修复，已逐题复核

第三次用同样的 50 道题运行（`generation_local_v3`），使用的是修改后的黄金集，并包含分部路由修复（点名分部的问题不再走只有公司整体数据的 XBRL 工具）。50/50 题完成，0 个错误。每个答案都对照标准答案和财报原文逐题检查过（[逐题复核](eval/results/generation_local_v3_audit.jsonl)）；与 v1、v2 一样，**复核由 AI 代理完成，不是人工**。

| 正确数（共 50 题） | v1 | v2 | v3 |
| --- | ---: | ---: | ---: |
| 原始评委（偏宽松） | 34 (68%) | 43 (86%) | 41 (82%) |
| 严格复评（严格评分标准 + 标准数字检查） | 33 (66%) | 38 (76%) | 41 (82%) |
| **人工复核（标题数字）** | **32 (64%)** | **40 (80%)** | **42 (84%)** |

按题型的复核正确数（括号内为原始评委）：

| 题型 | n | v1 复核 | v2 复核 | v3 复核 |
| --- | ---: | ---: | ---: | ---: |
| single_hop | 17 | 11 (11) | 15 (14) | 15 (14) |
| multi_hop | 8 | 2 (4) | 5 (7) | 7 (7) |
| comparison | 8 | 2 (2) | 3 (5) | 3 (3) |
| numeric | 9 | 9 (9) | 9 (9) | 9 (9) |
| unanswerable | 8 | 8 (8) | 8 (8) | 8 (8) |
| **全部** | 50 | **32 (34)** | **40 (43)** | **42 (41)** |

42 道可回答题中，复核结果为 v1 24/42、v2 32/42、v3 34/42。错误拒答从 v2 的 4/42 降到 v3 的 2/42（c04、c16）；无法回答的题 8/8 正确拒答。引用命中率 0.96，结论支持率 87%。

**可比性。** 抽样的 50 题中有 7 题在 v2 之后于黄金集中被修改过（s21、s31、r05 的问题里补上了财年或所指年报；m02、m09、m13、c14、r05 的标准区间扩展为完整句子），因此 v3 与 v2 不能严格比较。这 7 题复核结果 v2 和 v3 都是 6/7（m09 由错变对，m13 由对变错）。其余 43 题为 v2 34/43、v3 36/43。

**v2 到 v3 的复核结论变化。** 由错变对：s17、m09、m10、m11。由对变错：s06、m13。s17 现在回答的是 Reality Labs 的经营亏损（比 2023 年增加 16.1 亿美元，即 10%），而不是 Meta 公司整体数据，答案正确。m09、m11 在 v2 中不完整，m10 在 v2 中拒答，v3 都答全了。s06 给出了 FY2025 和 FY2024 的 Microsoft Cloud 收入，但始终没有说出题目所问的增长幅度。m13 写成 139,800 名员工，而标准答案约为 138,100（取的是 J&J 人力资本表格中的“Employees”行，而不是全职当量行）。

**评委与复核。** 原始评委和严格复评都给 v3 打了 41/50，与复核一致的都是 47/50。两者都给 s06 判了对，而它的答案没有说出增长幅度；两者又都因为额外补充了正确细节而把 s23 和 s32 判错，与 v2 的情况相同。严格复评没有改变 v3 的任何分数。

**仍然薄弱：对比题（3/8）。** c03 没有给出任何一年的员工总数，c17 缺 2025 年 5 月的人数，c18 给的是美国和国际员工数而不是总数，c04 和 c16 拒答。

**更难的题集。** [`eval/datasets/golden_hard.jsonl`](eval/datasets/golden_hard.jsonl) 新增 28 道更难的题（12 道 multi-hop、13 道 comparison、3 道 unanswerable），由 AI 代理编写和核对。在此之前只在其上跑过 BM25 检索检查（Recall@10 开放检索 0.347，按标准过滤 0.427）。

本地模型在其上做了一次生成评测（`generation_local_hard`，28/28 题完成，0 个错误），并逐题对照标准答案和证据区间做了复核（[逐题复核](eval/results/generation_local_hard_audit.jsonl)）。**复核结果为 20/28（71%）**：multi-hop 7/12，comparison 10/13，unanswerable 3/3。本地评委给 18/28（64%），严格复评也是 18/28。**更难的题集和这次复核都由 AI 代理完成，不是人工。**

| 更难题集，答对题数（共 28） | multi_hop（12） | comparison（13） | unanswerable（3） | 合计 |
| --- | ---: | ---: | ---: | ---: |
| **复核（AI 代理，主数字）** | 7 | 10 | 3 | **20** |
| 本地评委 | 6 | 9 | 3 | 18 |
| 严格复评 | 6 | 9 | 3 | 18 |

评委与复核有 4 题不一致：评委给 hm03 判了对，但它只给出 Reality Labs 收入和总收入，没有说出占比；完整性检查因为答案没写出题目并未要求的标准答案数字，把 hm11、hm12、hc10 判错。主要失败类型：给出了计算所需的数字，却没有算出题目问的比率或变化（hm02、hm03、hc12）；多部分问题漏答其中一部分（hm04、hm08、hm10、hc04）；一次错误拒答（hc13）。

这次运行在 12 月 16 日 21:17 开始，早于 PEP/INTC 重新导入（21:22–21:47），而评测进程只在启动时加载一次索引，因此 hm09（INTC）、hc07 和 hu03（PEP）用的是这两家公司旧的 Item 标签。这三题复核都判为正确。重新导入之后只重新检查了 BM25 检索，Recall@10 仍为开放检索 0.347、按标准过滤 0.427。

### 演示

同一个本地模型录制（[asciicast](docs/assets/ask.cast)）：数值题由 XBRL 数据回答约 29 秒，文本题由检索到的原文区间回答约 73 秒。

<img src="docs/assets/ask.gif" alt="edgarproof ask：先回答一道数值题，再回答一道带区间引用的文本题" width="760">

## 快速开始（约 5 分钟）

```bash
git clone https://github.com/l0K1ngg/edgarproof && cd edgarproof
uv sync                                                        # 精简核心，Python 3.10+（加 --all-extras 安装 API、MCP、LanceDB）
export EDGARPROOF_SEC_USER_AGENT="<你的姓名> <你的邮箱>"   # SEC 要求提供真实联系方式，没有默认值

uv run edgarproof ingest AAPL --years 1      # 实测约 20 秒：3 次 SEC 请求 + 下载 65 MB 向量模型
uv run edgarproof search "What are Apple's main products?" -k 3
```

以上步骤都不需要大模型 Key。要使用 Agent，配置任意 OpenAI 兼容接口即可：

```bash
export EDGARPROOF_LLM_BASE_URL=https://api.deepseek.com/v1 EDGARPROOF_LLM_MODEL=deepseek-chat EDGARPROOF_LLM_API_KEY=sk-...
uv run edgarproof ask "How did Apple's net sales change, and why?"
# 有结论未通过校验时，运行会暂停等待人工审核（默认策略：on_failure）
uv run edgarproof resume <thread-id> --action approve        # 或 reject / edit --answer "..."
```

### 安装选项

| 安装方式 | 包含内容 | 干净虚拟环境大小 |
| --- | --- | ---: |
| `pip install edgarproof` | CLI、摄取、混合检索、财务数据、Agent、评测（JSON 向量库） | 368 MB |
| `pip install 'edgarproof[serve]'` | + FastAPI/SSE 服务和 MCP Server | |
| `pip install 'edgarproof[lancedb]'` | + 嵌入式 LanceDB 向量库 | |
| `pip install 'edgarproof[all]'` | 以上全部 | 778 MB |

核心依赖主要是 ONNX 向量化（fastembed、onnxruntime）和 llama-index-core，不含 torch；重排序复用同一运行时，无需额外安装。
（尚未发布到 PyPI；从源码安装可用 `uv sync --extra serve` 等。）

```bash
uv run edgarproof facts get AAPL revenue -y 2025   # 精确的 XBRL 数值 + accession + 原始文件链接
```

### 服务化

```bash
uv run edgarproof serve       # REST + SSE：http://127.0.0.1:8000（OpenAPI 文档在 /docs）
uv run edgarproof mcp         # stdio MCP Server，可接入 Claude Desktop、Cursor 等客户端
docker compose up -d       # 容器化运行同一套 API（见 docs/api.md）
```

摄取新财报后服务会自动热加载（通过索引 manifest 的 generation），无需重启；`/v1` 接口按客户端 IP 限流。
`GET /v1/facts` 和 MCP 工具 `financial_facts` 提供 XBRL 财务数据。

每个 `RunResult` 都带有 `stats`：总耗时、LLM 调用次数、输入和输出 token、可选的美元成本，以及每个
节点的耗时。Langfuse 追踪为可选功能，默认关闭。接口、MCP 工具和安全说明见 [docs/api.md](docs/api.md)。

### 复现评测

```bash
uv run edgarproof ingest --preset large20 --years 3          # 首次在 CPU 上约 30 分钟
uv run python eval/build_golden.py                        # 重新在原文中定位每条黄金证据
uv run edgarproof eval check-dataset
uv run edgarproof eval retrieval            # 以及 --filters
uv run edgarproof eval generation           # 需要 EDGARPROOF_LLM_*
```

## 架构

```mermaid
flowchart TD
  Q[问题] --> PL[plan：拆分子查询 + 提取过滤条件]
  PL -- Send x N --> RT[retrieve：每个子查询并行执行，工具为 text 或 facts]
  RT --> GR{grade：证据是否充分？}
  GR -- 否，仍有重试预算 --> RW[rewrite：改写查询] -- Send x N --> RT
  GR -- 否，预算用尽 --> AB[abstain：拒答]
  GR -- 是 --> SY[synthesize：生成带证据编号的原子结论]
  SY -- 无法回答 / 前提错误 --> AB
  SY --> VE[verify：逐条结论蕴含校验]
  VE -- 全部通过 --> FI[finalize：答案 + 引用 + 字符区间]
  VE -- 存在不被支持的结论 --> HR["human_review：interrupt()"]
  HR --> FI
```

- **LlamaIndex 负责数据面：** EDGAR 抓取、iXBRL 转文本、按 Item 切分、增量 IngestionPipeline、
  LanceDB 向量库与 BM25。
- **LangGraph 负责控制面：** 并行 `Send`、CRAG 式重试、`interrupt()` 人工审核、SQLite 检查点。
- 设计决策记录在 [ADR](docs/adr/) 中。

## 设计要点

- **以结论为单位，而不是段落。** 最终答案只由通过校验的结论组成。缺失或无效的引用直接判为不通过，不消耗 LLM 调用。
- **引用区间真实可查。** 黄金证据和 Agent 引用都指向 `data/filings/<accession>.txt`，构建评测集时任何一条摘录找不到都会报错。
- **拒答是一项能力。** 12 道陷阱题（语料外公司、未来年份、未披露信息、错误前提）专门测试 Agent 会不会瞎编。
- **检索内容视为不可信数据。** 检索到的原文用 `<evidence>` 标签隔离，并在每个提示词中声明其不可信。
  规划器给出的过滤条件只能经过转义、白名单的 SQL 构造器到达向量库。见 [SECURITY.md](SECURITY.md)。

## 已知局限

- **生成评测只有本地小模型的数据。** 基线是 CPU 上的 Qwen3-4B，抽样 50 题且自评；大模型数据和第二位评委仍待补充。
- **单人标注。** 文字题由单人标注，28 道数值题由脚本按模板生成（数值来自 XBRL，证据区间已核验），尚无标注一致性数据。
- **章节布局。** PEP 把报表放在 Item 7 内，INTC 使用交叉索引布局。解析器现已把两者的报表标为 Item 8，但在此之前建的索引需要重新运行 `edgarproof ingest PEP INTC --years 3 --no-facts`（增量，只处理这两家公司）才会更新。
- **财务数据为首次申报值。** 每个 XBRL 数值取自该财年自己的那份 10-K；后续年报若重述（如分部重新划分、会计政策变更），重述后的数字不会被使用，Agent 看到的证据文本里也会注明这一点。以链接的原始申报文件为准，并核对最新数字。
- **只解析 10-K 的 Item。** 暂不支持以附件 13 形式提交年报的银行。
- **单进程服务。** 限流在进程内实现；在反向代理后面只能看到代理 IP，多 worker 部署请在代理层限流。

## 路线图

- [x] **M1：摄取与混合检索。** EDGAR、Item 解析、增量索引、RRF、重排序、引用、CLI、CI
- [x] **M2：评测与 Agent 核心。** 60 份财报语料、78 题黄金评测集、检索消融，以及带 CRAG 重试、结论校验、人工审核和 SQLite 检查点的 LangGraph Agent
- [x] **M3：服务化与可运维。** LanceDB 向量库（索引打开快 42 倍）、FastAPI + SSE、MCP Server、成本和延迟统计、可选 Langfuse、Docker
- [x] **M4：数字与更难的评测。** XBRL 财务数据工具与规划器路由、126 题黄金评测集（Item 1A/7/8 与数值题）、表格渲染消融、F 页报表归入 Item 8、热加载、限流、精简核心 + 可选依赖
- [ ] **M4.5：生成端基线。** 用大小不同的模型跑 `edgarproof eval generation`（准确率、拒答、引用命中、成本、延迟），对比开启/关闭财务数据工具；优化规划器的过滤条件提取
- [ ] **M5：GraphRAG。** 用 `PropertyGraphIndex` 构建实体关系图，作为 Agent 工具，在多跳问题上与 LightRAG、GraphRAG 对比
- [ ] **M6：更大更难的评测集。** 第二位标注者、Item 7A 与跨年数值题、数值重述、提示词注入测试集
- [ ] **M7：完整消融报告与 v0.1 发布**

## 参与贡献

见 [CONTRIBUTING.md](CONTRIBUTING.md)。`make check` 会离线运行 ruff、`mypy --strict` 和 pytest。

## 数据与免责声明

财报数据按 [SEC 访问规范](https://www.sec.gov/os/accessing-edgar-data) 从 SEC EDGAR 获取，请在
`EDGARPROOF_SEC_USER_AGENT` 中填写真实联系方式。本项目仅用于研究，**不构成任何投资建议**。

## 许可证

[MIT](LICENSE)
