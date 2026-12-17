<div align="center">

# EdgarProof

**面向 SEC 10-K 年报的可审计 Agentic RAG —— 每条结论都经过校验，并引用到原文精确的字符区间。**

对 10-K 年报提问，系统将回答拆成原子结论并逐条核对原文，数字直接取自申报方的 XBRL 财务数据；如果财报里没有依据，就明确拒答。摄取与检索完全在本地 CPU 运行；Agent 兼容任意 OpenAI 协议的大模型（含本地模型）。

[![CI](https://github.com/l0K1ngg/edgarproof/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/l0K1ngg/edgarproof/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/l0K1ngg/edgarproof)](https://github.com/l0K1ngg/edgarproof/releases)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![mypy strict](https://img.shields.io/badge/mypy-strict-informational)

[English](README.md) · **简体中文**

[快速开始](#快速开始) · [架构](#架构) · [评测结果](#评测结果) · [API 与 MCP](#服务化restsse-与-mcp) · [路线图](#路线图)

<br>

<img src="docs/demo.gif" alt="edgarproof ask 演示：先给出带字符区间引用的文本回答，再对前提错误的问题拒答" width="780">

<sub>本地 4B 模型在 CPU 上实际运行录制（回放已加速）：先给出带精确字符区间引用的回答，再对前提错误的问题明确拒答。</sub>

</div>

<br>

> [!NOTE]
> **v0.1.0 核心基线（本地 Qwen3-4B Q4_K_M，纯 CPU）：**
> - **50 题主样本（v7）：** 逐题审核 **45/50（90%）** *（本地评委 44/50，严格复评 44/50）*
> - **28 题难题集（hard_v4）：** 逐题审核 **23/28（82%）** *（本地评委 21/28，严格复评 21/28）*
> - **诚实说明：** 所有逐题审核均由 AI Agent 完成（非人工），28 题难题集也由 AI Agent 编写；尚未测量前沿大模型分数，单元测试使用预设回复的假模型。GraphRAG 在[路线图](#路线图)中，尚未写进代码。详见[评测结果](#评测结果)。

---

## 为什么做 EdgarProof？

多数 RAG 演示能给出回答，但很少能说清**每一句话具体来自原文哪里**，或者**用消融数据证明**每个组件到底有没有用。EdgarProof 围绕四条原则构建：

1. **天生可审计。** 合成节点必须输出带证据编号的原子结论；校验节点逐条核对引用段落，不支持的结论会被删除，或通过 LangGraph `interrupt()` 暂停等待人工审核。每条引用都精确到保存的财报原文字符区间，可由程序机械核验。
2. **可评测、不藏负面结果。** 附带 126 题黄金评测集与原文逐字标注（含 28 道 XBRL 数值题）、基于字符区间的检索指标，以及每个组件的独立开关。实测负面结果同样公开（Markdown 表格渲染*反而降分*；重排提升数值题但拉低比较题）。
3. **数字靠 XBRL，不靠文本猜。** “2025 年营收是多少？”这类问题由规划器路由到 XBRL 财务数据工具，直接读取申报方的 SEC `companyfacts`，连同申报号和原文链接一并返回；文字问题则走带 Item 标签的混合检索。
4. **本地优先、模型可插拔。** 摄取、向量化、混合检索与向量库均可在笔记本 CPU 上离线运行，无需 API Key。Agent 支持任意 OpenAI 兼容接口（OpenAI、DeepSeek、Qwen、vLLM、Ollama、`llama-server`），提供 CLI、REST + SSE 与 MCP 三种入口。

## 和常见做法的区别

真实回答样例（含失败案例）见 [docs/examples.md](docs/examples.md)。下表对比的是“单检索器 + 单提示词”的常见财报问答 Demo 模式，不针对任何具体项目。

| 维度 | 常见财报问答 Demo | EdgarProof |
| --- | --- | --- |
| **引用粒度** | 文档级或页级 | 保存原文中的精确字符区间，可由程序机械核对 |
| **幻觉与无依据结论** | 仅靠提示词写“只使用上下文” | 结论级校验器自动丢弃无依据结论，或暂停等待人工审核 |
| **财务数字** | 从文本分块里猜 *(纯文本数值召回率 0.46)* | XBRL 财务数据工具（附申报号与链接）*(本地 4B 实测 9/9 vs 6/9)* |
| **不可回答 / 陷阱题** | 很少评测 | 12 道陷阱题；本地模型基线 8/8 正确拒答 |
| **组件有效性证据** | 无 | 126 题黄金评测集 + 检索/财务工具消融（含负面结果） |
| **运行门槛** | 通常需要付费 API | 摄取、检索及 4B 本地模型均可在 CPU 运行；兼容任意 OpenAI 协议接口 |
| **使用方式** | Notebook 或单一界面 | CLI、FastAPI + SSE、MCP Server、Docker |

---

## 快速开始

### 1. 本地摄取与检索（无需大模型 API Key）

```bash
git clone https://github.com/l0K1ngg/edgarproof && cd edgarproof
uv sync                                                       # 精简核心，Python 3.10+（加 --all-extras 装齐 API、MCP、LanceDB）
export EDGARPROOF_SEC_USER_AGENT="<你的姓名> <你的邮箱>"       # SEC EDGAR 强制要求，无默认值

uv run edgarproof ingest AAPL --years 1                       # 约 20 秒：3 次 SEC 请求 + 65 MB 本地向量模型
uv run edgarproof search "What are Apple's main products?" -k 3
uv run edgarproof facts get AAPL revenue -y 2025              # 精确 XBRL 数值 + 申报号 + 原文链接
```

### 2. 向 Agent 提问（任意 OpenAI 兼容接口）

```bash
export EDGARPROOF_LLM_BASE_URL=https://api.deepseek.com/v1
export EDGARPROOF_LLM_MODEL=deepseek-chat
export EDGARPROOF_LLM_API_KEY=sk-...

uv run edgarproof ask "How did Apple's net sales change, and why?"
# 有结论未通过校验时，运行会暂停等待人工审核（默认策略：on_failure）
uv run edgarproof resume <thread-id> --action approve         # 也支持 reject / edit --answer "..."
```

<details>
<summary><strong>安装选项与虚拟环境体积</strong></summary>

| 安装方式 | 包含内容 | 干净虚拟环境体积 |
| --- | --- | ---: |
| `pip install edgarproof` | CLI、摄取、混合检索、XBRL 财务数据、Agent、评测（JSON 向量库） | 368 MB |
| `pip install 'edgarproof[serve]'` | + FastAPI/SSE 服务与 MCP Server | |
| `pip install 'edgarproof[lancedb]'` | + 嵌入式 LanceDB 向量库（索引打开快 42 倍） | |
| `pip install 'edgarproof[all]'` | 以上全部 | 778 MB |

核心体积主要来自 ONNX 向量化栈（`fastembed`、`onnxruntime`）与 `llama-index-core`，不含 `torch`。重排复用同一套 `fastembed` 运行时，无需额外依赖。*（尚未发布到 PyPI，克隆仓库后请使用 `uv sync --extra serve` 等命令。）*

</details>

<details>
<summary><strong>复现完整 60 份财报语料与评测</strong></summary>

```bash
uv run edgarproof ingest --preset large20 --years 3          # 首次在 CPU 上约 30 分钟
uv run python eval/build_golden.py                           # 重新定位每条黄金引用区间
uv run edgarproof eval check-dataset
uv run edgarproof eval retrieval                             # 加 --filters 测带过滤条件
EDGARPROOF_TABLE_MODE=markdown EDGARPROOF_DATA_DIR=data_md uv run edgarproof ingest --preset large20 --years 3 --no-facts  # 表格消融
uv run edgarproof eval generation                            # 需要配置 EDGARPROOF_LLM_*
```

</details>

---

## 架构

```mermaid
flowchart TD
  Q[问题] --> PL[plan: 拆分子查询与过滤条件]
  PL -- Send x N --> RT[retrieve: 文本检索或财务数据工具]
  RT --> GR{grade: 证据是否充足?}
  GR -- 否，还有预算 --> RW[rewrite: 改写查询] -- Send x N --> RT
  GR -- 否，预算用完 --> AB[abstain: 拒答]
  GR -- 是 --> SY[synthesize: 输出带证据编号的原子结论]
  SY -- 无法回答 / 前提错误 --> AB
  SY --> VE[verify: 逐条校验结论是否被证据支持]
  VE -- 全部支持 --> FI[finalize: 输出答案、引用与原文区间]
  VE -- 存在不支持的结论 --> HR["human_review: interrupt()"]
  HR --> FI
  subgraph DP [数据平面: LlamaIndex]
    I[EDGAR -> iXBRL 文本 -> Item 切分 -> IngestionPipeline] --> V[(LanceDB 向量库)]
    I --> B[(BM25)]
    X[EDGAR companyfacts XBRL] --> F[(facts SQLite)]
  end
  RT -.-> V
  RT -.-> B
  RT -.-> F
  CLI[CLI] --> Q
  API[FastAPI + SSE] --> Q
  MCP[MCP Server] --> Q
```

架构决策记录见 ADR：[LangGraph 负责控制流，LlamaIndex 负责数据平面](docs/adr/0001-langgraph-control-llamaindex-data.md) 与 [嵌入式 LanceDB 向量库选型](docs/adr/0002-vector-store.md)。

<details>
<summary><strong>代码目录结构（<code>src/edgarproof/</code>）</strong></summary>

```text
src/edgarproof/
├─ config.py, corpus.py   # 配置项（EDGARPROOF_* 环境变量）与语料预设
├─ facts.py               # XBRL companyfacts -> SQLite、指标别名与来源溯源
├─ models.py              # OpenAI 兼容模型、预设回复 FakeLLM、本地/哈希向量模型
├─ ingestion/             # edgar.py（合规客户端）、html.py、sections.py、pipeline.py
├─ indexing/              # store.py（文档库 + BM25 + 清单）、vectors.py、lance.py（LanceDB / 简易库）
├─ retrieval/             # 混合检索（RRF）、元数据过滤、重排
├─ agent/                 # LangGraph 状态机、类型化状态与 RunResult、提示词、结构化输出
├─ api/                   # FastAPI（SSE）、MCP Server、热加载持有器、限流器
├─ eval/                  # 黄金评测集、区间指标、检索与生成评测框架
├─ observability.py       # 可选 Langfuse 钩子
└─ cli.py                 # ingest, search, ask, resume, serve, mcp, eval ...
```

</details>

---

## 评测结果

### 检索消融实验（真实数据）

语料：**60 份 10-K 财报**（20 家公司 × 3 个财年，共 13,482 个文本块）。评测集：[`eval/datasets/golden.jsonl`](eval/datasets/golden.jsonl) 中 114 道可回答问题，含 149 段覆盖 Item 1 / 1A / 7 / 8 的逐字原文区间。完整实验设置与分题型数据见 [`eval/results/README.md`](eval/results/README.md)。

| 检索模式 | Recall@10（无过滤） | 证据全命中@10（无过滤） | MRR@10（无过滤） | Recall@10（带过滤） | 数值命中@5（无过滤 / 带过滤） | 耗时（ms/题） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 0.560 | 0.509 | 0.351 | 0.743 | 0.429 / 0.571 | 7 |
| 稠密向量（bge-small） | 0.582 | 0.535 | 0.362 | 0.735 | 0.357 / 0.536 | 22 |
| **混合检索（RRF，默认）** | **0.705** | **0.649** | **0.442** | **0.806** | 0.607 / 0.821 | 20 |
| 混合检索 + MiniLM 重排 | 0.715 | 0.667 | 0.464 | 0.833 | 0.750 / 0.964 | 577 |

- **混合融合有效：** RRF 混合检索在各项指标上全面超过单一检索器（无过滤 Recall@10 提升 12–14 个百分点）。
- **重排效果因题型而异：** 能提升数值命中@5（带过滤 0.82 → 0.96），但会*拉低*比较题（带过滤 Recall@10 0.62 → 0.55）且增加约 530 ms 耗时，因此默认关闭；数值题直接走 XBRL 财务数据工具。
- **纯文本不擅长找数字：** 数值题纯文本无过滤 Recall@10 仅 0.46，这正是 XBRL 工具存在的理由。
- **Markdown 表格反而降分：** 将 10-K 表格转为 Markdown 后，混合检索 Recall@10 从 0.677 降至 0.624（早期评测集 112 题配对对比），因此默认保持平铺行格式。
- **评测集修订说明：** 修订后允许同一财报中重复出现的黄金引文作为备选、将片段区间补全为完整句子，并为 12 道题补上财年，混合检索无过滤 Recall@10 随之从 0.648 升至 0.705（非检索器改动所致）。

### 生成评测：本地小模型（基线）

<a id="生成评测本地小模型基线"></a>

以下为 Agent 在本地 CPU 小模型（**Qwen3-4B-Instruct-2507 Q4_K_M**，`llama-server`，8 vCPU，15 GB 内存，无 GPU）上的端到端基线，**不是前沿大模型成绩**，请将其视为下限。

- **50 题主样本：** 从 126 题黄金评测集中按题型确定性分层抽样（17 单跳、8 多跳、8 比较、9 数值、8 不可回答），命令 `edgarproof eval generation --sample 40`。
- **28 题难题集：** [`eval/datasets/golden_hard.jsonl`](eval/datasets/golden_hard.jsonl)（12 多跳、13 比较、3 不可回答），由 AI Agent 编写并检查。
- **口径说明：** 主数字采用对照标准答案与财报原文的**逐题审核结果（由 AI Agent 完成，非人工）**，同时并列给出本地 4B 评委与严格复评（严格评分标准 + 确定性标准数字核查）分数。

#### 50 题主样本汇总（满分 50）

| 评分口径 | v1 | v2 | v3 | v4 | v5 | **v7（当前）** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **逐题审核（主数字）** | **32（64%）** | **40（80%）** | **42（84%）** | **39（78%）** | **44（88%）** | **45（90%）** |
| 本地 4B 评委 | 34（68%） | 43（86%） | 41（82%） | 40（80%） | 42（84%） | 44（88%） |
| 严格复评 | 33（66%） | 38（76%） | 41（82%） | 未跑 | 42（84%） | 44（88%） |

#### 28 题难题集汇总（满分 28）

| 评分口径 | hard_v1 | hard_v2 | hard_v3 | **hard_v4（当前）** |
| --- | ---: | ---: | ---: | ---: |
| **逐题审核（主数字）** | **20（71%）** | **23（82%）** | **22（79%）** | **23（82%）** |
| 本地 4B 评委 | 18（64%） | 21（75%） | 20（71%） | 21（75%） |
| 严格复评 | 18（64%） | 未跑 | 未跑 | 21（75%） |

#### XBRL 财务数据工具消融（9 道数值题，本地 4B）

| 配置 | 正确 | 数值匹配 | 拒答 | 平均耗时 | 平均 Token |
| --- | ---: | ---: | ---: | ---: | ---: |
| **开启 XBRL 工具（默认）** | **9/9** | **9/9** | **0** | **24 秒** | **1,977** |
| 仅文本检索（`--no-facts`） | 6/9 | 6/9 | 2 | 101 秒 | 8,600 |

开启 XBRL 财务数据工具后，9 道数值题全部精确命中，耗时约为纯文本检索的四分之一，Token 消耗约为五分之一。

<details>
<summary><strong>分题型逐题审核明细（v1 → v7 与 hard_v4）</strong></summary>

**50 题主样本（逐题审核，括号内为原始评委分）：**

| 题型 | 题数 | v1 | v2 | v3 | v4 | v5 | **v7** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 单跳（single_hop） | 17 | 11 (11) | 15 (14) | 15 (14) | 14 (14) | 16 (14) | **15 (15)** |
| 多跳（multi_hop） | 8 | 2 (4) | 5 (7) | 7 (7) | 6 (7) | 6 (6) | **8 (8)** |
| 比较（comparison） | 8 | 2 (2) | 3 (5) | 3 (3) | 3 (3) | 5 (5) | **5 (4)** |
| 数值（numeric） | 9 | 9 (9) | 9 (9) | 9 (9) | 9 (9) | 9 (9) | **9 (9)** |
| 不可回答（unanswerable） | 8 | 8 (8) | 8 (8) | 8 (8) | 7 (7) | 8 (8) | **8 (8)** |
| **合计** | **50** | **32 (34)** | **40 (43)** | **42 (41)** | **39 (40)** | **44 (42)** | **45 (44)** |

**28 题难题集 `hard_v4`（逐题审核）：** 多跳 **9/12**、比较 **12/13**、不可回答 **2/3**（合计 **23/28**；本地评委与严格复评均为 **21/28**，两者将 `hm11`、`hm12` 判错而逐题审核判对）。

</details>

<details>
<summary><strong>各轮评测历史、审核记录与退步说明（v1–v7、hard_v1–v4）</strong></summary>

- **v1 基线**（[`generation_local.json`](eval/results/generation_local.json)、[`generation_local_nofacts_numeric.json`](eval/results/generation_local_nofacts_numeric.json)）：逐题审核 32/50（按“可回答题拒答判错”离线重算后原始评委 34/50，严格复评 33/50）；不可回答 8/8 正确拒答，可回答题误拒 16/42，引用命中 0.79，结论支持率 93%，平均耗时 122 秒，平均 4.1 次调用，约 9,055 Token/题。
- **v2**（[`generation_local_v2_audit.jsonl`](eval/results/generation_local_v2_audit.jsonl)）：逐题审核 40/50，原始评委 43/50（宽容评委将 5 道漏答判对），严格复评 38/50；误拒从 16/42 降至 4/42，引用命中升至 0.90；暴露出分部路由退步 `s17`（v3 前修复）。
- **v3**（[`generation_local_v3_audit.jsonl`](eval/results/generation_local_v3_audit.jsonl)）：逐题审核 42/50，评委与严格复评均为 41/50；基于修订后评测集与分部路由修复运行（`s17` 恢复，误拒 2/42，引用命中 0.96）。
- **v4**（[`generation_local_v4_audit.jsonl`](eval/results/generation_local_v4_audit.jsonl)）：在 `b2568ac` 上逐题审核 39/50（评委 40/50），因计算器比例/正负号与补答重试副作用低于 v3。
- **v5**（[`generation_local_v5_audit.jsonl`](eval/results/generation_local_v5_audit.jsonl)、[`generation_local_v5_strict.json`](eval/results/generation_local_v5_strict.json)）：在 `efc0ebd` 上逐题审核 44/50（评委与严格复评均为 42/50），修复了比例运算限定同公司同财年、补答重试保护、人数题拒答保护、时间顺序变化符号、确定性完整性检查及草稿与计算器结果对齐。注：“哪些类别/产品线增长”的枚举检查适用面很窄（两套题库里仅 1 道难题命中）。
- **v7（当前）**（[`generation_local_v7_audit.jsonl`](eval/results/generation_local_v7_audit.jsonl)）：在 `2f49d1d` 上逐题审核 **45/50**（评委与严格复评均为 44/50），新增“比较题涉及语料库外公司时直接拒答”、单次调用 2,048 Token 上限，以及 `--resume` 自动重跑出错题。对比 v5：`m10`、`m11`、`c14` 修复，`s32`、`c18` 退步；剩余 5 道错题为 `s32`、`c04`、`c16`、`c18`、`n03`。
- **难题集（`hard_v1` → `hard_v4`）**（[`generation_local_hard_audit.jsonl`](eval/results/generation_local_hard_audit.jsonl)、[`generation_local_hard_v4_audit.jsonl`](eval/results/generation_local_hard_v4_audit.jsonl)）：20/28 → 23/28 → 22/28 → **23/28**（`hard_v4` 测于 `92cae4f`）。`hard_v4` 剩余错题：`hu01`（比较语料库外的 Exxon 时只答了 Chevron；对应修复 `b149e17` 晚于 `hard_v4`）、`hm04`、`hm08`、`hm10`、`hc13`。

</details>

<details>
<summary><strong>更多终端演示（检索 SVG 与 XBRL + 文本问答 GIF）</strong></summary>

使用同一本地模型录制（[asciicast](docs/assets/ask.cast)）：

<img src="docs/assets/search-demo.svg" alt="edgarproof search 输出：两条 MSFT FY2025 Item 7 段落及字符区间引用" width="760">

<sub><code>edgarproof search</code> 实际输出：每条命中均标注股票代码、财年、Item 及原文字符区间。</sub>

<br>

<img src="docs/assets/ask.gif" alt="edgarproof ask 演示：先通过 XBRL 回答数值题，再用原文区间引用回答文本题" width="760">

</details>

---

## 服务化（REST、SSE 与 MCP）

```bash
uv run edgarproof serve                      # REST + SSE 服务 http://127.0.0.1:8000（OpenAPI 文档在 /docs），需 [serve]
uv run edgarproof mcp                        # stdio 模式 MCP Server，可接入 Claude Desktop、Cursor 等客户端
docker compose up -d                         # 容器化运行（详见 docs/api.md）
```

```bash
curl -N localhost:8000/v1/ask/stream -H 'content-type: application/json' \
  -d '{"question": "How did Tesla deliveries change from 2024 to 2025?"}'
# event: node {"node": "plan", ...}  event: node {"node": "retrieve", ...} ... event: result {RunResult}
```

- **热加载与限流：** 通过索引清单监听变化，重新摄取财报后无需重启服务；`/v1` 接口按客户端 IP 限流。
- **XBRL 接口：** `GET /v1/facts` 与 MCP 工具 `financial_facts` 直接暴露带申报号溯源的 XBRL 数据。
- **可观测性：** 每次 `RunResult` 均返回 `stats`（耗时、调用次数、输入/输出 Token、可选费用估算与各节点耗时），支持可选 Langfuse 追踪（默认关闭）。详见 [docs/api.md](docs/api.md)。

---

## 设计要点

- **输出结论，而非整段话。** 最终回答仅保留通过校验的结论；缺失或无效引用的结论不消耗大模型调用即被直接拒绝。
- **区间可机械核验。** 黄金区间与运行引用都指向 `data/filings/<accession>.txt`，任意引文找不到原文时评测集构建直接报错。
- **拒答是核心能力。** 12 道陷阱题（库外公司、未来年份、未披露事实、错误前提）用于检验 Agent 是否在无依据时拒答。
- **证据视为不可信输入。** 检索文本统一用 `<evidence>` 包裹并在提示词中声明不可信；规划器生成的过滤条件仅通过转义白名单 SQL 构建器进入 LanceDB。详见 [SECURITY.md](SECURITY.md)。
- **准确切分 Item 7。** 章节切分器仅匹配行首标题，优先带标题名而非页眉，取目录后的最后候选再按标准顺序求最长子序列，并对非常规版式保留兜底。

## 已知局限

- **生成基线仅基于本地小模型。** 目前数字来自 Qwen3-4B（纯 CPU）在 50 题主样本与 28 题 AI 编写难题集上的 AI 逐题审核；前沿大模型与人工审核评测待补。
- **单标注者。** 文本题由单一标注者编写，28 道数值题由脚本模板生成（数值取自 XBRL 且原文区间已校验），尚无多人标注一致性检验。
- **特殊章节版式。** 百事将报表放在 Item 7 内、英特尔采用交叉引用版式；解析器现已统一归入 Item 8，旧索引需运行 `edgarproof ingest PEP INTC --years 3 --no-facts` 增量刷新。
- **XBRL 取首次披露值。** 每条财务数据取自该财年自身 10-K 首次披露的数字，不包含后续年报的重述值，证据文本中会明确提示。
- **仅支持 10-K Item 结构。** 暂不支持以 Exhibit 13 形式提交年报的银行。
- **单进程限流。** 限流在进程内实现，反向代理后只能看到代理 IP；多 worker 部署请在代理层限流。

## 路线图

- [x] **M1：摄取与混合检索。** EDGAR 合规客户端、Item 切分、增量索引、RRF、重排、区间引用、CLI、CI
- [x] **M2：评测与 Agent 核心。** 60 份财报语料、78 题黄金评测集、检索消融、带 CRAG 重试/结论校验/人工审核/SQLite 检查点的 LangGraph Agent
- [x] **M3：服务化与可运维。** 嵌入式 LanceDB（打开快 42 倍）、FastAPI + SSE、MCP Server、成本与延迟统计、可选 Langfuse、Docker
- [x] **M4：精确数字与更难评测。** XBRL 财务数据工具与规划器路由、126 题黄金评测集（Item 1A/7/8 + 数值题）、表格渲染消融、Item 8 F 页归类、热加载、限流、精简核心与可选依赖
- [ ] **M4.5：多模型生成基线。** 用不同规模模型跑 `edgarproof eval generation`，对比开关财务数据工具并优化规划器过滤条件提取
- [ ] **M5：GraphRAG。** 用 `PropertyGraphIndex` 构建实体关系图作为 Agent 工具，在多跳问题上与 LightRAG、GraphRAG 对比
- [ ] **M6：更大更难的评测集。** 第二位标注者、Item 7A 与跨年数值题、财务重述、提示词注入测试集
- [x] **M7：v0.1.0 发布**（2026-12-18）。包含更大模型的完整消融报告待完成。

## 相关工作

[run-llama/sec-insights](https://github.com/run-llama/sec-insights)（基于 LlamaIndex 的全栈 SEC 财报应用）、[microsoft/graphrag](https://github.com/microsoft/graphrag) 与 [HKUDS/LightRAG](https://github.com/HKUDS/LightRAG) 启发了本项目。EdgarProof 聚焦更窄的切口：带可机械核对字符区间的逐条结论校验、不可回答题的可靠拒答，以及在区间标注黄金集上公开的消融数据。

## 参与贡献

见 [CONTRIBUTING.md](CONTRIBUTING.md)。运行 `make check` 可完全离线执行 ruff、`mypy --strict` 与 pytest。

## 数据与免责声明

财报数据按 [SEC 访问规范](https://www.sec.gov/os/accessing-edgar-data) 从 SEC EDGAR 获取，请在 `EDGARPROOF_SEC_USER_AGENT` 中填写真实联系方式。本项目仅用于研究，**不构成任何投资建议**。

## 许可证

[MIT](LICENSE)
