<div align="center">

# EdgarProof

**面向 SEC 10-K 财报的可审计 Agentic RAG：每一条结论都经过校验，并引用到原文的精确字符区间。**

![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![mypy strict](https://img.shields.io/badge/mypy-strict-informational)
![Status](https://img.shields.io/badge/status-pre--alpha-orange)

[English](README.md) | 简体中文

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
> - Agent **尚未接入真实大模型做端到端评测**，所以还没有回答质量的数据。目前用脚本化的
>   FakeLLM 离线测试。
> - GraphRAG 仍在[路线图](#路线图)中，代码里还没有实现。

## 为什么做 EdgarProof？

大多数 RAG Demo 能"回答问题"，却说不清**每句话出自哪里**，也拿不出**数据证明每个组件真的有用**。
EdgarProof 围绕三个原则构建：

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

## 检索消融实验（真实数据）

语料：60 份 10-K（20 家公司 × 3 年，13,482 个 chunk）。题目：[`eval/datasets/golden.jsonl`](eval/datasets/golden.jsonl)
中 114 道可回答题，共 149 个黄金证据区间，覆盖 Item 1、1A、7、8。实验设置、分题型结果和局限见 [`eval/results/`](eval/results/README.md)。

| 检索方式 | Recall@10（开放） | 证据全命中@10（开放） | MRR@10（开放） | Recall@10（过滤） | 数值命中@5（开放 / 过滤） | 每次查询 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 0.547 | 0.491 | 0.301 | 0.725 | 0.429 / 0.571 | 6 |
| 向量检索 (bge-small) | 0.560 | 0.509 | 0.328 | 0.696 | 0.357 / 0.536 | 27 |
| **混合检索 (RRF，默认)** | **0.648** | **0.596** | **0.389** | **0.753** | 0.607 / 0.821 | 18 |
| 混合 + MiniLM 重排序 | 0.671 | 0.623 | 0.390 | 0.816 | 0.750 / 0.964 | 546 |

- **开放 vs 过滤。**"开放"指不加元数据过滤；"过滤"指用标准答案中的公司和财年过滤，相当于一个完美的规划器（召回 +10 个点）。
- **证据全命中**要求一道题的*所有*黄金证据都出现在前 10 条结果中。**数值命中**（28 道数值题）指前 k 条中有来自正确财报、且包含申报数值的 chunk。
- **融合有效。** 混合检索优于任一单路检索。
- **重排序的效果取决于题型。** 它提升了数值题（过滤时数值命中@5 0.82 → 0.96），却拉低了比较题
  （过滤时 Recall@10 0.62 → 0.55），且每次多花约 530 ms，所以默认关闭；数值类子查询改由 XBRL 工具回答。
- **数字是文本检索的弱项**（数值题开放 Recall@10 仅 0.32），这正是引入财务数据工具的原因。
- **Markdown 表格反而更差。** 把 10-K 表格渲染成 Markdown 后，混合检索 Recall@10 从 0.677 降到 0.624（112 题配对比较），因此默认仍用扁平行文本。

## 快速开始（约 5 分钟）

```bash
git clone https://github.com/OWNER/edgarproof && cd edgarproof
uv sync                                                        # 精简核心，Python 3.10+（加 --all-extras 安装 API、MCP、LanceDB）
export EDGARPROOF_SEC_USER_AGENT="Your Name you@example.com"      # SEC 访问规范要求提供联系方式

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

- **还没有回答质量数据。** 评测脚本（`edgarproof eval generation`）已就绪，需要大模型 Key。
- **单人标注。** 文字题由单人标注，28 道数值题由脚本按模板生成（数值来自 XBRL，证据区间已核验），尚无标注一致性数据。
- **章节布局。** PEP 把财务报表放在 Item 7 内，INTC 不使用标准 Item 布局，这些报表未被标为 Item 8。
- **财务数据为首次申报值。** 后续重述（restatement）的数值暂不呈现。
- **只解析 10-K 的 Item。** 暂不支持以附件 13 形式提交年报的银行。
- **单进程服务。** 限流在进程内实现；在反向代理后面只能看到代理 IP，多 worker 部署请在代理层限流。

## 路线图

- [x] **M1：摄取与混合检索。** EDGAR、Item 解析、增量索引、RRF、重排序、引用、CLI、CI
- [x] **M2：评测与 Agent 核心。** 57 份财报语料、78 题黄金评测集、检索消融，以及带 CRAG 重试、结论校验、人工审核和 SQLite 检查点的 LangGraph Agent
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
