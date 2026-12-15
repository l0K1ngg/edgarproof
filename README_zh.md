<div align="center">

# Veritas

**面向 SEC 10-K 财报的可审计 Agentic RAG：每一条结论都经过校验，并引用到原文的精确字符区间。**

![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![mypy strict](https://img.shields.io/badge/mypy-strict-informational)
![Status](https://img.shields.io/badge/status-pre--alpha-orange)

[English](README.md) | 简体中文

<img src="docs/assets/search-demo.svg" alt="veritas search 的真实输出：两段 MSFT FY2025 Item 7 原文，附字符区间引用" width="760">

<sub>在已建索引上运行 <code>veritas search</code> 的真实输出：每条结果都标注公司、财年、Item 以及在原文中的字符区间。</sub>

</div>

> [!IMPORTANT]
> **当前状态：第 3 / 7 个里程碑（pre-alpha）。**
>
> **已完成并通过测试：**
> - 19 家公司共 57 份 10-K 的摄取
> - 混合检索与**真实的消融实验**
> - 带结论校验和人工审核的 LangGraph Agent
> - 支持 SSE 的 HTTP API、MCP Server 和 Docker 打包
>
> **尚未完成：**
> - Agent **尚未接入真实大模型做端到端评测**，所以还没有回答质量的数据。目前用脚本化的
>   FakeLLM 离线测试。
> - GraphRAG 仍在[路线图](#路线图)中，代码里还没有实现。

## 为什么做 Veritas？

大多数 RAG Demo 能"回答问题"，却说不清**每句话出自哪里**，也拿不出**数据证明每个组件真的有用**。
Veritas 围绕三个原则构建：

1. **可审计。** 生成节点必须输出带证据编号的原子结论（claim）。校验节点逐条核对结论与所引原文，
   不被支持的结论会被删除或交给人工审核（LangGraph `interrupt()`）。每个引用都是指向本地保存的
   财报文本的字符区间，可以用程序自动核验。
2. **可评测。** 78 道题的黄金评测集，每道题都有逐字摘录的证据区间，配合基于字符区间的检索指标和
   可开关的组件。每个设计决策都有消融实验，负面结果也照实公布（默认的重排序模型反而*拉低*了效果，见下文）。
3. **本地优先、可插拔。** 摄取、向量化、检索和向量库都能在笔记本 CPU 上运行，不需要任何 API Key。
   Agent 支持任意 OpenAI 兼容接口（OpenAI、DeepSeek、通义千问、vLLM、Ollama……）。可以通过 CLI、
   REST API 或任意 MCP 客户端使用。

## 检索消融实验（真实数据）

语料：57 份 10-K（19 家公司 × 3 年，13,462 个 chunk）。题目：[`eval/datasets/golden.jsonl`](eval/datasets/golden.jsonl)
中 66 道可回答题，共 101 个黄金证据区间。实验设置、分题型结果和局限见 [`eval/results/`](eval/results/README.md)。

| 检索方式 | Recall@10（开放） | 证据全命中@10（开放） | MRR@10（开放） | Recall@10（过滤） | MRR@10（过滤） | 每次查询 ms（开放） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 0.573 | 0.470 | 0.321 | 0.783 | 0.540 | 10 |
| 向量检索 (bge-small) | 0.679 | 0.591 | 0.403 | 0.778 | 0.554 | 21 |
| **混合检索 (RRF)** | **0.740** | **0.652** | **0.457** | **0.831** | **0.616** | 18 |
| 混合 + MiniLM 重排序 | 0.682 | 0.591 | 0.404 | 0.811 | 0.585 | 544 |

- **开放 vs 过滤。**"开放"指不加元数据过滤；"过滤"指用标准答案中的公司和财年过滤，相当于一个完美的规划器。
- **证据全命中**要求一道题的*所有*黄金证据都出现在前 10 条结果中。
- **融合有效。** 混合检索优于任一单路检索。
- **元数据过滤能带来约 9 个点的召回提升。** 这正是 Agent 规划器要争取的空间。
- **MS MARCO 重排序模型在 10-K 文本上反而降低效果，** 所以默认关闭。
- **延迟为纯 CPU 测得，含查询向量化。** 切换到 LanceDB 前后，各项质量指标完全一致（[ADR 0002](docs/adr/0002-vector-store.md)）。

## 快速开始（约 5 分钟）

```bash
git clone https://github.com/OWNER/veritas && cd veritas
uv sync                                                        # Python 3.10+，依赖约 1 GB
export VERITAS_SEC_USER_AGENT="Your Name you@example.com"      # SEC 访问规范要求提供联系方式

uv run veritas ingest AAPL --years 1      # 实测约 20 秒：3 次 SEC 请求 + 下载 65 MB 向量模型
uv run veritas search "What are Apple's main products?" -k 3
```

以上步骤都不需要大模型 Key。要使用 Agent，配置任意 OpenAI 兼容接口即可：

```bash
export VERITAS_LLM_BASE_URL=https://api.deepseek.com/v1 VERITAS_LLM_MODEL=deepseek-chat VERITAS_LLM_API_KEY=sk-...
uv run veritas ask "How did Apple's net sales change, and why?"
# 有结论未通过校验时，运行会暂停等待人工审核（默认策略：on_failure）
uv run veritas resume <thread-id> --action approve        # 或 reject / edit --answer "..."
```

### 服务化

```bash
uv run veritas serve       # REST + SSE：http://127.0.0.1:8000（OpenAPI 文档在 /docs）
uv run veritas mcp         # stdio MCP Server，可接入 Claude Desktop、Cursor 等客户端
docker compose up -d       # 容器化运行同一套 API（见 docs/api.md）
```

每个 `RunResult` 都带有 `stats`：总耗时、LLM 调用次数、输入和输出 token、可选的美元成本，以及每个
节点的耗时。Langfuse 追踪为可选功能，默认关闭。接口、MCP 工具和安全说明见 [docs/api.md](docs/api.md)。

### 复现评测

```bash
uv run veritas ingest --preset large20 --years 3          # 首次在 CPU 上约 30 分钟
uv run python eval/build_golden.py                        # 重新在原文中定位每条黄金证据
uv run veritas eval check-dataset
uv run veritas eval retrieval            # 以及 --filters
uv run veritas eval generation           # 需要 VERITAS_LLM_*
```

## 架构

```mermaid
flowchart TD
  Q[问题] --> PL[plan：拆分子查询 + 提取过滤条件]
  PL -- Send x N --> RT[retrieve：每个子查询并行混合检索]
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

- **还没有回答质量数据。** 评测脚本（`veritas eval generation`）已就绪，需要大模型 Key。
- **评测集是初版。** 由单人标注，证据偏向 Item 1 中的员工人数类事实。
- **只解析 10-K 的 Item。** 暂不支持以附件 13 形式提交年报的银行。
- **API 服务启动时加载索引。** 摄取新财报后需要重启服务。

## 路线图

- [x] **M1：摄取与混合检索。** EDGAR、Item 解析、增量索引、RRF、重排序、引用、CLI、CI
- [x] **M2：评测与 Agent 核心。** 57 份财报语料、78 题黄金评测集、检索消融，以及带 CRAG 重试、结论校验、人工审核和 SQLite 检查点的 LangGraph Agent
- [x] **M3：服务化与可运维。** LanceDB 向量库（索引打开快 42 倍）、FastAPI + SSE、MCP Server、成本和延迟统计、可选 Langfuse、Docker
- [ ] **M4：生成端基线。** 用大小不同的模型跑 `veritas eval generation`（准确率、拒答、引用命中、成本、延迟）；优化规划器的过滤条件提取；尝试更强的重排序模型
- [ ] **M5：GraphRAG。** 用 `PropertyGraphIndex` 构建实体关系图，作为 Agent 工具，在多跳问题上与 LightRAG、GraphRAG 对比
- [ ] **M6：更大更难的评测集。** 第二位标注者、Item 1A/7A/8 表格题、提示词注入测试集
- [ ] **M7：完整消融报告与 v0.1 发布**

## 参与贡献

见 [CONTRIBUTING.md](CONTRIBUTING.md)。`make check` 会离线运行 ruff、`mypy --strict` 和 pytest。

## 数据与免责声明

财报数据按 [SEC 访问规范](https://www.sec.gov/os/accessing-edgar-data) 从 SEC EDGAR 获取，请在
`VERITAS_SEC_USER_AGENT` 中填写真实联系方式。本项目仅用于研究，**不构成任何投资建议**。

## 许可证

[MIT](LICENSE)
