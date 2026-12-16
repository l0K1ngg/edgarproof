# HelloGitHub 投稿草稿

提交入口：HelloGitHub 官网「提交项目」（提交前请再确认最新的收录要求与字数限制）。
`OWNER` 是占位符，仓库公开后替换为真实的 GitHub 用户名。

---

**项目地址**：https://github.com/l0K1ngg/edgarproof

**类别**：Python

**项目标题**：EdgarProof：每句话都能追溯到财报原文的 SEC 财报问答 Agent

**项目描述**：

EdgarProof 是一个面向 SEC 10-K 年报的可审计 Agentic RAG 引擎。用 LlamaIndex 做增量摄取、混合检索（BM25 + 向量 + RRF），
用 LangGraph 编排“拆解问题、并行检索、检索不足时改写重查、逐条校验、人工审核”的流程。回答里的每个结论都引用到
财报原文的字符区间，数字题直接查 XBRL 官方数据，查不到或无法校验就拒答，而不是编一个答案。

**亮点**：

- **可审计**：回答被拆成带证据编号的原子结论，校验节点逐条核对，不被支持的结论会被删除或交给人工（LangGraph `interrupt()`）。引用是字符区间，可以程序自动核验。
- **数字精确**：营收、净利润、EPS 等数字走 XBRL 财务数据工具，返回申报数值、accession 和 SEC 原始文件链接。
- **有数据证明每个组件有没有用**：126 题黄金评测集，检索消融实验里混合检索 Recall@10 为 0.705（BM25 0.560，纯向量 0.582），Markdown 表格和重排序的负面结果也如实公布。
- **本地优先**：摄取、向量化、检索都在 CPU 上跑，不需要 API Key；Agent 用任意 OpenAI 兼容接口，也可以接本地 llama.cpp 的 4B 模型。
- **三种用法**：命令行、REST + SSE 流式接口、MCP Server（Claude Desktop、Cursor 等）；附 Docker。
- **诚实的基线**：本地 Qwen3-4B（CPU）上，数值题 9/9 答对，12 道陷阱题拒答正确；对比类问题只有 2/8，README 里写明了弱点和原因。

**示例代码**：

```bash
git clone https://github.com/l0K1ngg/edgarproof && cd edgarproof
uv sync
export EDGARPROOF_SEC_USER_AGENT="<你的姓名> <你的邮箱>"   # SEC 要求提供真实联系方式

uv run edgarproof ingest AAPL --years 1                  # 约 20 秒，无需 LLM Key
uv run edgarproof search "What are Apple's main products?" -k 3
uv run edgarproof facts get AAPL revenue -y 2025         # 精确数值 + accession + 链接
uv run edgarproof ask "How did Apple's net sales change, and why?"   # 需要 OpenAI 兼容的 LLM
```

**截图**：

- docs/assets/ask.gif（终端演示：数值题走 XBRL，文本题带字符区间引用）
- docs/assets/search-demo.svg（检索结果与引用）

**后续更新计划**：

- 用更强的大模型重跑生成评测，并加入第二位评委；
- 第二位标注者复核黄金评测集；
- 财报知识图谱（GraphRAG）与跨年数值对比；
- 发布到 PyPI。
