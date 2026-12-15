# Example answers

Real outputs of the local-model baseline (Qwen3-4B-Instruct-2507 Q4_K_M on 8 CPU threads), copied from
[eval/results/generation_local.json](../eval/results/generation_local.json) with the gold answer next to each.
They were picked to show the range, including a failure. The tags like [E1] are evidence ids; in the CLI each
one is printed with ticker, fiscal year, Item, character span and the SEC URL.

## A number, from XBRL facts

**Question** (numeric, v05): What were Disney's total revenues for fiscal 2024?

**Gold answer:** $91,361 million (XBRL Revenues; printed as 91,361).

**EdgarProof (answered, 21 s, 4 LLM calls, tools: fact):**

> Disney's total revenues for fiscal 2024 were $91,361 million. [E1]

Scored: correct.

## A text answer, from retrieved passages

**Question** (single_hop, s21): What are Amazon's operating segments?

**Gold answer:** Three segments: North America, International, and AWS.

**EdgarProof (answered, 78 s, 5 LLM calls, tools: text):**

> Amazon's operating segments are North America, International, and Amazon Web Services (AWS). [E1, E2, E3, E4]

Scored: correct.

## Two figures, with a citation

**Question** (single_hop, s08): How many consumer vehicles did Tesla produce and deliver in 2024?

**Gold answer:** It produced approximately 1,773,000 and delivered approximately 1,789,000 consumer vehicles.

**EdgarProof (answered, 72 s, 4 LLM calls, tools: text):**

> Tesla produced approximately 1,773,000 consumer vehicles in 2024 [E3] Tesla delivered approximately 1,789,000 consumer vehicles in 2024 [E3]

Scored: correct.

## A false premise: the agent declines

**Question** (unanswerable, u03): Why did Netflix relocate its corporate headquarters to Austin, Texas in 2024?

**Gold answer:** False premise: Netflix's corporate headquarters is in Los Gatos, California.

**EdgarProof (abstained, 142 s, 4 LLM calls, tools: text):**

> I could not find sufficient evidence in the indexed filings to answer this. (The evidence does not contain any information about Netflix relocating its corporate headquarters to Austin, Texas in 2024. All references to headquarters are in Los Gatos, California, and there is no mention of a relocation, announcement, or rationale for such a move. The evidence includes details about employee distribution, business strategy, and property leases, but none address the specific question about a headquarters move to Austin. Additionally, the only entity mentioned as being headquartered in Austin is Tesla (TSLA), not Netflix. Therefore, the evidence is insufficient to answer the question.)

Scored: correct.

## A comparison the small model got wrong

**Question** (comparison, c17): How did NIKE's worldwide employee count change from May 31, 2024 to May 31, 2025?

**Gold answer:** It decreased from approximately 79,400 to approximately 77,800.

**EdgarProof (abstained, 173 s, 4 LLM calls, tools: text):**

> I could not find sufficient evidence in the indexed filings to answer this. (The evidence does not contain any data on NIKE's worldwide employee count as of May 31, 2025. While the evidence states that as of May 31, 2024, NIKE had approximately 79,400 employees worldwide, there is no information about the employee count for May 31, 2025. Therefore, it is impossible to determine how the employee count changed between these two dates.)

Scored: wrong.
