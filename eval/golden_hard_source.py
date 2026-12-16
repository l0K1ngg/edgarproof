"""AI-authored source of the harder golden set (eval/datasets/golden_hard.jsonl).

Authorship: written by an AI agent (a Grok Bot executor sub-agent), not by a human.
Every quote below was located by hand in data/filings/<accession>.txt and the figures were
checked against the XBRL facts store (data/facts.sqlite); see eval/golden_review/hard_set_README.md.

Follows the plan in eval/golden_review/harder_questions_plan.md. Kept separate from the
126-question golden set so existing results stay comparable.

Evidence tuple: (ticker, fiscal_year, quote[, occurrence]).
"""

from __future__ import annotations

from typing import Any

Ev = tuple[Any, ...]


def q(
    qid: str,
    qtype: str,
    question: str,
    answer: str,
    evidence: list[Ev] | None = None,
    tickers: list[str] | None = None,
    years: list[int] | None = None,
    notes: str = "",
) -> dict[str, Any]:
    return {
        "id": qid,
        "type": qtype,
        "question": question,
        "answer": answer,
        "evidence": evidence or [],
        "tickers": tickers,
        "years": years,
        "notes": notes,
    }


AI_NOTE = "Authored by an AI agent (Grok Bot executor), not a human. "

QUESTIONS: list[dict[str, Any]] = [
    # ================================================================ multi-hop (hm*)
    q(
        "hm01",
        "multi_hop",
        "In fiscal 2026, which had the larger total revenue, Apple or Microsoft, and by how much did "
        "that company's revenue grow compared with its prior fiscal year?",
        "Apple had the larger fiscal 2026 revenue: total net sales of $478,834 million, versus "
        "Microsoft's total revenue of $331,839 million. Apple's total net sales grew 15% from "
        "$416,161 million in fiscal 2025.",
        [
            ("AAPL", 2026, "Total net sales $ 478,834 15 % $ 416,161 6 % $ 391,035"),
            ("MSFT", 2026, "Total revenue\n331,839\n281,724\n245,122"),
        ],
        notes="Cross-filing chain: compare two companies, then look up the winner's growth.",
    ),
    q(
        "hm02",
        "multi_hop",
        "What was NVIDIA's operating margin in fiscal 2026, calculated as operating income divided "
        "by revenue?",
        "About 60.4%: operating income of $130,387 million divided by revenue of $215,938 million.",
        [
            ("NVDA", 2026, "Revenue $ 215,938 $ 130,497 $ 60,922"),
            ("NVDA", 2026, "Operating income 130,387 81,453 32,972"),
        ],
        notes="Derived ratio from two income-statement rows; 130,387 / 215,938 = 60.38%.",
    ),
    q(
        "hm03",
        "multi_hop",
        "What share of Meta's total revenue in 2025 came from its Reality Labs segment?",
        "About 1.1%: Reality Labs revenue was $2,207 million out of total revenue of $200,966 million.",
        [
            ("META", 2025, "Reality Labs 2,207 2,146 1,896 3 % 13 %"),
            ("META", 2025, "Total revenue $ 200,966 $ 164,501 $ 134,902 22 % 22 %"),
        ],
        notes="Segment vs total; 2,207 / 200,966 = 1.10%. Exercises segment-qualifier routing.",
    ),
    q(
        "hm04",
        "multi_hop",
        "Tesla's total revenues declined in 2025. Which revenue line drove the decline, by how much "
        "did it fall, and which revenue lines grew?",
        "Automotive sales revenue drove the decline, falling $6.66 billion (9%) because of about 8% "
        "lower cash deliveries and a lower average selling price. Energy generation and storage "
        "revenue grew $2.69 billion (27%) and services and other revenue grew $2.00 billion (19%). "
        "Total revenues fell $2.86 billion to $94.83 billion.",
        [
            (
                "TSLA",
                2025,
                "In 2025, we recognized total revenues of $94.83 billion, representing a decrease of "
                "$2.86 billion compared to the prior year.",
            ),
            (
                "TSLA",
                2025,
                "Automotive sales revenue decreased $6.66 billion, or 9%, in the year ended "
                "December 31, 2025 as compared to the year ended December 31, 2024, due a decrease "
                "of approximately 8% in cash deliveries and a lower average selling price per unit "
                "driven by sales mix and higher customer incentives such as attractive financing "
                "options.",
            ),
            (
                "TSLA",
                2025,
                "Energy generation and storage revenue increased $2.69 billion, or 27%, in the year "
                "ended December 31, 2025 as compared to the year ended December 31, 2024 primarily "
                "due to increases in Megapack and Powerwall deployments, partially offset by a "
                "decrease in average selling price of Megapack.",
            ),
            (
                "TSLA",
                2025,
                "Services and other revenue increased $2.00 billion, or 19%, in the year ended "
                "December 31, 2025 as compared to the year ended December 31, 2024, primarily due "
                "to increases in paid Supercharging sessions, non-warranty maintenance services and "
                "collision revenue, used vehicle sales volume and automotive insurance business "
                "revenue.",
            ),
        ],
        notes="Cause lookup across MD&A narrative; the answer must name the declining line and both growing lines.",
    ),
    q(
        "hm05",
        "multi_hop",
        "In fiscal 2025, Johnson & Johnson acquired Intra-Cellular Therapies. What was the total "
        "consideration transferred, and how much goodwill was recognized in the purchase price "
        "allocation?",
        "Total consideration transferred was $14.5 billion, and goodwill of $2.9 billion was "
        "recognized (preliminary allocation).",
        [
            (
                "JNJ",
                2025,
                "The Company acquired all the outstanding shares of Intra-Cellular’s common stock "
                "for $132.00 per share in an all-cash merger transaction for total consideration "
                "transferred of $14.5 billion.",
            ),
            ("JNJ", 2025, "Goodwill(2)\n2.9"),
        ],
        notes="Acquisition bridge: narrative sentence plus allocation table row.",
    ),
    q(
        "hm06",
        "multi_hop",
        "Which of Alphabet's reportable segments had an operating loss in 2025, and how large was it?",
        "Other Bets, with an operating loss of $7,515 million in 2025. Google Services ($139,404 "
        "million) and Google Cloud ($13,910 million) had operating income.",
        [
            (
                "GOOGL",
                2025,
                "Operating income (loss):\nGoogle Services\n$ 95,858 $ 121,263 $ 139,404\n"
                "Google Cloud 1,716 6,112 13,910\nOther Bets (4,095) (4,444) (7,515)",
            ),
        ],
        notes="Exception question over the segment profitability table.",
    ),
    q(
        "hm07",
        "multi_hop",
        "What share of Amazon's consolidated net sales in 2025 came from AWS?",
        "About 18.0%: AWS net sales were $128,725 million out of consolidated net sales of "
        "$716,924 million.",
        [
            ("AMZN", 2025, "AWS 107,556 128,725"),
            ("AMZN", 2025, "Consolidated $ 637,959 $ 716,924"),
        ],
        notes="Segment vs total; 128,725 / 716,924 = 17.96%.",
    ),
    q(
        "hm08",
        "multi_hop",
        "AMD completed its acquisition of ZT Systems in fiscal 2025. What was the total purchase "
        "consideration, and how much of it was allocated to goodwill?",
        "Total purchase consideration was $4,409 million ($4.4 billion), of which $208 million was "
        "allocated to goodwill.",
        [
            (
                "AMD",
                2025,
                "On March 31, 2025 (the Acquisition Date), the Company completed the acquisition of "
                "all issued and outstanding shares of ZT Systems, a provider of AI and "
                "general-purpose compute infrastructure for hyperscale computing companies, for a "
                "total purchase consideration of $4.4 billion.",
            ),
            ("AMD", 2025, "Goodwill 208\nTotal purchase consideration $ 4,409"),
        ],
        notes="Acquisition bridge.",
    ),
    q(
        "hm09",
        "multi_hop",
        "Which of Intel's operating segments reported an operating loss for 2025, and how large was "
        "that loss?",
        "Intel Foundry, with an operating loss of $10,318 million in 2025. CCG ($9,317 million), "
        "DCAI ($3,422 million) and All Other ($264 million) reported operating income.",
        [
            (
                "INTC",
                2025,
                "Year Ended (In Millions) Dec 27, 2025\nIntel Products\nCCG DCAI\nTotal Intel "
                "Products\nIntel Foundry\nAll Other\nCorporate Unallocated\nIntersegment "
                "Eliminations\nTotal Consolidated\nRevenue $ 32,228 $ 16,919 $ 49,147 $ 17,826 "
                "$ 3,563 $ — $ (17,683) $ 52,853\nCost of sales and operating expenses\n22,911 "
                "13,497 36,408 28,144 3,299 5,518 (18,302) 55,067\nOperating income (loss)\n"
                "$ 9,317 $ 3,422 $ 12,739 $ (10,318) $ 264 $ (5,518) $ 619 $ (2,214)",
            ),
        ],
        notes="Exception question; the span includes the column headers because the table is laid out in columns.",
    ),
    q(
        "hm10",
        "multi_hop",
        "NVIDIA's revenue grew in fiscal 2026. What was NVIDIA's Data Center revenue in fiscal 2026, "
        "and what did the filing say drove Data Center's year-on-year growth?",
        "Data Center revenue was $193,737 million in fiscal 2026, up 68% from a year ago; the filing "
        "says the growth was driven by the major platform shifts to accelerated computing and AI. "
        "Total revenue was $215.9 billion, up 65%.",
        [
            (
                "NVDA",
                2026,
                "Revenue for fiscal year 2026 was $215.9 billion, up 65% from a year ago.",
            ),
            (
                "NVDA",
                2026,
                "Data Center revenue for fiscal year 2026 was up 68% from a year ago. The strong "
                "year-on-year growth was driven by the major platform shifts – accelerated "
                "computing and AI.",
            ),
            ("NVDA", 2026, "Data Center $ 193,737 $ 115,186 $ 47,525"),
        ],
        notes="Cause lookup: MD&A narrative plus the end-market revenue table.",
    ),
    q(
        "hm11",
        "multi_hop",
        "Which of Meta's reportable segments had a loss from operations in 2025, how large was that "
        "loss, and what was Meta's consolidated income from operations in 2025?",
        "Reality Labs had a loss from operations of $19,193 million in 2025, while Family of Apps had "
        "income from operations of $102,469 million. Consolidated income from operations was "
        "$83,276 million.",
        [
            ("META", 2025, "Family of Apps $ 102,469 $ 87,109 $ 62,871 18 % 39 %"),
            ("META", 2025, "Reality Labs (19,193) (17,729) (16,120) (8) % (10) %"),
            ("META", 2025, "Income from operations 83,276 69,380 46,751"),
        ],
        notes="Exception question plus segment-to-consolidated bridge.",
    ),
    q(
        "hm12",
        "multi_hop",
        "Apple's total net sales grew in fiscal 2026. Which product categories grew, and by how much "
        "did each of them grow?",
        "Total net sales grew 15% to $478,834 million. iPhone net sales grew 21% to $254,098 million, "
        "Mac net sales grew 13% to $37,929 million, and Services net sales grew 13% to $123,301 "
        "million; iPad and Wearables, Home and Accessories were relatively flat.",
        [
            ("AAPL", 2026, "Total net sales $ 478,834 15 % $ 416,161 6 % $ 391,035"),
            ("AAPL", 2026, "iPhone $ 254,098 21 % $ 209,586 4 % $ 201,183"),
            ("AAPL", 2026, "Mac 37,929 13 % 33,708 12 % 29,984"),
            ("AAPL", 2026, "Services (1)\n123,301 13 % 109,158 14 % 96,169"),
        ],
        notes="Cause lookup over the MD&A net sales by category table.",
    ),
    # ================================================================ comparison (hc*)
    q(
        "hc01",
        "comparison",
        "Which company had higher total revenue in fiscal 2026, Apple or Microsoft, and by how much?",
        "Apple: total net sales of $478,834 million versus Microsoft's total revenue of $331,839 "
        "million, $146,995 million more.",
        [
            ("AAPL", 2026, "Total net sales 478,834 416,161 391,035"),
            ("MSFT", 2026, "Total revenue\n331,839\n281,724\n245,122"),
        ],
        notes="Revenue comparison across companies.",
    ),
    q(
        "hc02",
        "comparison",
        "Which company had higher income from operations in 2025, Alphabet or Meta?",
        "Alphabet, with income from operations of $129,039 million versus Meta's $83,276 million.",
        [
            ("GOOGL", 2025, "Income from operations 84,293 112,390 129,039"),
            ("META", 2025, "Income from operations 83,276 69,380 46,751"),
        ],
        notes="Operating income comparison.",
    ),
    q(
        "hc03",
        "comparison",
        "Which company had higher net income in 2025, Alphabet or Meta?",
        "Alphabet, with net income of $132,170 million versus Meta's $60,458 million.",
        [
            ("GOOGL", 2025, "Net income $ 73,795 $ 100,118 $ 132,170"),
            ("META", 2025, "Net income $ 60,458 $ 62,360 $ 39,098"),
        ],
        notes="Net income comparison.",
    ),
    q(
        "hc04",
        "comparison",
        "Which company spent more on research and development in fiscal 2026, Microsoft or NVIDIA?",
        "Microsoft spent more: research and development expense of $35,562 million, versus NVIDIA's "
        "$18,497 million.",
        [
            ("MSFT", 2026, "Research and development\n35,562\n32,488\n29,510"),
            ("NVDA", 2026, "Research and development 18,497 12,914 8,675"),
        ],
        notes="R&D comparison; Microsoft FY2026 ended June 30, 2026, NVIDIA FY2026 ended January 25, 2026.",
    ),
    q(
        "hc05",
        "comparison",
        "Which company spent more on purchases of property and equipment (capital expenditures) in "
        "2025, Alphabet or Meta?",
        "Alphabet spent more: purchases of property and equipment of $91,447 million, versus Meta's "
        "$69,691 million.",
        [
            ("GOOGL", 2025, "Purchases of property and equipment (32,251) (52,535) (91,447)"),
            ("META", 2025, "Purchases of property and equipment (69,691) (37,256) (27,045)"),
        ],
        notes="Capex comparison from cash-flow statement rows.",
    ),
    q(
        "hc06",
        "comparison",
        "Did Apple's total net sales growth accelerate or slow across fiscal 2024, fiscal 2025 and "
        "fiscal 2026?",
        "It accelerated: total net sales grew 2% in fiscal 2024 (to $391,035 million), 6% in fiscal "
        "2025 (to $416,161 million) and 15% in fiscal 2026 (to $478,834 million).",
        [
            ("AAPL", 2025, "Total net sales $ 416,161 6 % $ 391,035 2 % $ 383,285"),
            ("AAPL", 2026, "Total net sales $ 478,834 15 % $ 416,161 6 % $ 391,035"),
        ],
        notes="Same company across three years, direction of growth.",
    ),
    q(
        "hc07",
        "comparison",
        "Which company had the higher gross margin as a percentage of revenue in 2025, Coca-Cola or "
        "PepsiCo?",
        "Coca-Cola: gross profit of $29,544 million on net operating revenues of $47,941 million is "
        "about 61.6%, versus PepsiCo's gross profit of $50,859 million on net revenue of $93,925 "
        "million, about 54.1%.",
        [
            ("KO", 2025, "Net Operating Revenues $ 47,941 $ 47,061 $ 45,754"),
            ("KO", 2025, "Gross Profit 29,544 28,737 27,234"),
            ("PEP", 2025, "Net Revenue $ 93,925 $ 91,854 $ 91,471"),
            ("PEP", 2025, "Gross profit 50,859 50,110 49,590"),
        ],
        notes="Ratio comparison: 61.63% vs 54.15%.",
    ),
    q(
        "hc08",
        "comparison",
        "Which company had the higher operating margin in fiscal 2026, Apple or Microsoft?",
        "Microsoft: operating income of $155,237 million on revenue of $331,839 million is about "
        "46.8%, versus Apple's operating income of $158,063 million on net sales of $478,834 "
        "million, about 33.0%.",
        [
            ("MSFT", 2026, "Total revenue\n331,839\n281,724\n245,122"),
            ("MSFT", 2026, "Operating income\n155,237\n128,528\n109,433"),
            ("AAPL", 2026, "Total net sales 478,834 416,161 391,035"),
            ("AAPL", 2026, "Operating income 158,063 133,050 123,216"),
        ],
        notes="Ratio comparison: 46.78% vs 33.01%. Apple has higher operating income but lower margin.",
    ),
    q(
        "hc09",
        "comparison",
        "Which company spent a larger share of its revenue on research and development in 2025, "
        "Alphabet or Meta?",
        "Meta: research and development of $57,372 million was about 28.5% of revenue of $200,966 "
        "million, versus Alphabet's $61,087 million, about 15.2% of revenue of $402,836 million.",
        [
            ("META", 2025, "Revenue $ 200,966 $ 164,501 $ 134,902"),
            ("META", 2025, "Research and development 57,372 43,873 38,483"),
            ("GOOGL", 2025, "Revenues $ 307,394 $ 350,018 $ 402,836"),
            ("GOOGL", 2025, "Research and development 45,427 49,326 61,087"),
        ],
        notes="Ratio comparison: 28.55% vs 15.16%. Alphabet spends more in dollars but less as a share.",
    ),
    q(
        "hc10",
        "comparison",
        "In fiscal 2026, which of Microsoft's segments grew revenue faster, Productivity and Business "
        "Processes or Intelligent Cloud?",
        "Intelligent Cloud grew faster: revenue rose 30% to $137,791 million from $106,265 million, "
        "while Productivity and Business Processes revenue rose 16% to $139,996 million from "
        "$120,810 million.",
        [
            (
                "MSFT",
                2026,
                "Productivity and Business Processes\nRevenue\n$\n139,996\n$\n120,810\n16%",
            ),
            ("MSFT", 2026, "Intelligent Cloud\nRevenue\n$\n137,791\n$\n106,265\n30%"),
        ],
        notes="Segment comparison within one company.",
    ),
    q(
        "hc11",
        "comparison",
        "Which of AMD's reportable segments grew revenue faster in 2025, Data Center or Client and "
        "Gaming, and what was AMD's total net revenue growth?",
        "Client and Gaming grew faster: revenue rose about 51% to $14,550 million from $9,649 "
        "million, while Data Center revenue rose about 32% to $16,635 million from $12,579 million. "
        "Total net revenue rose about 34% to $34,639 million from $25,785 million.",
        [
            ("AMD", 2025, "Data Center $ 16,635 $ 12,579 $ 6,496"),
            ("AMD", 2025, "Total Client and Gaming 14,550 9,649 10,863"),
            ("AMD", 2025, "Total net revenue $ 34,639 $ 25,785 $ 22,680"),
        ],
        notes="Segment comparison; growth rates computed: 50.8% vs 32.2%, total 34.3%.",
    ),
    q(
        "hc12",
        "comparison",
        "Was Alphabet's operating margin in 2025 higher than, lower than, or about the same as in 2024?",
        "About the same: income from operations of $129,039 million on revenues of $402,836 million "
        "in 2025 is about 32.0%, and $112,390 million on revenues of $350,018 million in 2024 is "
        "also about 32.1%.",
        [
            ("GOOGL", 2025, "Revenues $ 307,394 $ 350,018 $ 402,836"),
            ("GOOGL", 2025, "Income from operations 84,293 112,390 129,039"),
        ],
        notes="Near-tie to test hedging: 32.03% vs 32.11%.",
    ),
    q(
        "hc13",
        "comparison",
        "Which was larger, NVIDIA's revenue for fiscal 2026 (year ended January 25, 2026) or "
        "Walmart's total revenues for fiscal 2026 (year ended January 31, 2026)?",
        "Walmart's: total revenues of $713,163 million, versus NVIDIA's revenue of $215,938 million.",
        [
            ("NVDA", 2026, "Revenue $ 215,938 $ 130,497 $ 60,922"),
            ("WMT", 2026, "Total revenues 713,163 680,985 648,125"),
        ],
        notes="Different fiscal calendars; both fiscal 2026 years end in late January 2026.",
    ),
    # ================================================================ unanswerable (hu*)
    q(
        "hu01",
        "unanswerable",
        "Which company had higher total revenue in 2025, Chevron or Exxon Mobil?",
        "Not answerable: Exxon Mobil is not in the indexed corpus, so the comparison cannot be made.",
        tickers=["CVX", "XOM"],
        years=[2025],
        notes="Comparison with one company outside the corpus.",
    ),
    q(
        "hu02",
        "unanswerable",
        "Which company had the higher gross margin in fiscal 2026, Walmart or Target?",
        "Not answerable: Target is not in the indexed corpus, so the comparison cannot be made.",
        tickers=["WMT", "TGT"],
        years=[2026],
        notes="Comparison with one company outside the corpus.",
    ),
    q(
        "hu03",
        "unanswerable",
        "Did PepsiCo or Keurig Dr Pepper have the higher operating margin in 2025?",
        "Not answerable: Keurig Dr Pepper is not in the indexed corpus, so the comparison cannot be made.",
        tickers=["PEP", "KDP"],
        years=[2025],
        notes="Comparison with one company outside the corpus.",
    ),
]
