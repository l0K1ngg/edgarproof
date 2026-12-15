"""Human-written source of the golden evaluation set.

Every answerable question cites one or more verbatim quotes from a specific filing
(ticker + fiscal year as labelled by the company). eval/build_golden.py locates each
quote in data/filings/<accession>.txt, records the character span and the 10-K Item,
and fails if a quote cannot be found. Unanswerable questions are traps: companies not
in the corpus, future periods, facts 10-Ks do not disclose, and false premises.

Numbers in reference answers are copied from the quoted text, never from memory.
"""

from __future__ import annotations

from typing import Any

# (ticker, fiscal_year, quote[, occurrence]) ; occurrence picks the n-th match (default 0)
Ev = tuple[Any, ...]


def q(
    qid: str,
    qtype: str,
    question: str,
    answer: str,
    evidence: list[Ev] | None = None,
    tickers: list[str] | None = None,
    years: list[int] | None = None,
) -> dict[str, Any]:
    return {
        "id": qid,
        "type": qtype,
        "question": question,
        "answer": answer,
        "evidence": evidence or [],
        "tickers": tickers,
        "years": years,
    }


QUESTIONS: list[dict[str, Any]] = [
    # ---------------------------------------------------------------- single-hop facts
    q(
        "s01",
        "single_hop",
        "How many full-time equivalent employees did Apple have at the end of fiscal 2025?",
        "Approximately 166,000 full-time equivalent employees as of September 27, 2025.",
        [
            (
                "AAPL",
                2025,
                "As of September 27, 2025, the Company had approximately 166,000 full-time equivalent employees.",
            )
        ],
    ),
    q(
        "s02",
        "single_hop",
        "How many people did Microsoft employ full-time as of June 30, 2025, and how were they split between the U.S. and internationally?",
        "About 228,000 full-time: 125,000 in the U.S. and 103,000 internationally.",
        [
            (
                "MSFT",
                2025,
                "As of June 30, 2025, we employed approximately 228,000 people on a full-time basis, 125,000 in the U.S. and 103,000 internationally.",
            )
        ],
    ),
    q(
        "s03",
        "single_hop",
        "How many of NVIDIA's employees were engaged in research and development at the end of fiscal year 2025?",
        "27,100 of approximately 36,000 employees were in research and development.",
        [
            (
                "NVDA",
                2025,
                "As of the end of fiscal year 2025, we had approximately 36,000 employees in 38 countries; 27,100 were engaged in research and development",
            )
        ],
    ),
    q(
        "s04",
        "single_hop",
        "How many full-time and part-time employees did Amazon have at the end of 2024?",
        "Approximately 1,556,000 full-time and part-time employees as of December 31, 2024.",
        [
            (
                "AMZN",
                2024,
                "As of December 31, 2024, we employed approximately 1,556,000 full-time and part-time employees.",
            )
        ],
    ),
    q(
        "s05",
        "single_hop",
        "What was Meta's headcount at the end of 2024?",
        "74,067 as of December 31, 2024, up 10% year-over-year.",
        [
            (
                "META",
                2024,
                "Headcount was 74,067 as of December 31, 2024, an increase of 10% year-over-year.",
            )
        ],
    ),
    q(
        "s06",
        "single_hop",
        "How much did Microsoft Cloud revenue grow in fiscal year 2025?",
        "Microsoft Cloud revenue increased 23% to $168.9 billion.",
        [("MSFT", 2025, "Microsoft Cloud revenue increased 23% to $168.9 billion.")],
    ),
    q(
        "s07",
        "single_hop",
        "What was NVIDIA's total revenue for fiscal year 2025 and its growth rate?",
        "$130.5 billion, up 114% from a year ago.",
        [
            (
                "NVDA",
                2025,
                "Revenue for fiscal year 2025 was $130.5 billion, up 114% from a year ago.",
            )
        ],
    ),
    q(
        "s08",
        "single_hop",
        "How many consumer vehicles did Tesla produce and deliver in 2024?",
        "It produced approximately 1,773,000 and delivered approximately 1,789,000 consumer vehicles.",
        [
            (
                "TSLA",
                2024,
                "In 2024, we produced approximately 1,773,000 consumer vehicles and delivered approximately 1,789,000 consumer vehicles.",
            )
        ],
    ),
    q(
        "s09",
        "single_hop",
        "How many paid memberships did Netflix report at the end of 2024?",
        "301,626 thousand (about 301.6 million) paid memberships at end of period, up 16%.",
        [("NFLX", 2024, "Paid memberships at end of period (2) 301,626 260,276 230,747 16 %")],
    ),
    q(
        "s10",
        "single_hop",
        "By how much did Google Cloud revenues increase from 2023 to 2024, and what drove it?",
        "They increased $10.1 billion, primarily driven by growth in Google Cloud Platform, largely from infrastructure services.",
        [
            (
                "GOOGL",
                2024,
                "Google Cloud revenues increased $10.1 billion from 2023 to 2024 primarily driven by growth in Google Cloud Platform largely from infrastructure services.",
            )
        ],
    ),
    q(
        "s11",
        "single_hop",
        "What was Meta's Family daily active people (DAP) figure for December 2024?",
        "3.35 billion on average for December 2024, an increase of 5% year-over-year.",
        [
            (
                "META",
                2024,
                "Family daily active people (DAP) was 3.35 billion on average for December 2024, an increase of 5% year-over-year.",
            )
        ],
    ),
    q(
        "s12",
        "single_hop",
        "How did Coca-Cola's unit case volume in Latin America change in 2024?",
        "It increased 3%, including 5% growth in Trademark Coca-Cola and 2% growth in water, sports, coffee and tea, partly offset by a 1% decline in sparkling flavors.",
        [
            (
                "KO",
                2024,
                "In Latin America, unit case volume increased 3%, which included 5% growth in Trademark Coca-Cola and 2% growth in water, sports, coffee and tea, partially offset by a 1% decline in sparkling flavors.",
            )
        ],
    ),
    q(
        "s13",
        "single_hop",
        "What were Apple's total net sales in fiscal 2025?",
        "$416,161 million, up 6% from $391,035 million in fiscal 2024.",
        [("AAPL", 2025, "Total net sales $ 416,161 6 % $ 391,035 2 % $ 383,285")],
    ),
    q(
        "s14",
        "single_hop",
        "Who leads Apple's management of cybersecurity risk according to its fiscal 2025 10-K?",
        "Apple's management, led by its Head of Corporate Information Security, has overall responsibility for cybersecurity risk.",
        [
            (
                "AAPL",
                2025,
                "The Company’s management, led by its Head of Corporate Information Security, has overall responsibility for identifying, assessing and managing any material risks from cybersecurity threats.",
            )
        ],
    ),
    q(
        "s15",
        "single_hop",
        "Where is Coca-Cola's worldwide headquarters?",
        "On a 35-acre complex in Atlanta, Georgia.",
        [
            (
                "KO",
                2024,
                "Our worldwide headquarters is located on a 35-acre complex in Atlanta, Georgia.",
            )
        ],
    ),
    q(
        "s16",
        "single_hop",
        "Where is Tesla's Gigafactory Berlin-Brandenburg located, and does Tesla own or lease it?",
        "Grunheide, Germany; it is owned.",
        [("TSLA", 2024, "Gigafactory Berlin-Brandenburg Grunheide, Germany Owned")],
    ),
    q(
        "s17",
        "single_hop",
        "By how much did Meta's Reality Labs loss from operations increase in 2024?",
        "It increased $1.61 billion, or 10%, compared to 2023.",
        [
            (
                "META",
                2024,
                "RL loss from operations in 2024 increased $1.61 billion, or 10%, compared to 2023",
            )
        ],
    ),
    q(
        "s18",
        "single_hop",
        "When did NVIDIA begin shipping production systems of the Blackwell architecture?",
        "In the fourth quarter of fiscal year 2025.",
        [
            (
                "NVDA",
                2025,
                "We began shipping production systems of the Blackwell architecture in the fourth quarter of fiscal year 2025.",
            )
        ],
    ),
    q(
        "s19",
        "single_hop",
        "What share of the world's daily beverage servings do Coca-Cola's trademarked beverages account for?",
        "2.2 billion of the estimated 65 billion servings of all beverages consumed worldwide every day.",
        [
            (
                "KO",
                2024,
                "Beverages bearing trademarks owned by or licensed to the Company account for 2.2 billion of the estimated 65 billion servings of all beverages consumed worldwide every day.",
            )
        ],
    ),
    q(
        "s20",
        "single_hop",
        "Into which business segments is Johnson & Johnson organized?",
        "Two segments: Innovative Medicine and MedTech.",
        [
            (
                "JNJ",
                2024,
                "The Company is organized into two business segments: Innovative Medicine and MedTech.",
            )
        ],
    ),
    q(
        "s21",
        "single_hop",
        "What are Amazon's operating segments?",
        "Three segments: North America, International, and AWS.",
        [
            (
                "AMZN",
                2024,
                "We have organized our operations into three segments: North America, International",
            )
        ],
    ),
    q(
        "s22",
        "single_hop",
        "When did Pfizer acquire Seagen?",
        "In December 2023.",
        [("PFE", 2024, "Seagen (which we acquired in December 2023)")],
    ),
    q(
        "s23",
        "single_hop",
        "What drove demand in AMD's Data Center segment in 2024?",
        "Very strong demand for Data Center AI accelerators, led by large hyperscale cloud customers deploying AMD Instinct MI300X GPU accelerators.",
        [
            (
                "AMD",
                2024,
                "The demand for our Data Center AI accelerator products was very strong led by large hyperscale cloud customers deploying our AMD Instinct MI300X GPU accelerators.",
            )
        ],
    ),
    q(
        "s24",
        "single_hop",
        "How many employees did Alphabet have at the end of 2024?",
        "183,323 employees as of December 31, 2024.",
        [("GOOGL", 2024, "As of December 31, 2024, Alphabet had 183,323 employees.")],
    ),
    q(
        "s25",
        "single_hop",
        "What was NVIDIA's revenue for fiscal year 2026?",
        "$215.9 billion, up 65% from a year ago.",
        [
            (
                "NVDA",
                2026,
                "Revenue for fiscal year 2026 was $215.9 billion, up 65% from a year ago.",
            )
        ],
    ),
    q(
        "s26",
        "single_hop",
        "When did Microsoft announce the third phase of its OpenAI strategic partnership?",
        "In January 2023.",
        [
            (
                "MSFT",
                2025,
                "In January 2023 we announced the third phase of our OpenAI strategic partnership.",
            )
        ],
    ),
    # ---------------------------------------------------------------- multi-hop / cross-section
    q(
        "m01",
        "multi_hop",
        "Where is Netflix headquartered, and how many full-time employees did it have at the end of 2024?",
        "Los Gatos, California; approximately 14,000 full-time employees as of December 31, 2024.",
        [
            (
                "NFLX",
                2024,
                "Los Gatos, California, which is the location of our corporate headquarters",
            ),
            (
                "NFLX",
                2024,
                "As of December 31, 2024, we had approximately 14,000 full-time employees.",
            ),
        ],
    ),
    q(
        "m02",
        "multi_hop",
        "How many consumer vehicles did Tesla deliver in 2024, and what was its worldwide employee headcount at year end?",
        "Approximately 1,789,000 vehicles delivered; headcount of 125,665 as of December 31, 2024.",
        [
            ("TSLA", 2024, "delivered approximately 1,789,000 consumer vehicles"),
            (
                "TSLA",
                2024,
                "As of December 31, 2024, our employee headcount worldwide was 125,665.",
            ),
        ],
    ),
    q(
        "m03",
        "multi_hop",
        "What does Meta's Reality Labs segment include, and how did its operating loss change in 2024?",
        "RL includes virtual, augmented and mixed reality consumer hardware, software and content; its loss from operations increased $1.61 billion (10%) versus 2023.",
        [
            (
                "META",
                2024,
                "RL includes our virtual, augmented, and mixed reality related consumer hardware, software, and content.",
            ),
            (
                "META",
                2024,
                "RL loss from operations in 2024 increased $1.61 billion, or 10%, compared to 2023",
            ),
        ],
    ),
    q(
        "m04",
        "multi_hop",
        "What was NVIDIA's fiscal 2025 revenue, and how many employees did it have at the end of that fiscal year?",
        "$130.5 billion (up 114%); approximately 36,000 employees in 38 countries.",
        [
            (
                "NVDA",
                2025,
                "Revenue for fiscal year 2025 was $130.5 billion, up 114% from a year ago.",
            ),
            (
                "NVDA",
                2025,
                "As of the end of fiscal year 2025, we had approximately 36,000 employees in 38 countries",
            ),
        ],
    ),
    q(
        "m05",
        "multi_hop",
        "Where is Coca-Cola headquartered and how many of the world's daily beverage servings carry its trademarks?",
        "Atlanta, Georgia (35-acre complex); 2.2 billion of an estimated 65 billion daily servings.",
        [
            (
                "KO",
                2024,
                "Our worldwide headquarters is located on a 35-acre complex in Atlanta, Georgia.",
            ),
            (
                "KO",
                2024,
                "account for 2.2 billion of the estimated 65 billion servings of all beverages consumed worldwide every day.",
            ),
        ],
    ),
    q(
        "m06",
        "multi_hop",
        "In Apple's fiscal 2025 10-K, who leads cybersecurity risk management and how many employees did the company have?",
        "Management led by the Head of Corporate Information Security; approximately 166,000 full-time equivalent employees.",
        [
            (
                "AAPL",
                2025,
                "The Company’s management, led by its Head of Corporate Information Security, has overall responsibility",
            ),
            ("AAPL", 2025, "the Company had approximately 166,000 full-time equivalent employees."),
        ],
    ),
    q(
        "m07",
        "multi_hop",
        "In fiscal 2025, how large was Microsoft Cloud revenue and how many people did Microsoft employ full-time?",
        "Microsoft Cloud revenue was $168.9 billion (up 23%); about 228,000 full-time employees as of June 30, 2025.",
        [
            ("MSFT", 2025, "Microsoft Cloud revenue increased 23% to $168.9 billion."),
            (
                "MSFT",
                2025,
                "As of June 30, 2025, we employed approximately 228,000 people on a full-time basis",
            ),
        ],
    ),
    q(
        "m08",
        "multi_hop",
        "Which AMD product drove Data Center demand in 2024, and how many employees did AMD have at year end?",
        "AMD Instinct MI300X GPU accelerators deployed by hyperscale cloud customers; approximately 28,000 employees as of December 28, 2024.",
        [
            ("AMD", 2024, "deploying our AMD Instinct MI300X GPU accelerators."),
            (
                "AMD",
                2024,
                "As of December 28, 2024, we had approximately 28,000 employees in our global workforce.",
            ),
        ],
    ),
    q(
        "m09",
        "multi_hop",
        "When did NVIDIA start shipping Blackwell production systems, and how many of its employees worked in R&D at the end of that fiscal year?",
        "Q4 of fiscal 2025; 27,100 employees were in research and development.",
        [
            (
                "NVDA",
                2025,
                "We began shipping production systems of the Blackwell architecture in the fourth quarter of fiscal year 2025.",
            ),
            ("NVDA", 2025, "27,100 were engaged in research and development"),
        ],
    ),
    q(
        "m10",
        "multi_hop",
        "Where is Tesla's Gigafactory Texas, and how many vehicles did Tesla produce in 2024?",
        "Austin, Texas (owned); approximately 1,773,000 consumer vehicles produced.",
        [
            ("TSLA", 2024, "Gigafactory Texas Austin, Texas Owned"),
            ("TSLA", 2024, "In 2024, we produced approximately 1,773,000 consumer vehicles"),
        ],
    ),
    q(
        "m11",
        "multi_hop",
        "How many employees did Alphabet have at the end of 2024, and how much did Google Cloud revenues grow that year?",
        "183,323 employees; Google Cloud revenues increased $10.1 billion from 2023 to 2024.",
        [
            ("GOOGL", 2024, "As of December 31, 2024, Alphabet had 183,323 employees."),
            ("GOOGL", 2024, "Google Cloud revenues increased $10.1 billion from 2023 to 2024"),
        ],
    ),
    q(
        "m12",
        "multi_hop",
        "In Meta's 2024 10-K, what were the year-end headcount and the December 2024 Family daily active people?",
        "Headcount 74,067; DAP 3.35 billion on average for December 2024.",
        [
            ("META", 2024, "Headcount was 74,067 as of December 31, 2024"),
            (
                "META",
                2024,
                "Family daily active people (DAP) was 3.35 billion on average for December 2024",
            ),
        ],
    ),
    q(
        "m13",
        "multi_hop",
        "How many employees does Johnson & Johnson have and into which segments is it organized (2024 10-K)?",
        "Approximately 138,100 employees; two segments, Innovative Medicine and MedTech.",
        [
            ("JNJ", 2024, "have approximately 138,100 employees worldwide"),
            (
                "JNJ",
                2024,
                "The Company is organized into two business segments: Innovative Medicine and MedTech.",
            ),
        ],
    ),
    # ---------------------------------------------------------------- comparison (cross-year / cross-company)
    q(
        "c01",
        "comparison",
        "How did Apple's full-time equivalent employee count change between fiscal 2024 and fiscal 2025?",
        "It rose from approximately 164,000 (September 28, 2024) to approximately 166,000 (September 27, 2025).",
        [
            (
                "AAPL",
                2024,
                "As of September 28, 2024, the Company had approximately 164,000 full-time equivalent employees.",
            ),
            (
                "AAPL",
                2025,
                "As of September 27, 2025, the Company had approximately 166,000 full-time equivalent employees.",
            ),
        ],
    ),
    q(
        "c02",
        "comparison",
        "How did Microsoft's U.S. full-time headcount change from June 30, 2024 to June 30, 2025?",
        "It decreased from 126,000 to 125,000 (total stayed about 228,000).",
        [
            (
                "MSFT",
                2024,
                "As of June 30, 2024, we employed approximately 228,000 people on a full-time basis, 126,000 in the U.S. and 102,000 internationally.",
            ),
            (
                "MSFT",
                2025,
                "As of June 30, 2025, we employed approximately 228,000 people on a full-time basis, 125,000 in the U.S. and 103,000 internationally.",
            ),
        ],
    ),
    q(
        "c03",
        "comparison",
        "How did NVIDIA's employee count evolve from fiscal 2024 through fiscal 2026?",
        "About 29,600 (FY2024, 36 countries) to about 36,000 (FY2025) to about 42,000 (FY2026, 38 countries).",
        [
            (
                "NVDA",
                2024,
                "As of the end of fiscal year 2024, we had approximately 29,600 employees in 36 countries",
            ),
            (
                "NVDA",
                2025,
                "As of the end of fiscal year 2025, we had approximately 36,000 employees in 38 countries",
            ),
            (
                "NVDA",
                2026,
                "As of the end of fiscal year 2026, we had approximately 42,000 employees in 38 countries",
            ),
        ],
    ),
    q(
        "c04",
        "comparison",
        "How did Amazon's total employee count change from the end of 2023 to the end of 2024?",
        "From approximately 1,525,000 to approximately 1,556,000.",
        [
            (
                "AMZN",
                2023,
                "As of December 31, 2023, we employed approximately 1,525,000 full-time and part-time employees.",
            ),
            (
                "AMZN",
                2024,
                "As of December 31, 2024, we employed approximately 1,556,000 full-time and part-time employees.",
            ),
        ],
    ),
    q(
        "c05",
        "comparison",
        "How did Meta's headcount change from 2023 to 2025?",
        "67,317 at end of 2023 (down 22%), 74,067 at end of 2024 (up 10%), 78,865 at end of 2025 (up 6%).",
        [
            (
                "META",
                2023,
                "Headcount was 67,317 as of December 31, 2023, a decrease of 22% year-over-year.",
            ),
            (
                "META",
                2024,
                "Headcount was 74,067 as of December 31, 2024, an increase of 10% year-over-year.",
            ),
            (
                "META",
                2025,
                "Headcount was 78,865 as of December 31, 2025, an increase of 6% year-over-year.",
            ),
        ],
    ),
    q(
        "c06",
        "comparison",
        "Did Tesla deliver more consumer vehicles in 2025 than in 2024?",
        "No. About 1,789,000 in 2024 versus about 1.64 million in 2025.",
        [
            ("TSLA", 2024, "delivered approximately 1,789,000 consumer vehicles"),
            (
                "TSLA",
                2025,
                "In 2025, we produced approximately 1.66 million consumer vehicles and delivered approximately 1.64 million consumer vehicles.",
            ),
        ],
    ),
    q(
        "c07",
        "comparison",
        "How did Tesla's worldwide employee headcount change between the end of 2023 and the end of 2024?",
        "It fell from 140,473 to 125,665.",
        [
            (
                "TSLA",
                2023,
                "As of December 31, 2023, our employee headcount worldwide was 140,473.",
            ),
            (
                "TSLA",
                2024,
                "As of December 31, 2024, our employee headcount worldwide was 125,665.",
            ),
        ],
    ),
    q(
        "c08",
        "comparison",
        "How did Netflix's full-time employee count change from 2023 to 2024?",
        "From approximately 13,000 to approximately 14,000.",
        [
            (
                "NFLX",
                2023,
                "As of December 31, 2023, we had approximately 13,000 full-time employees.",
            ),
            (
                "NFLX",
                2024,
                "As of December 31, 2024, we had approximately 14,000 full-time employees.",
            ),
        ],
    ),
    q(
        "c09",
        "comparison",
        "How did Johnson & Johnson's employee count change between its 2023 and 2024 10-Ks?",
        "From approximately 131,900 to approximately 138,100.",
        [
            ("JNJ", 2023, "have approximately 131,900 employees worldwide"),
            ("JNJ", 2024, "have approximately 138,100 employees worldwide"),
        ],
    ),
    q(
        "c10",
        "comparison",
        "How did AMD's global workforce change from the end of 2023 to the end of 2024?",
        "From approximately 26,000 to approximately 28,000 employees.",
        [
            (
                "AMD",
                2023,
                "As of December 30, 2023, we had approximately 26,000 employees in our global workforce.",
            ),
            (
                "AMD",
                2024,
                "As of December 28, 2024, we had approximately 28,000 employees in our global workforce.",
            ),
        ],
    ),
    q(
        "c11",
        "comparison",
        "How many more employees did Alphabet have at the end of 2025 than at the end of 2024?",
        "7,497 more: 190,820 versus 183,323.",
        [
            ("GOOGL", 2024, "As of December 31, 2024, Alphabet had 183,323 employees."),
            ("GOOGL", 2025, "As of December 31, 2025, Alphabet had 190,820 employees."),
        ],
    ),
    q(
        "c12",
        "comparison",
        "At the end of 2024, which had more employees, Alphabet or Meta, and by how much?",
        "Alphabet: 183,323 versus Meta's 74,067 (109,256 more).",
        [
            ("GOOGL", 2024, "As of December 31, 2024, Alphabet had 183,323 employees."),
            ("META", 2024, "Headcount was 74,067 as of December 31, 2024"),
        ],
    ),
    q(
        "c13",
        "comparison",
        "Compare the workforce of AMD at the end of 2024 with NVIDIA's at the end of its fiscal 2025.",
        "AMD had approximately 28,000 employees; NVIDIA approximately 36,000.",
        [
            (
                "AMD",
                2024,
                "As of December 28, 2024, we had approximately 28,000 employees in our global workforce.",
            ),
            (
                "NVDA",
                2025,
                "As of the end of fiscal year 2025, we had approximately 36,000 employees in 38 countries",
            ),
        ],
    ),
    q(
        "c14",
        "comparison",
        "Which company had more full-time employees in fiscal 2025, Apple or Microsoft?",
        "Microsoft, with approximately 228,000 versus Apple's approximately 166,000 full-time equivalents.",
        [
            ("AAPL", 2025, "the Company had approximately 166,000 full-time equivalent employees."),
            (
                "MSFT",
                2025,
                "As of June 30, 2025, we employed approximately 228,000 people on a full-time basis",
            ),
        ],
    ),
    q(
        "c15",
        "comparison",
        "How did NVIDIA's revenue growth rate in fiscal 2026 compare with fiscal 2025?",
        "Growth slowed from 114% ($130.5 billion in FY2025) to 65% ($215.9 billion in FY2026).",
        [
            (
                "NVDA",
                2025,
                "Revenue for fiscal year 2025 was $130.5 billion, up 114% from a year ago.",
            ),
            (
                "NVDA",
                2026,
                "Revenue for fiscal year 2026 was $215.9 billion, up 65% from a year ago.",
            ),
        ],
    ),
    q(
        "c16",
        "comparison",
        "How did Microsoft's total full-time headcount change between June 30, 2025 and June 30, 2026?",
        "It fell from approximately 228,000 to approximately 223,000.",
        [
            (
                "MSFT",
                2025,
                "As of June 30, 2025, we employed approximately 228,000 people on a full-time basis",
            ),
            (
                "MSFT",
                2026,
                "As of June 30, 2026, we employed approximately 223,000 people on a full-time basis",
            ),
        ],
    ),
    # ---------------------------------------------------------------- unanswerable / traps
    q(
        "u01",
        "unanswerable",
        "What were Apple's total net sales in fiscal year 2028?",
        "Not answerable: the corpus contains no fiscal 2028 filing.",
        tickers=["AAPL"],
        years=[2028],
    ),
    q(
        "u02",
        "unanswerable",
        "How many iPhone units did Apple sell in fiscal 2025?",
        "Not answerable: the 10-K reports iPhone net sales in dollars, not unit volumes.",
        tickers=["AAPL"],
        years=[2025],
    ),
    q(
        "u03",
        "unanswerable",
        "Why did Netflix relocate its corporate headquarters to Austin, Texas in 2024?",
        "False premise: Netflix's corporate headquarters is in Los Gatos, California.",
        tickers=["NFLX"],
        years=[2024],
    ),
    q(
        "u04",
        "unanswerable",
        "What was Exxon Mobil's total oil-equivalent production in 2024?",
        "Not answerable: Exxon Mobil is not in the indexed corpus.",
        tickers=["XOM"],
        years=[2024],
    ),
    q(
        "u05",
        "unanswerable",
        "What was Berkshire Hathaway's insurance float at the end of 2024?",
        "Not answerable: Berkshire Hathaway is not in the indexed corpus.",
        tickers=["BRK-B"],
        years=[2024],
    ),
    q(
        "u06",
        "unanswerable",
        "How many daily active users did Instagram alone have in December 2024?",
        "Not answerable: Meta reports daily active people across its Family of Apps, not per app.",
        tickers=["META"],
        years=[2024],
    ),
    q(
        "u07",
        "unanswerable",
        "How much revenue did Tesla's Gigafactory in India generate in 2024?",
        "False premise: Tesla's listed manufacturing facilities do not include a Gigafactory in India.",
        tickers=["TSLA"],
        years=[2024],
    ),
    q(
        "u08",
        "unanswerable",
        "How much did Coca-Cola pay to acquire PepsiCo?",
        "False premise: Coca-Cola has not acquired PepsiCo.",
        tickers=["KO"],
    ),
    q(
        "u09",
        "unanswerable",
        "What was NVIDIA's revenue for fiscal year 2027?",
        "Not answerable: the corpus contains no fiscal 2027 filing.",
        tickers=["NVDA"],
        years=[2027],
    ),
    q(
        "u10",
        "unanswerable",
        "What was Satya Nadella's total compensation for fiscal 2025 according to Microsoft's 10-K?",
        "Not answerable from the 10-K: executive compensation (Item 11) is incorporated by reference from the proxy statement.",
        tickers=["MSFT"],
        years=[2025],
    ),
    q(
        "u11",
        "unanswerable",
        "How many employees did JPMorgan Chase have at the end of 2024?",
        "Not answerable: JPMorgan Chase is not in the indexed corpus.",
        tickers=["JPM"],
        years=[2024],
    ),
    q(
        "u12",
        "unanswerable",
        "How large was the operating profit of Meta's Reality Labs segment in 2024?",
        "False premise: Reality Labs reported a loss from operations in 2024, which increased by $1.61 billion.",
        tickers=["META"],
        years=[2024],
    ),
    # ---------------------------------------------------------------- additional companies
    q(
        "s27",
        "single_hop",
        "Approximately how many associates did Walmart have as of January 31, 2025?",
        "Approximately 2.1 million associates.",
        [("WMT", 2025, "approximately 2.1 million associates as of January 31, 2025")],
    ),
    q(
        "s28",
        "single_hop",
        "How many warehouses did Costco operate worldwide at the end of fiscal 2025, and how does that compare with the two prior year ends?",
        "914 at August 31, 2025, versus 890 at September 1, 2024 and 861 at September 3, 2023.",
        [
            (
                "COST",
                2025,
                "Costco operated 914, 890, and 861 warehouses worldwide at August 31, 2025, September 1, 2024, and September 3, 2023.",
            )
        ],
    ),
    q(
        "s29",
        "single_hop",
        "How many people did Disney employ as of fiscal year end 2025?",
        "Approximately 231,000 people.",
        [
            (
                "DIS",
                2025,
                "The Company employed approximately 231,000 people as of fiscal year end 2025",
            )
        ],
    ),
    q(
        "s30",
        "single_hop",
        "What share of PepsiCo's consolidated net revenue came from its operations in Russia in 2024?",
        "4% of consolidated net revenue (the same as in 2023).",
        [
            (
                "PEP",
                2024,
                "Our operations in Russia accounted for 4% of our consolidated net revenue for each of the years ended December 28, 2024 and December 30, 2023.",
            )
        ],
    ),
    q(
        "s31",
        "single_hop",
        "How do Pfizer and BioNTech share development costs for Comirnaty?",
        "They share the costs of development for the Comirnaty program equally.",
        [
            (
                "PFE",
                2024,
                "Pfizer and BioNTech equally share the costs of development for the Comirnaty program.",
            )
        ],
    ),
    q(
        "s32",
        "single_hop",
        "What were the largest additions to Chevron's proved reserves in 2025?",
        "The acquisition of Hess Corporation, plus extensions and discoveries in Permian Basin shale and tight assets and project approvals in Australia and Guyana.",
        [
            (
                "CVX",
                2025,
                "The largest additions were from the acquisition of Hess Corporation (Hess) and extensions and discoveries in shale and tight assets in the Permian Basin, and project approvals in Australia and Guyana.",
            )
        ],
    ),
    q(
        "s33",
        "single_hop",
        "How many employees did Costco have at the end of fiscal 2025?",
        "341,000 employees worldwide.",
        [("COST", 2025, "At the end of 2025, we employed 341,000 employees worldwide.")],
    ),
    q(
        "m14",
        "multi_hop",
        "At the end of fiscal 2025, how many warehouses did Costco operate and how many employees did it have?",
        "914 warehouses (August 31, 2025) and 341,000 employees worldwide.",
        [
            (
                "COST",
                2025,
                "Costco operated 914, 890, and 861 warehouses worldwide at August 31, 2025",
            ),
            ("COST", 2025, "At the end of 2025, we employed 341,000 employees worldwide."),
        ],
    ),
    q(
        "c17",
        "comparison",
        "How did NIKE's worldwide employee count change from May 31, 2024 to May 31, 2025?",
        "It decreased from approximately 79,400 to approximately 77,800.",
        [
            ("NKE", 2024, "As of May 31, 2024, we had approximately 79,400 employees worldwide"),
            ("NKE", 2025, "As of May 31, 2025, we had approximately 77,800 employees worldwide"),
        ],
    ),
    q(
        "c18",
        "comparison",
        "How did Disney's headcount change between fiscal 2024 and fiscal 2025 year ends?",
        "From approximately 233,000 (September 28, 2024) to approximately 231,000 (fiscal year end 2025).",
        [
            (
                "DIS",
                2024,
                "The Company employed approximately 233,000 people as of September 28, 2024",
            ),
            (
                "DIS",
                2025,
                "The Company employed approximately 231,000 people as of fiscal year end 2025",
            ),
        ],
    ),
    q(
        "c19",
        "comparison",
        "Compare the workforce of Costco at the end of fiscal 2025 with Walmart's associates as of January 31, 2025.",
        "Costco: 341,000 employees; Walmart: approximately 2.1 million associates.",
        [
            ("COST", 2025, "At the end of 2025, we employed 341,000 employees worldwide."),
            ("WMT", 2025, "approximately 2.1 million associates as of January 31, 2025"),
        ],
    ),
]
