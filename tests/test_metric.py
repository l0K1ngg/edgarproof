from edgarproof.agent.metric import answers_count, counted_object

U02 = "How many iPhone units did Apple sell in fiscal 2025?"


def test_counted_object_only_for_count_questions() -> None:
    assert counted_object(U02) == "iPhone units"
    assert counted_object("How many employees did Alphabet have at the end of 2024?") == "employees"
    assert counted_object("How many dollars did Apple spend on buybacks?") is None
    assert counted_object("What was Apple's revenue in fiscal 2025?") is None


def test_dollar_sales_do_not_answer_a_unit_count() -> None:
    answer = "Apple sold iPhone units that generated $209,586 in net sales in fiscal 2025. [E2, E4]"
    assert not answers_count(U02, answer)
    assert not answers_count(U02, "iPhone net sales were 209,586 million in fiscal 2025. [E1]")


def test_real_counts_answer_count_questions() -> None:
    assert answers_count(
        "How many consumer vehicles did Tesla produce and deliver in 2024?",
        "Tesla produced approximately 1,773,000 consumer vehicles in 2024. [E1]",
    )
    assert answers_count(
        "How many employees did Alphabet have at the end of 2024?",
        "Alphabet had 183,323 employees at the end of 2024. [E1]",
    )
    assert answers_count(
        "How many people did Disney employ as of fiscal year end 2025?",
        "Disney employed approximately 231,000 people as of fiscal year end 2025. [E5]",
    )
    # bare count, with the counted things named in the answer
    assert answers_count(
        "How many warehouses did Costco operate worldwide?",
        "Costco operated 914 warehouses at August 31, 2025. [E1]",
    )


def test_multi_part_answer_with_a_count_and_money_is_kept() -> None:
    q = "What was NVIDIA's fiscal 2025 revenue, and how many employees did it have?"
    a = (
        "NVIDIA revenue was $130.5 billion in fiscal 2025. [E1] "
        "It had approximately 36,000 employees."
    )
    assert answers_count(q, a)


def test_saying_the_count_is_not_disclosed_is_accepted() -> None:
    a = "The number of iPhone units sold is not disclosed; iPhone net sales were $209,586 million."
    assert answers_count(U02, a)


def test_non_count_questions_are_not_checked() -> None:
    assert answers_count("What was Apple's revenue?", "Revenue was $391,035 million. [E1]")


M11 = (
    "How many employees did Alphabet have at the end of 2024, and how much did Google Cloud "
    "revenues grow that year?"
)


def test_count_stated_before_the_number_as_headcount_is_accepted() -> None:
    # "headcount ... was 183,323": the counted things are named before the number, and the
    # other part of the answer gives a money amount.
    assert answers_count(
        M11,
        "Alphabet's worldwide employee headcount at the end of 2024 was 183,323. [E1] "
        "Google Cloud revenues increased by $10.1 billion from 2023 to 2024. [E3]",
    )
    assert answers_count(
        "How many employees did Alphabet have at the end of 2024?",
        "Alphabet's headcount was 183,323 at December 31, 2024.",
    )
    assert answers_count(M11, "Alphabet's employee count at the end of 2024 was 183,323.")


def test_money_only_part_still_does_not_answer_the_count() -> None:
    assert not answers_count(
        M11, "Google Cloud revenues increased by $10.1 billion from 2023 to 2024. [E3]"
    )
    # a product name before an unrelated number does not make that number a count
    assert not answers_count(
        U02, "Apple reported iPhone net sales of $209,586 million; iPhone is sold in 3 regions."
    )
