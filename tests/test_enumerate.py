from edgarproof.agent.enumerate import (
    asks_which_grew,
    grown_members,
    missing_grown_members,
)

Q = (
    "Apple's total net sales grew in fiscal 2026. Which product categories grew, and by how "
    "much did each of them grow?"
)
TABLE_2026 = """Segment Operating Performance
The following table shows net sales by reportable segment for 2026, 2025 and 2024:
2026 Change 2025 Change 2024
Americas $ 198,083 11 % $ 178,353 7 % $ 167,045
Europe 127,604 15 % 111,032 10 % 101,328
Total net sales $ 478,834 15 % $ 416,161 6 % $ 391,035
Products and Services Performance
The following table shows net sales by category for 2026, 2025 and 2024 (dollars in millions):
2026 Change 2025 Change 2024
iPhone $ 254,098 21 % $ 209,586 4 % $ 201,183
Mac 37,929 13 % 33,708 12 % 29,984
iPad 27,929 — % 28,023 5 % 26,694
Wearables, Home and Accessories 35,577 — % 35,686 (4) % 37,005
Services (1)
123,301 13 % 109,158 14 % 96,169
Total net sales $ 478,834 15 % $ 416,161 6 % $ 391,035
"""
TABLE_2025 = """The following table shows net sales by category for 2025, 2024 and 2023:
2025 Change 2024 Change 2023
iPad 28,023 5 % 26,694 (6) % 28,300
"""
PARTIAL = (
    "Mac net sales grew by 13% in fiscal 2026 compared to 2025. [E1] Services net sales grew "
    "by 13% in fiscal 2026 compared to 2025. [E1]"
)


def test_detects_which_items_grew_questions() -> None:
    assert asks_which_grew(Q)
    assert not asks_which_grew(
        "In fiscal 2026, which of Microsoft's segments grew revenue faster, A or B?"
    )
    assert not asks_which_grew("Which company had higher total revenue, Apple or Microsoft?")


def test_grown_members_come_from_the_category_table_of_the_year_asked() -> None:
    assert grown_members(Q, [TABLE_2026, TABLE_2025]) == ["iPhone", "Mac", "Services"]


def test_partial_enumeration_reports_the_missing_member() -> None:
    assert missing_grown_members(Q, PARTIAL, [TABLE_2026]) == ["iPhone"]
    full = "iPhone net sales grew 21%. " + PARTIAL
    assert missing_grown_members(Q, full, [TABLE_2026]) == []
    assert missing_grown_members("What was revenue in 2026?", PARTIAL, [TABLE_2026]) == []
