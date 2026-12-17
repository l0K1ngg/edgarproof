"""Check that an answer gives the kind of quantity the question asks for.

A question that asks "how many <things>" wants a count. An answer that only reports a
money amount (for example net sales in dollars instead of units sold) does not answer it,
even if it mentions the things by name.
"""

from __future__ import annotations

import re

_HOW_MANY = re.compile(
    r"\bhow many\s+(?:more\s+|fewer\s+|of\s+)?(?P<obj>[^,?.;]+?)"
    r"(?=\s+(?:did|does|do|were|was|are|is|had|has|have|in|at|as|for|during)\b|[,?.;]|$)",
    re.I,
)
_MONEY_WORDS = re.compile(
    r"\b(dollars?|revenue|revenues|sales|income|profit|earnings|cash|compensation|money)\b",
    re.I,
)
_STOP = {
    "the", "a", "an", "of", "its", "their", "total", "approximately", "about", "full-time",
    "part-time", "worldwide", "more", "fewer",
}  # fmt: skip

#: A number that is a money amount: has a currency sign, or is followed by a money word.
_MONEY_NUMBER = re.compile(
    r"(?:\$|US\$|USD)\s?\d[\d,]*(?:\.\d+)?(?:\s+(?:thousand|million|billion|trillion))?"
    r"|\b\d[\d,]*(?:\.\d+)?\s+(?:thousand|million|billion|trillion)?\s*"
    r"(?:dollars|USD)\b",
    re.I,
)
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
_YEAR = re.compile(r"^(?:19|20)\d{2}$")
_PERCENT_AFTER = re.compile(r"^\s*(?:%|percent)", re.I)
_COUNT_NOUNS = (
    "units|employees|people|persons|associates|members|memberships|users|subscribers|vehicles|"
    "cars|stores|warehouses|locations|restaurants|shares|customers|accounts|countries|"
    "headcount|servings|deliveries|shipments|installations|devices|aircraft|planes|hotels"
)
_COUNT_AFTER = re.compile(rf"^\s*(?:\w+\s+){{0,3}}?(?:{_COUNT_NOUNS}|full-time|part-time)\b", re.I)
_CITATION = re.compile(r"\[\s*E\d+(?:\s*,\s*E\d+)*\s*\]")
_NOT_DISCLOSED = re.compile(
    r"\b(?:not|n't)\s+(?:\w+\s+){0,2}?(?:disclose[ds]?|report(?:ed)?|specif(?:y|ied)|"
    r"provide[ds]?|state[ds]?|give[n]?|available|found|broken out)\b"
    r"|\bno\s+(?:\w+\s+){0,3}?(?:count|number|units?|figure)\b",
    re.I,
)


def counted_object(question: str) -> str | None:
    """The things a "how many ..." question asks to count, or None if it asks no count."""
    m = _HOW_MANY.search(question)
    if not m:
        return None
    obj = m.group("obj").strip()
    if not obj or _MONEY_WORDS.search(obj):
        return None
    return obj


def _stem(word: str) -> str:
    """Singular form, so "employee" and "employees" count as the same word."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


#: Words that name the same counted things as the question's object.
_SYNONYMS: dict[str, set[str]] = {
    "employee": {"employee", "headcount", "workforce", "people", "person", "staff"},
    "people": {"people", "person", "employee", "headcount", "workforce"},
    "person": {"people", "person", "employee", "headcount"},
    "associate": {"associate", "employee", "headcount"},
    "headcount": {"headcount", "employee", "people"},
}


def _object_words(obj: str) -> set[str]:
    words = {_stem(w) for w in re.findall(r"[a-z]+", obj.lower()) if w not in _STOP and len(w) > 2}
    extra: set[str] = set()
    for w in words:
        extra |= _SYNONYMS.get(w, set())
    return words | extra


_COUNT_WORD_SET = {_stem(w) for w in _COUNT_NOUNS.split("|")} | {
    "workforce",
    "staff",
    "person",
}
#: The number is stated as the value of what comes before it ("headcount ... was 183,323").
_LINK_BEFORE = re.compile(
    r"\b(?:was|were|is|are|of|total(?:l)?ed|numbered|reached|stood at|:)"
    r"\s*(?:about|approximately|around)?\s*$",
    re.I,
)


def _count_numbers(text: str) -> list[tuple[str, str, str]]:
    """(number, following words, preceding words in the sentence) for numbers that are
    neither money, years nor percentages."""
    text = _CITATION.sub(" ", text)
    money_spans = [m.span() for m in _MONEY_NUMBER.finditer(text)]
    out: list[tuple[str, str, str]] = []
    for m in _NUMBER.finditer(text):
        if any(a <= m.start() < b for a, b in money_spans):
            continue
        raw = m.group(0)
        after = text[m.end() : m.end() + 60]
        if _YEAR.match(raw.replace(",", "")) and "," not in raw:
            continue
        if _PERCENT_AFTER.match(after):
            continue
        # a bare number followed by a money word ("209,586 in net sales") is money
        if re.match(r"^\s*(?:\w+\s+){0,2}?(?:net sales|revenue|sales|dollars)\b", after, re.I):
            continue
        # "209,586 million" in a sentence about sales or revenue is a money amount
        if re.match(r"^\s*(?:thousand|million|billion|trillion)\b", after, re.I) and re.search(
            r"\b(?:net sales|revenues?|sales|income|dollars)\b", text, re.I
        ):
            continue
        start = max(text.rfind(sep, 0, m.start()) for sep in ".;\n")
        before = text[start + 1 : m.start()]
        out.append((raw, after, before))
    return out


def answers_count(question: str, answer: str) -> bool:
    """True unless the question asks for a count and the answer gives none."""
    obj = counted_object(question)
    if obj is None:
        return True
    answer = _CITATION.sub(" ", answer)
    if _NOT_DISCLOSED.search(answer):
        return True
    words = _object_words(obj)
    count_words = words & _COUNT_WORD_SET
    counts = _count_numbers(answer)
    if not counts:
        return False
    for _, after, before in counts:
        if _COUNT_AFTER.match(after):
            return True
        following = {_stem(w) for w in re.findall(r"[a-z]+", " ".join(after.split()[:5]).lower())}
        if words & following:
            return True
        # "employee headcount ... was 183,323": the counted things are named before the number
        preceding = {_stem(w) for w in re.findall(r"[a-z]+", before.lower())}
        # only count nouns (not a product or company name such as "iPhone") link the number
        if count_words & preceding and _LINK_BEFORE.search(before):
            return True
    # A bare count ("183,323 as of December 31, 2024") is fine when the answer talks
    # about the counted things and does not present a money amount as the answer.
    answer_words = {_stem(w) for w in re.findall(r"[a-z]+", answer.lower())}
    return bool(words & answer_words and not _MONEY_NUMBER.search(answer))
