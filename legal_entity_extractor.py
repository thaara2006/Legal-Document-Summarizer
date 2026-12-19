
import re
from number_normalizer import number_to_words


PATTERNS = [
    (
        "case_number",
        re.compile(
            r"\b(?:Civil Suit|Civil Appeal|Criminal Appeal|"
            r"Writ Petition|Case|Suit|Appeal)\s+"
            r"(?:No\.?|Number)\s*[\w/-]+",
            re.IGNORECASE,
        ),
    ),
    (
        "survey_number",
        re.compile(
            r"\bSurvey\s+(?:No\.?|Number)\s*[\w/-]+",
            re.IGNORECASE,
        ),
    ),
    (
        "document_number",
        re.compile(
            r"\b(?:Sale Deed|Document|Patta|Registration)\s+"
            r"(?:No\.?|Number)\s*[\w/-]+",
            re.IGNORECASE,
        ),
    ),
    (
        "section_reference",
        re.compile(
            r"\b(?:Section|Sections|Sec\.|Article|Articles|Rule|Rules)"
            r"\s+[\w()./-]+",
            re.IGNORECASE,
        ),
    ),
    (
        "act_number",
        re.compile(
            r"\bAct\s+(?:No\.?|Number)\s*\d{1,4}"
            r"(?:\s+of\s+\d{4})?",
            re.IGNORECASE,
        ),
    ),
    (
        "date",
        re.compile(
            r"\b\d{1,2}\s+"
            r"(?:January|February|March|April|May|June|July|August|"
            r"September|October|November|December)\s+\d{4}\b",
            re.IGNORECASE,
        ),
    ),
    (
        "amount",
        re.compile(
            r"\b(?:Rs\.?|INR|₹)\s?[\d,]+(?:\.\d{1,2})?\b",
            re.IGNORECASE,
        ),
    ),
    (
        "year",
        re.compile(r"\b(?:18|19|20|21)\d{2}\b"),
    ),
]


def extract_legal_entities(text):
    candidates = []

    for entity_type, pattern in PATTERNS:
        for match in pattern.finditer(text):
            start, end = match.span()

            # Capture the full matching expression.
            original = match.group(0)

            candidates.append({
                "entity_type": entity_type,
                "original_value": original,
                "start_position": start,
                "end_position": end,
            })

    # Prefer more specific matches when spans overlap.
    candidates.sort(
        key=lambda item: (
            item["start_position"],
            -(item["end_position"] - item["start_position"]),
        )
    )

    accepted = []

    for candidate in candidates:
        overlaps = any(
            candidate["start_position"] < item["end_position"]
            and candidate["end_position"] > item["start_position"]
            for item in accepted
        )

        if not overlaps:
            accepted.append(candidate)

    results = []

    for item in accepted:
        start = item["start_position"]
        end = item["end_position"]

        context_start = max(0, start - 100)
        context_end = min(len(text), end + 100)

        original = item["original_value"]
        entity_type = item["entity_type"]

        # Extract the numeric part for normalization.
        number_match = re.search(r"[\d,]+", original)
        numeric_value = number_match.group(0) if number_match else original

        # For dates and composite references, preserve the whole value.
        if entity_type == "date":
            normalized = original
        else:
            normalized = number_to_words(numeric_value, entity_type)

        results.append({
            **item,
            "normalized_value": normalized,
            "source_text": text[context_start:context_end],
        })

    return results
