
from num2words import num2words


def year_to_words(year: int) -> str:
    """Format common years in spoken English style."""
    if 1000 <= year <= 1999:
        first = year // 100
        last = year % 100

        first_words = num2words(first)

        if last == 0:
            return f"{first_words} hundred"

        if last < 10:
            return f"{first_words} oh {num2words(last)}"

        return f"{first_words} {num2words(last)}"

    return num2words(year)


def number_to_words(value, entity_type: str) -> str:
    """
    Convert a number to words based on its legal context.
    Always retain the original value separately.
    """
    original = str(value).strip()
    entity_type = entity_type.lower()

    # Keep case, survey, section, and document references exact.
    if entity_type in {
        "case_number",
        "survey_number",
        "section_reference",
        "document_number",
        "reference_number",
    }:
        return original

    digits = original.replace(",", "").strip()

    try:
        number = int(digits)
    except (ValueError, TypeError):
        return original

    if entity_type == "year":
        return year_to_words(number)

    if entity_type in {"act_number", "general_number", "amount"}:
        return num2words(number).replace("-", " ")

    return original
