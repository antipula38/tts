import re

from num2words import num2words


_ABBREVIATIONS = {
    "Dr.": "Doctor",
    "Mr.": "Mister",
    "NACA": "en ay see ay",
    "NASA": "nasa",
    "FBI": "ef bee eye",
    "HSE": "aitch ess ee",
}
_ABBREVIATION = re.compile(r"\b(?:NACA|NASA|FBI|HSE)\b|\b(?:Dr|Mr)\.(?=\s|$)")

_MONTH = (
    "January|February|March|April|May|June|July|August|September|October|November|December"
)
_DAY = r"(?:0?[1-9]|[12][0-9]|3[01])"
_DAY_FIRST = re.compile(
    rf"\b({_DAY})\s+({_MONTH})\s+([0-9]{{4}})\b",
    re.IGNORECASE,
)
_MONTH_FIRST = re.compile(
    rf"\b({_MONTH})\s+({_DAY})(?:,\s*|\s+)([0-9]{{4}})\b",
    re.IGNORECASE,
)
_EXPLICIT_YEAR = re.compile(
    r"\b((?:the\s+year|born\s+in|founded\s+in|since)\s+)"
    r"([12][0-9]{3})\b(?![.,][0-9])",
    re.IGNORECASE,
)
_SENTENCE_YEAR = re.compile(
    r"\b(in\s+)([12][0-9]{3})\b(?![.,][0-9])(?=\s*(?:[,.;!?)\:]|$))",
    re.IGNORECASE,
)

_INTEGER = r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)"
_ORDINAL = re.compile(rf"\b({_INTEGER})(?:st|nd|rd|th)\b", re.IGNORECASE)
_DECIMAL = re.compile(rf"\b({_INTEGER})\.([0-9]+)\b")
_CARDINAL = re.compile(rf"\b({_INTEGER})\b")


def _number(text: str, mode: str = "cardinal"):
    value = int(text.replace(",", ""))
    return num2words(value, lang="en", to=mode).replace(",", "")


def _decimal(match: re.Match[str]):
    whole, fractional = match.groups()
    digits = " ".join(_number(digit) for digit in fractional)
    return f"{_number(whole)} point {digits}"


def normalize_english(text: str):
    text = _ABBREVIATION.sub(lambda m: _ABBREVIATIONS[m[0]], text)
    text = _DAY_FIRST.sub(
        lambda m: f"the {_number(m[1], 'ordinal')} of {m[2].capitalize()} "
        f"{_number(m[3], 'year')}",
        text,
    )
    text = _MONTH_FIRST.sub(
        lambda m: f"{m[1].capitalize()} {_number(m[2], 'ordinal')}, "
        f"{_number(m[3], 'year')}",
        text,
    )
    text = _EXPLICIT_YEAR.sub(lambda m: m[1] + _number(m[2], "year"), text)
    text = _SENTENCE_YEAR.sub(lambda m: m[1] + _number(m[2], "year"), text)
    text = _ORDINAL.sub(lambda m: _number(m[1], "ordinal"), text)
    text = _DECIMAL.sub(_decimal, text)
    return _CARDINAL.sub(lambda m: _number(m[1]), text)