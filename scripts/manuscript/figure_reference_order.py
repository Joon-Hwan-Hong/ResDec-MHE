"""Recognize short and full manuscript callouts without treating captions as prose."""
import re

PATTERNS = {
    "main": re.compile(r"(?<!Supplementary )\b(?:Fig\.|Figure)\s+([1-6])(?!\d)"),
    "supplementary": re.compile(r"\b(?:Fig\.|Figure)\s+S([1-6])(?!\d)|\bSupplementary\s+Figure\s+([1-6])(?!\d)"),
    "tables": re.compile(r"\bTable\s+S([1-9])(?!\d)|\bSupplementary\s+Table\s+([1-9])(?!\d)"),
}


def first_mentions(paragraphs):
    result = {key: [] for key in PATTERNS}
    for text in paragraphs:
        for key, pattern in PATTERNS.items():
            for match in pattern.finditer(text):
                value = next(group for group in match.groups() if group is not None)
                if value not in result[key]:
                    result[key].append(value)
    return result
