"""Stable scientific families and manuscript first-mention display numbers."""

from __future__ import annotations

import re

SUPPLEMENTARY_FAMILIES = {
    2: "source_quality",
    3: "attribution_reference",
    4: "gene_methods",
    7: "clinical_reference",
    8: "input_controls",
    10: "myeloid_sensitivity",
}
SUPPLEMENTARY_NUMBERS = {
    "gene_methods": 1,
    "source_quality": 2,
    "attribution_reference": 3,
    "input_controls": 4,
    "myeloid_sensitivity": 5,
    "clinical_reference": 6,
}


def supplementary_number(family: int) -> int:
    if family not in SUPPLEMENTARY_FAMILIES:
        raise ValueError(
            f"Scientific family {family} is excluded from the current figure portfolio"
        )
    return SUPPLEMENTARY_NUMBERS[SUPPLEMENTARY_FAMILIES[family]]


def supplementary_family(number: int) -> int:
    matches = [f for f in SUPPLEMENTARY_FAMILIES if supplementary_number(f) == number]
    if len(matches) != 1:
        raise ValueError(f"Supplementary number {number} has no unique family")
    return matches[0]


def supplementary_stem(family: int) -> str:
    return f"supplementary/figure_S{supplementary_number(family)}"


def remap_supplementary_references(text: str) -> str:
    """Convert explicitly family-numbered prose once, including family10."""
    pattern = r"(\bSupplementary Figures? )((?:10|[1-9])[A-Z]?(?:(?: and | to |, )(?:10|[1-9])[A-Z]?)*)"

    def replace(match):
        numbers = re.sub(
            r"\d+", lambda m: str(supplementary_number(int(m[0]))), match[2]
        )
        return match[1] + numbers

    return re.sub(pattern, replace, text)


def remap_panel_destination(text: str) -> str:
    return re.sub(
        r"\bS(10|[1-9])([A-Z]?)\b",
        lambda m: f"S{supplementary_number(int(m[1]))}{m[2]}",
        text,
    )
