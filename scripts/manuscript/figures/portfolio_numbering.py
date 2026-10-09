"""Stable scientific families and manuscript first-mention display numbers.

Display numbers follow the active publication contract's
``supplementary_family_to_display`` (``portfolio_sources.PUBLICATION``, which
``configure_publication`` updates in place). A contract without that field, which no
current contract is, falls back to the 7 October numbering. ``SUPPLEMENTARY_NUMBERS``
is the same dict object throughout and is refreshed from the active contract whenever a
number is looked up, so modules that imported it see the active mapping.
"""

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
LEGACY_20261007_NUMBERS = {
    "gene_methods": 1,
    "source_quality": 2,
    "attribution_reference": 3,
    "input_controls": 4,
    "myeloid_sensitivity": 5,
    "clinical_reference": 6,
}
SUPPLEMENTARY_NUMBERS = dict(LEGACY_20261007_NUMBERS)


def active_numbers() -> dict:
    """Refresh ``SUPPLEMENTARY_NUMBERS`` from the active publication contract and return it."""
    try:
        from portfolio_sources import PUBLICATION
    except ImportError:  # imported as scripts.manuscript.figures.portfolio_numbering
        from .portfolio_sources import PUBLICATION
    mapping = PUBLICATION.get("supplementary_family_to_display") or LEGACY_20261007_NUMBERS
    if set(mapping) != set(SUPPLEMENTARY_FAMILIES.values()) or sorted(mapping.values()) != list(range(1, 7)):
        raise ValueError("Publication contract must map the six supplementary families to displays 1-6")
    if mapping != SUPPLEMENTARY_NUMBERS:
        SUPPLEMENTARY_NUMBERS.clear()
        SUPPLEMENTARY_NUMBERS.update(mapping)
    return SUPPLEMENTARY_NUMBERS


def supplementary_number(family: int) -> int:
    if family not in SUPPLEMENTARY_FAMILIES:
        raise ValueError(
            f"Scientific family {family} is excluded from the current figure portfolio"
        )
    return active_numbers()[SUPPLEMENTARY_FAMILIES[family]]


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
