"""Main-figure families and first-mention display numbers for the 20261008b revision.

The 8 October numbering (``portfolio_numbering.py``) fixes main displays to their family
keys. The meta-review moved the transport section to Results 2, so main display numbers
now follow first mention too: the transport family (key ``figure3``) displays as Figure 2
and the neuronal family (key ``figure2``) as Figure 3. Family keys stay stable so data,
sources and archives keep their identities; supplementary families keep the mapping of
``portfolio_numbering.SUPPLEMENTARY_FAMILIES`` and the active contract.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from figure_reference_order import first_mentions  # noqa: E402

MAIN_FAMILIES = {  # family key -> stable scientific family id
    "figure1": "framework",
    "figure2": "neuronal_genes",
    "figure3": "transport",
    "figure4": "antemortem_inputs",
    "figure5": "blood_brain_correspondence",
    "figure6": "cognitive_time",
}
MAIN_FAMILY_TO_DISPLAY = {
    "framework": 1, "transport": 2, "neuronal_genes": 3,
    "antemortem_inputs": 4, "blood_brain_correspondence": 5, "cognitive_time": 6,
}
# The rewritten neuronal section cites the gene evidence (consensus paragraph) before the
# SST-enriched identity figure (encoder paragraph), so gene evidence is S1 and identity S2.
SUPPLEMENTARY_FAMILY_TO_DISPLAY = {
    "gene_methods": 1, "source_quality": 2, "attribution_reference": 3,
    "input_controls": 4, "myeloid_sensitivity": 5, "clinical_reference": 6,
}
# Results order after the meta-review reorder (D3), as families first cited.
RESULTS_ORDER = ("framework", "transport", "neuronal_genes", "antemortem_inputs",
                 "blood_brain_correspondence", "cognitive_time")


def check_main_mapping(mapping: dict) -> dict:
    if set(mapping) != set(MAIN_FAMILIES.values()) or sorted(mapping.values()) != list(range(1, 7)):
        raise ValueError("Main mapping must assign displays 1-6 to the six main families")
    return mapping


def main_display_key(family_key: str, mapping: dict = MAIN_FAMILY_TO_DISPLAY) -> str:
    return f"figure{check_main_mapping(mapping)[MAIN_FAMILIES[family_key]]}"


def numbers_from_order(order) -> dict:
    """Display numbers implied by the order in which families are first cited."""
    order = list(order)
    if sorted(order) != sorted(MAIN_FAMILIES.values()):
        raise ValueError("First-mention order must name each main family once")
    return {family: i + 1 for i, family in enumerate(order)}


def renumber_main_callouts(text: str, old_to_new: dict) -> str:
    """Rewrite main-figure callouts under an old -> new display mapping, once.

    Covers "Fig. 2A", "Figure 3", "Figs. 2 and 3", "Figures 2A–3C" and comma lists; the
    "Supplementary Figure" and "Fig. S" forms are left alone.
    """
    import re

    number = r"[1-6][A-Z]?"
    pattern = re.compile(rf"(?<!Supplementary )\b(Figs?\.|Figures?)(\s+)({number}(?:(?:\s*[–-]\s*|,\s*|\s+and\s+|\s+to\s+){number})*)(?![\dS])")

    def replace(match):
        body = re.sub(r"[1-6](?=[A-Z]?\b|[A-Z]?[–-])", lambda m: str(old_to_new.get(int(m[0]), int(m[0]))), match[3])
        return f"{match[1]}{match[2]}{body}"

    return pattern.sub(replace, text)


def display_stems() -> dict:
    """Family key -> display stem (``figure2`` or ``figure_S1``) under the two mappings."""
    from portfolio_numbering import SUPPLEMENTARY_FAMILIES

    stems = {key: main_display_key(key) for key in MAIN_FAMILIES}
    stems |= {f"supplementary{n}": f"figure_S{SUPPLEMENTARY_FAMILY_TO_DISPLAY[family]}"
              for n, family in SUPPLEMENTARY_FAMILIES.items()}
    return stems


def first_mention_numbers(paragraphs) -> dict:
    return first_mentions(paragraphs)


assert numbers_from_order(RESULTS_ORDER) == MAIN_FAMILY_TO_DISPLAY
