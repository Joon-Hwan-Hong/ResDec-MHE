"""Reviewed source/estimand contracts for the current biological-story plates."""

from __future__ import annotations

import json
from pathlib import Path

CONTRACT_PATH = Path(__file__).with_name("publication_contract.json")
PUBLICATION = json.loads(CONTRACT_PATH.read_text())
RECORDS = {row["key"]: row for row in PUBLICATION["figures"]}
SOURCE_CATALOG = {
    f"{row['key']}{panel}": contract
    for row in PUBLICATION["figures"]
    for panel, contract in row["panel_source_contracts"].items()
}


def configure_publication(path):
    """Load an explicit review/publication catalogue while retaining shared dict identities."""
    global CONTRACT_PATH
    path = Path(path).resolve()
    data = json.loads(path.read_text())
    required = {f"figure{n}" for n in range(1, 7)} | {
        f"supplementary{n}" for n in (2, 3, 4, 7, 8, 10)}
    records = {row["key"]: row for row in data["figures"]}
    if len(records) != len(data["figures"]) or set(records) != required:
        raise ValueError("Publication catalogue must select six main and six stable supplementary families")
    if data.get("caption_limit") != 260 or data.get("max_supplementary_figures") != 6:
        raise ValueError("Publication catalogue changed author caption/portfolio ceilings")
    if any(len(row["caption"].split()) > 260 for row in records.values()):
        raise ValueError("Publication caption exceeds260 words")
    catalog = {f"{row['key']}{panel}": contract for row in data["figures"]
               for panel, contract in row["panel_source_contracts"].items()}
    CONTRACT_PATH = path
    PUBLICATION.clear(); PUBLICATION.update(data)
    RECORDS.clear(); RECORDS.update(records)
    SOURCE_CATALOG.clear(); SOURCE_CATALOG.update(catalog)
    return data


def panel_contracts(number, supplementary=False):
    key = f"supplementary{number}" if supplementary else f"figure{number}"
    return RECORDS[key]["panel_source_contracts"]
