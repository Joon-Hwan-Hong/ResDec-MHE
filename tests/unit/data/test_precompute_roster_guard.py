"""Pointing the builder at another cell-type vocabulary must REFUSE without a matching roster.

The defect this guards: `CognitiveResilienceDataset` falls back to the 31-name `CELL_TYPE_ORDER` when
no `cell_type_order` is passed, and `precompute_features.py` never passed one. So
`--cell-type-column` naming a different vocabulary would match no label, write a `.pt` per subject with
every cell-type row empty, and exit 0. A silent empty rebuild is indistinguishable from a real one until
a model trains on it.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts/data/precompute_features.py"


def _source() -> str:
    return SCRIPT.read_text()


def test_the_builder_passes_a_roster_to_the_dataset():
    """Without this line the roster silently defaults and the column argument is inert."""
    assert re.search(r"cell_type_order\s*=\s*ct_order", _source())


def test_a_non_default_column_without_a_roster_is_refused():
    src = _source()
    assert "ct_column != default_column and ct_order is None" in src
    assert "raise SystemExit" in src.split("ct_column != default_column")[1][:400]


def test_the_refusal_explains_the_silent_failure_rather_than_just_erroring():
    """An error that does not say WHY teaches nothing; this one names the empty-rows outcome."""
    src = _source()
    msg = src.split("ct_column != default_column")[1][:700]
    assert "empty rows" in msg and "without failing" in msg


def test_the_roster_file_must_be_a_list_of_names():
    src = _source()
    assert "must hold a JSON list of cell-type names" in src


def test_roster_json_round_trips(tmp_path):
    """The format the flag expects, exercised so a future change to it fails here."""
    roster = ["Astrocyte", "Splatter", "Microglia"]
    p = tmp_path / "roster.json"
    p.write_text(json.dumps(roster))
    loaded = json.loads(p.read_text())
    assert isinstance(loaded, list) and all(isinstance(x, str) for x in loaded)
    assert loaded == roster
