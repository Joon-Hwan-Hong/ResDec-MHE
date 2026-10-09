"""A valid running-text full form must not be reported as a missing reference."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts/manuscript"))
from figure_reference_order import first_mentions


def test_short_and_full_supplementary_forms_are_equivalent():
    short = first_mentions(["Fig. 1A and Fig. 2B", "Fig. S1; Fig. S2", "Table S1; Table S9"])
    full = first_mentions(["Figure 1A and Figure 2B", "Supplementary Figure 1; Supplementary Figure 2", "Supplementary Table 1; Supplementary Table 9"])
    assert short == full == {"main": ["1", "2"], "supplementary": ["1", "2"], "tables": ["1", "9"]}


def test_reference_order_preserves_first_mention_and_ignores_repeats():
    result = first_mentions(["Supplementary Figure 2", "Fig. S1; Fig. S2", "Table S3; Supplementary Table 9; Table S9"])
    assert result == {"main": [], "supplementary": ["2", "1"], "tables": ["3", "9"]}
