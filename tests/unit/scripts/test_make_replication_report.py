"""Tests for ``make_replication_report.py`` (Phase 7 Task 7.1 + heterogeneity).

Pure-aggregation unit tests on tiny SYNTHETIC fixtures with hand-computed
answers, plus an end-to-end smoke that writes tiny synthetic versions of every
committed input file main reads (frozen substrate, per-region observed/null
JSONs, primary signs CSVs, pooling JSONs, negative-control null JSONs) and
asserts the report artifacts are written with all sections. No re-fitting, no
GPU, deterministic.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

WT = Path(__file__).resolve().parents[3]
SCRIPT = (
    WT / "scripts" / "resdec_mhe" / "resilience_ops" / "make_replication_report.py"
)

REGIONS = ["DFC", "MTG", "MEC"]
OUTCOMES = ["harmonized_composite", "casi", "mmse"]
PATHOLOGIES = ["neuropath_gpath_mirror", "cps"]
PRIMARY_KEY = "harmonized_composite__neuropath_gpath_mirror"


@pytest.fixture(scope="module")
def mod():
    if str(WT) not in sys.path:
        sys.path.insert(0, str(WT))
    spec = importlib.util.spec_from_file_location("make_replication_report", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["make_replication_report"] = module
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------
# per_ct_concordance
# --------------------------------------------------------------------------
def test_per_ct_concordance(mod):
    frozen = pd.DataFrame(
        {
            "cell_type": ["CT_A", "CT_A", "CT_A", "CT_A", "CT_B", "CT_B"],
            "gene": ["g1", "g2", "g3", "g4", "g1", "g2"],
            "effect_sign": [1.0, 1.0, -1.0, 1.0, -1.0, 1.0],
            "sign_interpretable": [True, True, True, False, True, True],
        }
    )
    signs = pd.DataFrame(
        {
            "cell_type": ["CT_A", "CT_A", "CT_A", "CT_A", "CT_B", "CT_B"],
            "gene": ["g1", "g2", "g3", "g4", "g1", "g2"],
            # CT_A: g1 concordant(+), g2 discordant, g3 concordant(-), g4 excluded
            # CT_B: g1 concordant(-), g2 NaN -> not evaluable
            "effect_sign": [1.0, -1.0, -1.0, 1.0, -1.0, np.nan],
        }
    )
    out = mod.per_ct_concordance(signs, frozen)
    by_ct = {r["cell_type"]: r for r in out.to_dict("records")}

    assert by_ct["CT_A"]["n_evaluable"] == 3
    assert by_ct["CT_A"]["n_concordant"] == 2
    assert by_ct["CT_A"]["concordance"] == pytest.approx(2 / 3)

    assert by_ct["CT_B"]["n_evaluable"] == 1
    assert by_ct["CT_B"]["n_concordant"] == 1
    assert by_ct["CT_B"]["concordance"] == pytest.approx(1.0)

    # CT-ranked: highest concordance first.
    assert list(out["cell_type"]) == ["CT_B", "CT_A"]


# --------------------------------------------------------------------------
# cross_region_sign_agreement
# --------------------------------------------------------------------------
def test_cross_region_agreement(mod):
    frozen = pd.DataFrame(
        {
            "cell_type": ["CT_A"] * 5,
            "gene": ["g1", "g2", "g3", "g4", "g5"],
            "effect_sign": [1.0, 1.0, -1.0, 1.0, 1.0],
            "sign_interpretable": [True, True, True, True, True],
        }
    )

    def _signs(vals):
        return pd.DataFrame(
            {"cell_type": ["CT_A"] * 5, "gene": ["g1", "g2", "g3", "g4", "g5"],
             "effect_sign": vals}
        )

    dfc = _signs([1.0, 1.0, -1.0, -1.0, 1.0])
    mtg = _signs([1.0, 1.0, -1.0, 1.0, np.nan])  # g5 NaN -> dropped from triple
    mec = _signs([1.0, -1.0, -1.0, -1.0, 1.0])

    out = mod.cross_region_sign_agreement(dfc, mtg, mec, frozen)

    # g5 dropped (MTG NaN) -> 4 evaluable-in-all-3 pairs (g1..g4).
    assert out["n_evaluable_triple"] == 4
    # g1(+,+ / g3(-,-) / g2(+,+) agree DFC-MTG; g4(-,+) disagree -> 3/4
    assert out["agree_dfc_mtg"] == pytest.approx(0.75)
    # g1(+,+), g3(-,-), g4(-,-) agree DFC-MEC; g2(+,-) disagree -> 3/4
    assert out["agree_dfc_mec"] == pytest.approx(0.75)
    # g1(+,+), g3(-,-) agree MTG-MEC; g2(+,-), g4(+,-) disagree -> 2/4
    assert out["agree_mtg_mec"] == pytest.approx(0.5)
    # 3-way: g1 and g3 -> 2/4
    assert out["three_way_agreement"] == pytest.approx(0.5)
    assert out["n_all_agree"] == 2
    # Among the 2 all-agree pairs (g1 consensus +, g3 consensus -), both match
    # the ROSMAP sign (+1, -1) -> 2/2.
    assert out["rosmap_concordance_among_agreeing"] == pytest.approx(1.0)


# --------------------------------------------------------------------------
# concordance_matrix + outcome_comparison
# --------------------------------------------------------------------------
def _tiny_null(region="TST"):
    # obs concordance and null-median COUNT chosen so the fraction gaps are clean.
    spec = {
        "harmonized_composite__neuropath_gpath_mirror":
            dict(obs=0.80, p=0.10, n_valid=100, q50=50.0, q95=60.0, nd=77, prim=True),
        "harmonized_composite__cps":
            dict(obs=0.88, p=0.05, n_valid=100, q50=55.0, q95=65.0, nd=77, prim=False),
        "casi__neuropath_gpath_mirror":
            dict(obs=0.91, p=0.18, n_valid=90, q50=54.0, q95=62.0, nd=66, prim=False),
        "casi__cps":
            dict(obs=0.93, p=0.02, n_valid=90, q50=48.0, q95=58.0, nd=66, prim=False),
        "mmse__neuropath_gpath_mirror":
            dict(obs=0.90, p=0.05, n_valid=95, q50=52.0, q95=61.0, nd=76, prim=False),
        "mmse__cps":
            dict(obs=0.92, p=0.04, n_valid=50, q50=30.0, q95=40.0, nd=76, prim=False),
    }
    cells = {}
    for key, s in spec.items():
        cells[key] = {
            "obs_count_interp": int(round(s["obs"] * s["n_valid"])),
            "n_valid_interp": s["n_valid"],
            "obs_concordance_interp": s["obs"],
            "null_q50": s["q50"],
            "null_q95": s["q95"],
            "p_interp": s["p"],
            "n_donors_included": s["nd"],
            "n_strata_effective": 4,
            "is_primary": s["prim"],
        }
    return {"region": region, "n_perm": 1000, "n_strata": 4, "cells": cells}


def _tiny_observed(null):
    cells = []
    for key, c in null["cells"].items():
        outcome, pathology = key.split("__", 1)
        cells.append({
            "outcome": outcome,
            "pathology": pathology,
            "is_primary": c["is_primary"],
            "n_outcome_nonnan": c["n_donors_included"],
            "n_pathology_nonnan": 80,
            "concordance": {
                "concordance_interp": c["obs_concordance_interp"],
                "n_evaluable_interp": c["n_valid_interp"],
            },
        })
    return {"region": null["region"], "cells": cells,
            "primary_cell": {"outcome": OUTCOMES[0], "pathology": PATHOLOGIES[0]}}


def test_concordance_matrix(mod):
    null = _tiny_null()
    observed = _tiny_observed(null)
    rows = mod.concordance_matrix(observed, null)
    by_key = {(r["outcome"], r["pathology"]): r for r in rows}

    prim = by_key[("harmonized_composite", "neuropath_gpath_mirror")]
    assert prim["is_primary"] is True
    assert prim["n_valid_interp"] == 100
    assert prim["obs_concordance_interp"] == pytest.approx(0.80)
    assert prim["null_q50_frac"] == pytest.approx(0.50)  # 50/100
    assert prim["gap"] == pytest.approx(0.30)  # 0.80 - 0.50
    assert prim["p_interp"] == pytest.approx(0.10)

    other = by_key[("mmse", "cps")]
    assert other["null_q50_frac"] == pytest.approx(0.60)  # 30/50
    assert other["gap"] == pytest.approx(0.32)  # 0.92 - 0.60
    assert other["is_primary"] is False


def test_outcome_comparison(mod):
    null = _tiny_null()
    observed = _tiny_observed(null)
    oc = mod.outcome_comparison(observed, null)

    # Organized by pathology -> outcome.
    for pathology in PATHOLOGIES:
        assert set(oc[pathology].keys()) == set(OUTCOMES)

    cps = oc["cps"]
    assert cps["harmonized_composite"]["obs_concordance_interp"] == pytest.approx(0.88)
    assert cps["harmonized_composite"]["p_interp"] == pytest.approx(0.05)
    assert cps["harmonized_composite"]["n_donors_included"] == 77
    assert cps["casi"]["n_donors_included"] == 66  # differing n per outcome
    assert cps["mmse"]["n_valid_interp"] == 50

    neuro = oc["neuropath_gpath_mirror"]
    assert neuro["harmonized_composite"]["obs_concordance_interp"] == pytest.approx(0.80)


# --------------------------------------------------------------------------
# specificity_readout
# --------------------------------------------------------------------------
def test_specificity_readout(mod):
    substrate = {
        "region": "TST",
        "cells": {
            PRIMARY_KEY: {
                "obs_concordance_interp": 0.80,
                "p_interp": 0.10,
                "n_valid_interp": 100,
            }
        },
    }
    control = {
        "region": "TST",
        "cells": {
            PRIMARY_KEY: {
                "obs_concordance_interp": 0.55,
                "p_interp": 0.44,
                "n_valid_interp": 90,
            }
        },
    }
    out = mod.specificity_readout(substrate, control)
    assert out["substrate_concordance"] == pytest.approx(0.80)
    assert out["substrate_p"] == pytest.approx(0.10)
    assert out["substrate_n_valid"] == 100
    assert out["control_concordance"] == pytest.approx(0.55)
    assert out["control_p"] == pytest.approx(0.44)
    assert out["control_n_valid"] == 90
    assert out["delta"] == pytest.approx(0.25)


def test_specificity_delta_is_null_calibrated_not_only_raw(mod):
    """The specificity margin must be reported against each substrate's OWN null.

    The report's own framing says the null-calibrated gap is the honest readout,
    because the frozen substrate is predominantly protective and the
    composition-matched null baseline is therefore already high. That reasoning
    applies to the CONTROL substrate too, and it has a different composition, so it
    has a different baseline. Subtracting two RAW concordances compares two numbers
    that each sit on a different floor.

    This fixture is the real MEC shape: the substrate looks more concordant than the
    control (0.87 vs 0.78, raw delta +0.09) purely because its own null baseline is
    higher (0.66 vs 0.55). Once each is calibrated the margin is NEGATIVE. A readout
    carrying only ``delta`` reports "substrate beats control" for this input, which is
    the claim that must not be reachable from these numbers.
    """
    substrate = {
        "region": "TST",
        "cells": {
            PRIMARY_KEY: {
                "obs_concordance_interp": 0.87,
                "p_interp": 0.04,
                "n_valid_interp": 500,
                "null_q50": 330,  # 0.66 of 500
            }
        },
    }
    control = {
        "region": "TST",
        "cells": {
            PRIMARY_KEY: {
                "obs_concordance_interp": 0.78,
                "p_interp": 0.08,
                "n_valid_interp": 300,
                "null_q50": 165,  # 0.55 of 300
            }
        },
    }
    out = mod.specificity_readout(substrate, control)

    assert out["substrate_null_q50_frac"] == pytest.approx(0.66)
    assert out["control_null_q50_frac"] == pytest.approx(0.55)
    assert out["substrate_gap"] == pytest.approx(0.21)
    assert out["control_gap"] == pytest.approx(0.23)
    # The whole point: raw and calibrated margins DISAGREE IN SIGN here.
    assert out["delta"] > 0
    assert out["delta_gap"] == pytest.approx(-0.02)
    assert out["delta_gap"] < 0


def test_specificity_gap_is_nan_when_the_null_is_absent(mod):
    """A missing null must yield NaN, never a gap silently equal to the raw value.

    Defaulting an absent ``null_q50`` to 0 would make the gap equal the observed
    concordance and turn every such row into a spurious maximum-specificity result.
    """
    cells = {
        PRIMARY_KEY: {
            "obs_concordance_interp": 0.80,
            "p_interp": 0.10,
            "n_valid_interp": 100,
        }
    }
    out = mod.specificity_readout(
        {"region": "TST", "cells": cells}, {"region": "TST", "cells": cells}
    )
    assert np.isnan(out["substrate_gap"])
    assert np.isnan(out["delta_gap"])


# --------------------------------------------------------------------------
# pooling_readout
# --------------------------------------------------------------------------
def test_pooling_readout(mod):
    pooling = {
        "region": "TST",
        "aggregate": {
            "n_pairs_pooled": 4,
            "i2_median": 5.0,
            "i2_q75": 20.0,
            "n_heterogeneous": 1,
            "frac_heterogeneous": 0.25,
            "n_directional_evaluable": 4,
            "n_directional_concordant": 3,
            "directional_agreement": 0.75,
        },
        "pairs": [
            {"ci_lo": -0.3, "ci_hi": -0.1},  # excludes 0 (both < 0)
            {"ci_lo": 0.1, "ci_hi": 0.3},    # excludes 0 (both > 0)
            {"ci_lo": -0.2, "ci_hi": 0.2},   # spans 0
            {"ci_lo": float("nan"), "ci_hi": float("nan")},  # not pooled
        ],
    }
    out = mod.pooling_readout(pooling)
    assert out["i2_median"] == pytest.approx(5.0)
    assert out["i2_q75"] == pytest.approx(20.0)
    assert out["frac_heterogeneous"] == pytest.approx(0.25)
    assert out["directional_agreement"] == pytest.approx(0.75)
    assert out["n_ci_excludes_zero"] == 2
    assert out["frac_ci_excludes_zero"] == pytest.approx(2 / 4)


# --------------------------------------------------------------------------
# end-to-end smoke
# --------------------------------------------------------------------------
def _write_smoke_inputs(root: Path):
    seaad = root / "seaad"
    negctrl = seaad / "negctrl_control_ct"
    seaad.mkdir(parents=True, exist_ok=True)
    negctrl.mkdir(parents=True, exist_ok=True)

    pairs = [
        ("CT_A", "g1", 1.0, True),
        ("CT_A", "g2", -1.0, True),
        ("CT_B", "g1", 1.0, True),
        ("CT_B", "g2", 1.0, False),
    ]
    frozen = pd.DataFrame(pairs, columns=["cell_type", "gene", "effect_sign",
                                          "sign_interpretable"])
    frozen["direction"] = np.where(frozen["effect_sign"] > 0, "protective",
                                   "sensitizing")
    frozen["rra_q_storey"] = 0.05
    frozen_path = root / "frozen_substrate.csv"
    frozen.to_csv(frozen_path, index=False)

    for i, region in enumerate(REGIONS):
        # Vary the SEA-AD signs slightly per region so cross-region agreement is
        # non-degenerate.
        seaad_sign_map = {
            "DFC": {("CT_A", "g1"): 1.0, ("CT_A", "g2"): -1.0,
                    ("CT_B", "g1"): 1.0, ("CT_B", "g2"): 1.0},
            "MTG": {("CT_A", "g1"): 1.0, ("CT_A", "g2"): -1.0,
                    ("CT_B", "g1"): -1.0, ("CT_B", "g2"): 1.0},
            "MEC": {("CT_A", "g1"): 1.0, ("CT_A", "g2"): 1.0,
                    ("CT_B", "g1"): 1.0, ("CT_B", "g2"): 1.0},
        }[region]

        # Primary signs CSV (only the primary cell is read by main).
        srows = []
        for ct, g, _, _ in pairs:
            srows.append({
                "cell_type": ct, "gene": g,
                "effect_sign": seaad_sign_map[(ct, g)],
                "beta_interaction": 0.1, "beta_interaction_ci_lo_95": -0.1,
                "beta_interaction_ci_hi_95": 0.3, "n_used": 77 + i,
            })
        pd.DataFrame(srows).to_csv(
            seaad / f"signs_{region}_{PRIMARY_KEY.replace('__', '_')}.csv",
            index=False,
        )

        # Observed + null JSONs (6 cells).
        null = _tiny_null(region)
        observed = _tiny_observed(null)
        (seaad / f"replication_observed_{region}.json").write_text(
            json.dumps(observed, indent=2, allow_nan=True))
        (seaad / f"replication_null_{region}.json").write_text(
            json.dumps(null, indent=2, allow_nan=True))

        # Negative-control (control-CT) null: primary cell only needed.
        control = {
            "region": region, "n_perm": 1000, "n_strata": 4,
            "cells": {PRIMARY_KEY: {
                "obs_concordance_interp": 0.55, "p_interp": 0.44,
                "n_valid_interp": 60, "null_q50": 30.0, "null_q95": 38.0,
                "n_donors_included": 77, "is_primary": True,
            }},
        }
        (negctrl / f"replication_null_{region}.json").write_text(
            json.dumps(control, indent=2, allow_nan=True))

        # Pooling JSON.
        ppairs = []
        for ct, g, rsign, _ in pairs:
            ppairs.append({
                "cell_type": ct, "gene": g,
                "rosmap_beta": rsign * 0.2, "rosmap_se": 0.03,
                "seaad_beta": seaad_sign_map[(ct, g)] * 0.1, "seaad_se": 0.09,
                "beta_pool": rsign * 0.15, "se_pool": 0.04,
                "ci_lo": rsign * 0.15 - 0.05, "ci_hi": rsign * 0.15 + 0.05,
                "Q": 0.5, "tau2": 0.0, "I2": 0.0, "p_het": 0.5, "k": 2,
            })
        pooling = {
            "region": region, "rosmap_outcome": "cogn_global",
            "rosmap_pathology": "gpath", "seaad_outcome": OUTCOMES[0],
            "seaad_pathology": PATHOLOGIES[0], "n_frozen_pairs": len(pairs),
            "pairs": ppairs,
            "aggregate": {
                "n_pairs_total": len(pairs), "n_pairs_pooled": len(pairs),
                "i2_median": 0.0, "i2_q25": 0.0, "i2_q75": 3.0,
                "n_heterogeneous": 0, "frac_heterogeneous": 0.0,
                "n_directional_evaluable": 4, "n_directional_concordant": 3,
                "directional_agreement": 0.75,
            },
        }
        (seaad / f"pooling_{region}.json").write_text(
            json.dumps(pooling, indent=2, allow_nan=True))

    return seaad, frozen_path


def test_end_to_end_smoke(mod, tmp_path):
    seaad_dir, frozen_path = _write_smoke_inputs(tmp_path)
    out_dir = tmp_path / "report_out"

    report = mod.main([
        "--seaad-dir", str(seaad_dir),
        "--frozen", str(frozen_path),
        "--out-dir", str(out_dir),
    ])

    # Return value + on-disk JSON agree.
    report_json = out_dir / "replication_report.json"
    report_md = out_dir / "replication_report.md"
    master = out_dir / "MASTER_INFO_ENTRY.md"
    forest = out_dir / "forest_data.json"
    for p in (report_json, report_md, master, forest):
        assert p.exists(), f"missing {p.name}"

    on_disk = json.loads(report_json.read_text())
    for section in ("concordance_matrix", "per_ct_concordance",
                    "ct_region_matrix", "cross_region_agreement",
                    "outcome_comparison", "pooling", "specificity", "headline"):
        assert section in on_disk, f"missing section {section}"
        assert section in report

    # Every region present in the per-region sections.
    for region in REGIONS:
        assert region in on_disk["concordance_matrix"]
        assert region in on_disk["per_ct_concordance"]
        assert region in on_disk["pooling"]
        assert region in on_disk["specificity"]

    # ct_region_matrix has one row per cell type with a per-region concordance.
    ct_rows = {r["cell_type"] for r in on_disk["ct_region_matrix"]}
    assert ct_rows == {"CT_A", "CT_B"}

    # forest_data has the primary pairs with per-region SEA-AD betas.
    fdata = json.loads(forest.read_text())
    assert len(fdata["pairs"]) == 4
    assert set(fdata["pairs"][0]["regions"].keys()) == set(REGIONS)

    # Markdown is non-trivial and mentions the honest framing.
    md_text = report_md.read_text()
    assert "Concordance" in md_text or "concordance" in md_text
    assert len(md_text) > 500
