"""Tests for the pathway (GSEA) driver ``run_pathway_gsea.py`` (Task 2.4, P2 primary unit).

The driver reads the Task-2.3 per-gene importance json, ranks the HVG panel per target,
and runs the ``gsea_from_captum`` Enrichr + AD-GWAS recipe on the resulting gene lists.
These tests are GPU-free and NETWORK-FREE: the Enrichr runner is monkeypatched at the
``src.analysis.whole_model.pathway`` seam (so the driver's REAL default wiring is
exercised, only the network call is faked).

They pin:
  * all 3 targets processed and written,
  * the cohort/region output path seam (rosmap flat, seaad per region),
  * the gene lists coming from the per-gene importance ranking through gene_names.npy,
  * ``--skip-enrichr`` producing AD-GWAS-only output with NO Enrichr call,
  * the pinned parameters (background = the full HVG panel, top-k, databases) reaching
    the enrichment call and the provenance block,
  * the all-zero-terms HALT that stops a swallowed Enrichr outage being written out as a
    well-formed "no enriched pathways" result,
  * the FULL post-min_overlap term table persisted per (target, database),
  * the P9 base-support counts + caveat.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import pytest

from src.analysis.whole_model import pathway as pathway_mod

from scripts.resdec_mhe.whole_model import run_pathway_gsea as mod
from tests.support.driver_args import args_for


_TARGETS = ("base", "residual", "composite")
_GENES = ["G0", "G1", "G2", "APOE", "BIN1", "CLU"]


def _write_gene_names(tmp_path):
    path = tmp_path / "gene_names.npy"
    np.save(path, np.array(_GENES, dtype=object), allow_pickle=True)
    return path


def _write_per_gene_json(tmp_path, *, cohort="rosmap", region=None, name="per_gene_importance.json"):
    """A per-gene importance json in the Task-2.3 schema, with a distinct rank per target."""
    path = tmp_path / name
    path.write_text(
        json.dumps(
            {
                "cohort": cohort,
                "region": region,
                "targets": list(_TARGETS),
                "selected_primitive": "occlusion",
                "n_subjects": 42,
                "n_genes": len(_GENES),
                "per_gene_importance": {
                    # descending winner differs per target so the lists are distinguishable;
                    # base carries two EXACT zeros (the P9-restricted support)
                    "base": [0.0, 0.0, 0.3, 0.9, 0.5, 0.4],       # APOE, BIN1, CLU, ...
                    "residual": [0.9, 0.8, 0.1, 0.2, 0.3, 0.4],   # G0, G1, CLU, ...
                    "composite": [0.5, 0.4, 0.3, 0.2, 0.1, 0.9],  # CLU, G0, G1, ...
                },
            }
        )
    )
    return path


def _args(tmp_path, **overrides) -> argparse.Namespace:
    base = dict(
        cohort="rosmap",
        region=None,
        # written lazily so an override does not first clobber the caller's fixture
        per_gene_json=None,
        gene_names_npy=_write_gene_names(tmp_path),
        out_dir=tmp_path / "out",
        top_k_global=3,
        databases=["MSigDB_Hallmark_2020", "Reactome_2022"],
        min_overlap=3,
        top_terms_per_db=2,
        skip_enrichr=False,
    )
    base.update(overrides)
    if base["per_gene_json"] is None:
        base["per_gene_json"] = _write_per_gene_json(tmp_path)
    # DERIVED from the driver's own parser: the dict above is applied as OVERRIDES on top of
    # `build_parser().parse_args([])`, so these deliberate values survive while any dest the
    # parser declares and this dict omits arrives at its REAL default instead of being absent.
    # A hand-built Namespace goes stale the moment the parser gains a dest, and the failure
    # surfaces as AttributeError inside the driver rather than here.
    return args_for(mod, **base)


def _install_fake_enrichr(monkeypatch, calls, *, n_terms=5):
    def _fake(gene_list, database, background=None, min_overlap=3):
        calls.append(
            {
                "gene_list": list(gene_list),
                "database": database,
                "background": None if background is None else list(background),
                "min_overlap": min_overlap,
            }
        )
        return pd.DataFrame(
            {
                "term": [f"{database}_t{i}" for i in range(n_terms)],
                "overlap": ["3"] * n_terms,
                "p_value": [0.001 * (i + 1) for i in range(n_terms)],
                "adjusted_p_value": [0.01 * (i + 1) for i in range(n_terms)],
                "odds_ratio": [2.0] * n_terms,
                "combined_score": [10.0] * n_terms,
                "genes": ["APOE;BIN1;CLU"] * n_terms,
                "database": [database] * n_terms,
            }
        )

    monkeypatch.setattr(pathway_mod, "run_enrichr_for_gene_list", _fake)


# --------------------------------------------------------------------------- #
# Parser defaults + guard
# --------------------------------------------------------------------------- #
def test_parser_defaults_match_the_pinned_gsea_parameters():
    args = mod.build_parser().parse_args([])
    assert args.cohort == "rosmap"
    assert args.region is None
    assert args.top_k_global == 200
    assert args.min_overlap == 3
    assert args.top_terms_per_db == 10
    assert args.databases == [
        "MSigDB_Hallmark_2020",
        "Reactome_2022",
        "KEGG_2021_Human",
    ]
    assert args.skip_enrichr is False
    assert args.gene_names_npy.as_posix().endswith("data/precomputed/gene_names.npy")


def test_seaad_requires_region(tmp_path):
    with pytest.raises(ValueError, match="region"):
        mod.main(_args(tmp_path, cohort="seaad", region=None))


# --------------------------------------------------------------------------- #
# ROSMAP: 3 targets, correct path, pinned parameters
# --------------------------------------------------------------------------- #
def test_rosmap_writes_all_three_targets(monkeypatch, tmp_path):
    calls: list = []
    _install_fake_enrichr(monkeypatch, calls)

    rc = mod.main(_args(tmp_path))
    assert rc == 0

    out = json.loads((tmp_path / "out" / "pathway_gsea.json").read_text())
    assert out["cohort"] == "rosmap"
    assert out["region"] is None
    assert out["targets"] == list(_TARGETS)
    assert out["top_k_global"] == 3
    assert set(out["per_target"]) == set(_TARGETS)

    # Gene lists come from the per-target importance ranking through gene_names.npy.
    assert out["per_target"]["base"]["gene_list"] == ["APOE", "BIN1", "CLU"]
    assert out["per_target"]["residual"]["gene_list"] == ["G0", "G1", "CLU"]
    assert out["per_target"]["composite"]["gene_list"] == ["CLU", "G0", "G1"]

    # One Enrichr call per (target, database), background = the FULL HVG panel.
    assert len(calls) == len(_TARGETS) * 2
    assert all(c["background"] == _GENES for c in calls)
    assert all(c["min_overlap"] == 3 for c in calls)
    assert all(len(c["gene_list"]) == 3 for c in calls)

    for target in _TARGETS:
        block = out["per_target"][target]
        assert set(block["enrichment"]) == {"MSigDB_Hallmark_2020", "Reactome_2022"}
        for terms in block["enrichment"].values():
            assert len(terms) == 2  # top_terms_per_db truncation
            adj = [t["adjusted_p_value"] for t in terms]
            assert adj == sorted(adj)
        # the PRE-truncation count is recorded (5 produced, 2 kept)
        assert block["n_terms_total"] == {
            "MSigDB_Hallmark_2020": 5, "Reactome_2022": 5,
        }
        ov = block["ad_gwas_overlap"]
        assert np.isfinite(ov["p_hypergeometric"])
        assert ov["universe_size"] == len(_GENES)

    # I-3 / P9: the base target's support is restricted (2 exact zeros in the fixture);
    # residual + composite have full-panel support.
    assert out["per_target"]["base"]["n_zero_importance"] == 2
    assert out["per_target"]["base"]["n_nonzero_importance"] == len(_GENES) - 2
    for target in ("residual", "composite"):
        assert out["per_target"][target]["n_zero_importance"] == 0
        assert out["per_target"][target]["n_nonzero_importance"] == len(_GENES)
    caveat = out["caveat"].lower()
    assert "anti-conservative" in caveat
    assert "p9" in caveat


def test_full_term_tables_written_per_target_and_database(monkeypatch, tmp_path):
    """I-2: the complete post-min_overlap frame is persisted; Enrichr libraries are
    versioned server-side so terms below the top-N are unrecoverable on rerun."""
    calls: list = []
    _install_fake_enrichr(monkeypatch, calls, n_terms=5)

    rc = mod.main(_args(tmp_path))
    assert rc == 0

    out_dir = tmp_path / "out"
    for target in _TARGETS:
        for db in ("MSigDB_Hallmark_2020", "Reactome_2022"):
            csv_path = out_dir / f"gsea_{db}_{target}.csv"
            assert csv_path.is_file()
            df = pd.read_csv(csv_path)
            # the FULL 5 rows, not the 2 kept in the JSON
            assert len(df) == 5
            assert list(df["term"]) == [f"{db}_t{i}" for i in range(5)]


def test_all_zero_terms_halts_as_a_probable_network_failure(monkeypatch, tmp_path):
    """I-1: run_enrichr_for_gene_list swallows network errors into an EMPTY frame, so an
    all-zero result must NOT be written out as a genuine 'no enriched pathways'."""
    calls: list = []
    _install_fake_enrichr(monkeypatch, calls, n_terms=0)

    with pytest.raises(ValueError, match="probable network failure"):
        mod.main(_args(tmp_path))
    # nothing claiming a null result was written
    assert not (tmp_path / "out" / "pathway_gsea.json").exists()


def test_a_single_nonempty_database_does_not_halt(monkeypatch, tmp_path):
    """A genuine per-database null is fine as long as SOMETHING came back overall."""
    def _fake(gene_list, database, background=None, min_overlap=3):
        n_terms = 0 if database == "Reactome_2022" else 3
        return pd.DataFrame(
            {
                "term": [f"{database}_t{i}" for i in range(n_terms)],
                "overlap": ["3"] * n_terms,
                "p_value": [0.001] * n_terms,
                "adjusted_p_value": [0.01 * (i + 1) for i in range(n_terms)],
                "odds_ratio": [2.0] * n_terms,
                "combined_score": [10.0] * n_terms,
                "genes": ["APOE;BIN1;CLU"] * n_terms,
                "database": [database] * n_terms,
            }
        )

    monkeypatch.setattr(pathway_mod, "run_enrichr_for_gene_list", _fake)
    rc = mod.main(_args(tmp_path))
    assert rc == 0
    out = json.loads((tmp_path / "out" / "pathway_gsea.json").read_text())
    assert out["per_target"]["base"]["n_terms_total"]["Reactome_2022"] == 0
    assert out["per_target"]["base"]["n_terms_total"]["MSigDB_Hallmark_2020"] == 3


def test_skip_enrichr_does_not_trip_the_all_zero_halt(monkeypatch, tmp_path):
    """The halt is scoped to a real Enrichr attempt; a deliberate skip must still write."""
    monkeypatch.setattr(
        pathway_mod, "run_enrichr_for_gene_list",
        lambda *a, **k: pytest.fail("Enrichr must not run under --skip-enrichr"),
    )
    assert mod.main(_args(tmp_path, skip_enrichr=True)) == 0
    assert (tmp_path / "out" / "pathway_gsea.json").is_file()


def test_rosmap_default_out_dir_is_the_canonical_pathway_dir():
    args = mod.build_parser().parse_args([])
    assert mod._resolve_out_dir(args).as_posix().endswith(
        "outputs/canonical/interpretability/whole_model/pathway"
    )


def test_seaad_default_paths_are_region_scoped():
    args = mod.build_parser().parse_args(["--cohort", "seaad", "--region", "MTG"])
    assert mod._resolve_out_dir(args).as_posix().endswith(
        "outputs/replication/seaad/whole_model/pathway/MTG"
    )
    assert mod._resolve_per_gene_json(args).as_posix().endswith(
        "outputs/replication/seaad/whole_model/per_gene/MTG/per_gene_importance.json"
    )


def test_seaad_writes_to_the_region_directory(monkeypatch, tmp_path):
    calls: list = []
    _install_fake_enrichr(monkeypatch, calls)

    args = _args(
        tmp_path,
        cohort="seaad",
        region="MEC",
        per_gene_json=_write_per_gene_json(
            tmp_path, cohort="seaad", region="MEC", name="seaad_per_gene.json"
        ),
        out_dir=None,
    )
    monkeypatch.setattr(mod, "_SEAAD_OUT_ROOT", tmp_path / "seaad_pathway")
    rc = mod.main(args)
    assert rc == 0

    out_path = tmp_path / "seaad_pathway" / "MEC" / "pathway_gsea.json"
    out = json.loads(out_path.read_text())
    assert out["cohort"] == "seaad"
    assert out["region"] == "MEC"
    assert set(out["per_target"]) == set(_TARGETS)


# --------------------------------------------------------------------------- #
# --skip-enrichr: AD-GWAS only, no network
# --------------------------------------------------------------------------- #
def test_skip_enrichr_yields_gwas_only_without_touching_the_network(monkeypatch, tmp_path):
    def _boom(*a, **k):
        raise AssertionError("Enrichr must NOT be called under --skip-enrichr")

    monkeypatch.setattr(pathway_mod, "run_enrichr_for_gene_list", _boom)

    rc = mod.main(_args(tmp_path, skip_enrichr=True))
    assert rc == 0

    out = json.loads((tmp_path / "out" / "pathway_gsea.json").read_text())
    assert out["databases"] == []
    assert out["provenance"]["enrichr_skipped"] is True
    for target in _TARGETS:
        block = out["per_target"][target]
        assert block["enrichment"] == {}
        assert block["n_terms_total"] == {}
        assert np.isfinite(block["ad_gwas_overlap"]["p_hypergeometric"])
        assert len(block["gene_list"]) == 3
    # no CSVs are produced when no database was queried
    assert list((tmp_path / "out").glob("*.csv")) == []


# --------------------------------------------------------------------------- #
# Provenance / scoring contract + input guards
# --------------------------------------------------------------------------- #
def test_provenance_and_scoring_recorded(monkeypatch, tmp_path):
    calls: list = []
    _install_fake_enrichr(monkeypatch, calls)
    args = _args(tmp_path)
    rc = mod.main(args)
    assert rc == 0

    out = json.loads((tmp_path / "out" / "pathway_gsea.json").read_text())
    prov = out["provenance"]
    assert prov["source_per_gene_json"] == str(args.per_gene_json)
    assert prov["gene_names_npy"] == str(args.gene_names_npy)
    # M-2: provenance.universe_size and ad_gwas_overlap.universe_size are ONE definition
    assert prov["universe_size"] == len(_GENES)
    assert (
        prov["universe_size"]
        == out["per_target"]["base"]["ad_gwas_overlap"]["universe_size"]
    )
    assert prov["min_overlap"] == 3
    assert prov["top_terms_per_db"] == 2
    assert prov["selected_primitive"] == "occlusion"
    assert prov["n_subjects"] == 42
    assert isinstance(prov["elapsed_min"], float)
    assert "git_commit" in prov
    # the scoring string states the ranking rule + the local-hypergeometric background
    scoring = out["scoring"].lower()
    assert "descending" in scoring
    assert "hypergeometric" in scoring


def test_gene_panel_length_mismatch_raises(monkeypatch, tmp_path):
    calls: list = []
    _install_fake_enrichr(monkeypatch, calls)
    short = tmp_path / "short_gene_names.npy"
    np.save(short, np.array(_GENES[:3], dtype=object), allow_pickle=True)
    with pytest.raises(ValueError, match="gene_names"):
        mod.main(_args(tmp_path, gene_names_npy=short))


def test_missing_target_in_per_gene_json_raises(tmp_path):
    path = tmp_path / "base_only_per_gene.json"
    path.write_text(
        json.dumps({"per_gene_importance": {"base": [0.1] * len(_GENES)}})
    )
    with pytest.raises(ValueError, match="residual"):
        mod.main(_args(tmp_path, per_gene_json=path, skip_enrichr=True))


# ─────────────────────────────────────────────────────────────────────────────
# The bracket seam (D206 item 9). Without it the default always pointed at the RAW
# per-gene layer, so a scale-align run needed both --per-gene-json and --out-dir passed
# by hand; getting either wrong silently produced a scale-align enrichment computed from
# RAW importances, or clobbered the raw arm at the same filename.
# ─────────────────────────────────────────────────────────────────────────────

def _bracket_args(cohort="rosmap", bracket="raw", region="MTG"):
    a = mod.build_parser().parse_args([])
    a.cohort, a.bracket, a.region = cohort, bracket, region
    a.out_dir = None
    a.per_gene_json = None
    return a


def test_the_bracket_routes_BOTH_the_input_and_the_output():
    """Routing only the output would read RAW importances into a directory labelled
    scale-align, which is worse than not having the seam: the mislabel is invisible."""
    for cohort in ("rosmap", "seaad"):
        raw_in = mod._resolve_per_gene_json(_bracket_args(cohort, "raw"))
        raw_out = mod._resolve_out_dir(_bracket_args(cohort, "raw"))
        sa_in = mod._resolve_per_gene_json(_bracket_args(cohort, "scale-align"))
        sa_out = mod._resolve_out_dir(_bracket_args(cohort, "scale-align"))

        assert "scale_align" not in str(raw_in) and "scale_align" not in str(raw_out)
        assert "scale_align" in str(sa_in), f"{cohort}: input not routed by bracket"
        assert "scale_align" in str(sa_out), f"{cohort}: output not routed by bracket"
        assert sa_out != raw_out, "the two arms would share a filename"


def test_an_explicit_override_still_wins_over_the_bracket():
    """The deployed scale-align outputs were produced by hand-passing both paths, so the
    override must keep working or those runs become unreproducible."""
    a = _bracket_args("seaad", "scale-align")
    a.per_gene_json = "/tmp/custom/per_gene_importance.json"
    a.out_dir = "/tmp/custom_out"
    assert str(mod._resolve_per_gene_json(a)) == "/tmp/custom/per_gene_importance.json"
    assert str(mod._resolve_out_dir(a)) == "/tmp/custom_out"


def test_the_bracket_defaults_to_RAW_so_deployed_paths_are_unchanged():
    a = mod.build_parser().parse_args([])
    assert a.bracket == "raw"
