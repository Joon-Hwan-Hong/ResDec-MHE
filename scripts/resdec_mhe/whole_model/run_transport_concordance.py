"""Transport concordance + region-invariance driver (whole-model Task 2.7, P12/P2, gate G2).

Reads the already-computed raw-space attribution outputs (Task 2.1 per-CT occlusion,
Task 2.3 per-gene, Task 2.4 pathway, Task 2.5 structural floors) for ROSMAP and each
SEA-AD region and emits ONE json + the raw permutation draws:

  * ROSMAP-vs-region Spearman concordance + its label-permutation null (P12) for every
    target x granularity x bracket, with a BH-adjusted p across the whole comparison
    family,
  * the region-to-region concordance matrix (region-invariance),
  * ``input_driven = observed - floor`` wherever a structural floor exists on BOTH
    sides,
  * the GATE G2 verification block.

PRIMARY reported unit = pathway (P2); per-CT is the coarse headline view and per-gene
feeds pathway.

Brackets (P13): ``raw`` is the PRIMARY bracket and lives at the granularity's own
output dir; a ``scale-align`` arm, when Task 2.6 has produced one, lives in the
``scale_align`` subdirectory (``brackets.bracket_out_dir``). Scale-align is SEA-AD-only
by construction (ROSMAP is the reference cohort), so the scale-align concordance
compares the RAW ROSMAP reference against the scale-aligned region, which is exactly
what the bracket asks (does the region's transport concordance survive rescaling the
region's encoder inputs onto ROSMAP's per-gene magnitudes). A bracket with no outputs
on disk is SKIPPED and recorded in ``missing_inputs``, never silently dropped. Floor
subtraction is RAW-ONLY: Task 2.5 has no bracket flag, so no scale-align floor exists
and a raw floor must never be subtracted from a scale-aligned observed value.

Gate G2 ("structural floors + label-perm null + random-model control all COMPUTED +
FINITE, and G1 still holds") is verified explicitly and FAILS CLOSED. It requires, on
top of the three Task-2.5 items and the G1 anchor:

  * the FULL region roster (an operator-supplied ``--regions`` subset cannot certify
    the gate: it is recorded as scope PARTIAL and fails),
  * every loaded input to SELF-IDENTIFY as the cohort/region its path implies (a
    copied, symlinked or mis-pathed floor would otherwise certify G2 and corrupt every
    input_driven concordance) -- a mismatch RAISES,
  * the concordance outputs themselves present for the primary bracket and finite (a
    gate that certifies while every concordance is missing or NaN is meaningless).

At the time of writing the ROSMAP structural floor has not been computed, so
``g2_met`` is false and the breakdown names the ROSMAP floor.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np

_WORKTREE_ROOT = Path(__file__).resolve().parents[3]
if str(_WORKTREE_ROOT) not in sys.path:
    sys.path.insert(0, str(_WORKTREE_ROOT))

from src.analysis.cohort_inference.fdr import bh_fdr
from src.analysis.replication.transport_permutation_null import _MIN_PERM
from src.analysis.whole_model.brackets import RAW, SCALE_ALIGN, bracket_out_dir
from src.analysis.whole_model.structural_floor import SHUFFLE_KINDS
from src.analysis.whole_model.transport_concordance import (
    align_scores,
    concordance,
    concordance_with_null,
    input_driven,
    pathway_scores,
    per_ct_scores,
    per_gene_scores,
    region_matrix,
)
from src.utils.provenance import git_sha

logger = logging.getLogger("run_transport_concordance")

TARGETS = ("base", "residual", "composite")
REGIONS = ("DFC", "MTG", "MEC", "AnG", "FI", "HIP", "ITG", "LEC", "STG", "V1C")
BRACKETS = (RAW, SCALE_ALIGN)

ROSMAP_ROOT_DEFAULT = _WORKTREE_ROOT / "outputs/canonical/interpretability/whole_model"
SEAAD_ROOT_DEFAULT = _WORKTREE_ROOT / "outputs/replication/seaad/whole_model"
ANCHOR_DEFAULT = (
    _WORKTREE_ROOT
    / "outputs/canonical/interpretability/_fidelity_anchor/fidelity_anchor_report.json"
)
OUT_DEFAULT = ROSMAP_ROOT_DEFAULT / "transport_concordance"

# granularity -> (subdirectory, filename, scores-from-json builder)
GRANULARITIES: dict[str, tuple[str, str, Callable]] = {
    "per_ct": ("occlusion", "occlusion_per_ct_importance.json", per_ct_scores),
    "per_gene": ("per_gene", "per_gene_importance.json", per_gene_scores),
    "pathway": ("pathway", "pathway_gsea.json", pathway_scores),
}
# Per-CT and per-gene units are a FIXED cell-type order / gene panel shared by both
# cohorts, so a unit-set difference is a wiring error and must raise (fill=None).
# Pathway term sets legitimately differ between cohorts, so they union with the
# absent-term fill. The SAME fill governs the region-to-region matrix.
_FILL = {"per_ct": None, "per_gene": None, "pathway": 0.0}

PRIMARY_GRANULARITY = "pathway"
PRIMARY_BRACKET = RAW

_SCORING = (
    "Transport concordance (P12) = Spearman of the per-unit score vector, ROSMAP vs "
    "each SEA-AD region, with units aligned by NAME (per-CT cell type; pathway "
    "'<database>::<term>') or by PANEL INDEX (per-gene), never by independently sorting "
    "the two vectors. Pathway score = 1 - adjusted_p_value (rank-identical to "
    "-log10(adjusted p) for every adjusted p above the float64 resolution of 1, and "
    "finite at p=0); a term reported by only one cohort is filled at 0.0 (= no "
    "enrichment evidence) over the UNION of the two term sets, counted per comparison "
    "as n_filled_rosmap / n_filled_region. IMPORTANT pathway-universe caveat: the "
    "enrichment block of pathway_gsea.json read here is TRUNCATED to the top terms per "
    "database by adjusted p (the pre-truncation count is n_terms_total, recorded per "
    "comparison; the full post-min_overlap table is written alongside as "
    "gsea_<database>_<target>.csv and is NOT read), so a filled term means either 'not "
    "enriched' or 'enriched but below the retained cut' in that cohort, and the "
    "reported pathway concordance is conditional on that truncated universe. "
    "Permutation null permutes the REGION score labels (ROSMAP held fixed), n >= 1000, "
    "add-one upper-tail p; ONE seed is reused for every region/target/granularity, so "
    "all comparisons share the same permutation orders (the EXP-073 shared-permutation "
    "pattern: it preserves the cross-comparison correlation and keeps the family "
    "honestly wide, at the cost of p-values that are dependent across regions). "
    "Multiplicity: p_bh is the Benjamini-Hochberg adjustment over the WHOLE family of "
    "n_comparisons ROSMAP-vs-region p-values in this file (raw p secondary, per the "
    "EXP-070 robust-null-FDR-primary precedent). Input-driven = observed - floor, where "
    "the floor is the SAME concordance computed on the two cohorts' structural-floor "
    "vectors and therefore needs a floor on BOTH sides; floors are per-CT and RAW-only "
    "(Task 2.5 has no bracket arm). Region-to-region matrix = the same statistic "
    "between every pair of regions (region-invariance). PRIMARY reported unit = pathway "
    "(P2); per-CT is the coarse headline view and per-gene feeds pathway."
)


class CorruptInputError(RuntimeError):
    """A required input json exists but could not be parsed (e.g. a partial write)."""


# --------------------------------------------------------------------------- #
# input loading
# --------------------------------------------------------------------------- #
def granularity_path(root: Path, granularity: str, bracket: str, region: str | None) -> Path:
    """Path of one granularity's summary json for a cohort root / bracket / region."""
    subdir, filename, _ = GRANULARITIES[granularity]
    base = Path(root) / subdir
    if region is not None:
        base = base / region
    return bracket_out_dir(base, bracket) / filename


def load_json(
    path: Path, *, cohort: str | None = None, region: str | None = None
) -> dict | None:
    """Parsed json, or None when the file does not exist (a missing INPUT, not an error).

    Parameters
    ----------
    cohort, region
        The identity the PATH implies. When ``cohort`` is given the payload must
        self-identify with exactly that ``cohort``/``region`` pair and a mismatch (or a
        missing stamp) RAISES: every whole-model producer stamps both fields, so a
        payload that disagrees with its path is a copied / symlinked / mis-pathed file,
        which would silently certify G2 on another region's floor and corrupt every
        input-driven concordance. Pass ``cohort=None`` for a file with no cohort
        identity (the G1 fidelity-anchor report).

    Raises
    ------
    CorruptInputError
        The file exists but does not parse (a partial write is an explicit threat model
        for this gate; the caller maps it to a CORRUPT status rather than dying).
    """
    path = Path(path)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise CorruptInputError(f"{path}: {exc}") from exc
    if cohort is not None:
        _check_identity(payload, path, cohort, region)
    return payload


def _check_identity(payload: dict, path: Path, cohort: str, region: str | None) -> None:
    if "cohort" not in payload or "region" not in payload:
        raise ValueError(
            f"{path} does not self-identify (missing 'cohort'/'region'); every "
            "whole-model producer stamps both, so an unstamped payload cannot be "
            "verified against the path it was loaded from"
        )
    if payload["cohort"] != cohort or payload["region"] != region:
        raise ValueError(
            f"{path} self-identifies as cohort={payload['cohort']!r} "
            f"region={payload['region']!r} but its path implies cohort={cohort!r} "
            f"region={region!r}; refusing to score a mis-pathed / copied input"
        )


def _scores(granularity: str, payload: dict, target: str) -> dict[str, float]:
    return GRANULARITIES[granularity][2](payload, target)


def _n_terms_total(granularity: str, payload: dict | None, target: str):
    """Pathway pre-truncation term count for ``target`` (None for other granularities)."""
    if granularity != "pathway" or payload is None:
        return None
    block = payload.get("per_target", {}).get(target, {}).get("n_terms_total")
    if not isinstance(block, dict):
        return None
    return {db: int(n) for db, n in block.items()}


def collect_vectors(
    rosmap_root: Path,
    seaad_root: Path,
    regions,
    granularity: str,
    bracket: str,
    target: str,
    missing: list[str],
    corrupt: list[str],
) -> tuple[dict | None, dict[str, dict]]:
    """ROSMAP + per-region unit maps for one (granularity, bracket, target).

    ROSMAP is always the RAW bracket: scale-align rescales SEA-AD onto ROSMAP and is
    undefined on the reference cohort (``brackets.validate_bracket``). Each entry is
    ``{"scores", "n_terms_total"}``. A path that does not exist is appended to
    ``missing``; a path that does not parse is appended to ``corrupt``. Both are
    omitted from the result, never silently defaulted.
    """
    ros_path = granularity_path(rosmap_root, granularity, RAW, None)
    ros_entry = None
    try:
        ros_payload = load_json(ros_path, cohort="rosmap", region=None)
    except CorruptInputError as exc:
        corrupt.append(str(exc))
        ros_payload = None
    if ros_payload is None:
        missing.append(str(ros_path))
    else:
        ros_entry = {
            "scores": _scores(granularity, ros_payload, target),
            "n_terms_total": _n_terms_total(granularity, ros_payload, target),
        }

    region_entries: dict[str, dict] = {}
    for region in regions:
        path = granularity_path(seaad_root, granularity, bracket, region)
        try:
            payload = load_json(path, cohort="seaad", region=region)
        except CorruptInputError as exc:
            corrupt.append(str(exc))
            continue
        if payload is None:
            missing.append(str(path))
            continue
        region_entries[region] = {
            "scores": _scores(granularity, payload, target),
            "n_terms_total": _n_terms_total(granularity, payload, target),
        }
    return ros_entry, region_entries


# --------------------------------------------------------------------------- #
# floors
# --------------------------------------------------------------------------- #
def _floor_ct_scores(
    floor_payload: dict, shuffle: str, target: str
) -> dict[str, float] | None:
    """Per-CT unit map of one structural-floor arm, or None when that arm is absent.

    An absent arm is a MISSING floor (the G2 block reports it as such); it must not be
    silently read as a zero floor.
    """
    block = floor_payload.get("structural_floor", {}).get(shuffle)
    if block is None:
        return None
    return per_ct_scores(
        {"cell_types": floor_payload["cell_types"], "per_ct_importance": block["per_ct_importance"]},
        target,
    )


def floor_concordances(
    rosmap_floor: dict | None,
    region_floors: dict[str, dict],
    target: str,
    observed: dict[str, dict],
) -> dict:
    """``input_driven = observed - floor`` per shuffle arm, where BOTH floors exist.

    The structural floor is a PER-CT quantity (Task 2.5 emits ``per_ct_importance``
    only), so floor subtraction applies to the per-CT granularity alone; the other two
    granularities report the permutation null without a floor. A missing floor on
    either side is reported as ``floor_available: False`` with the reason, never as a
    floor of 0 (which would silently equate "no floor" with "no structural bias").
    """
    out: dict[str, dict] = {}
    for shuffle in SHUFFLE_KINDS:
        # Built ONCE per shuffle arm: the ROSMAP floor vector does not vary by region.
        ros_floor_scores = (
            None if rosmap_floor is None
            else _floor_ct_scores(rosmap_floor, shuffle, target)
        )
        arm: dict[str, dict] = {}
        for region, region_floor in region_floors.items():
            if region not in observed:
                continue
            region_floor_scores = _floor_ct_scores(region_floor, shuffle, target)
            if ros_floor_scores is None or region_floor_scores is None:
                arm[region] = {
                    "floor_available": False,
                    "reason": (
                        f"ROSMAP structural floor ({shuffle}) not computed"
                        if ros_floor_scores is None
                        else f"region structural floor ({shuffle}) not computed"
                    ),
                }
                continue
            _, ros_vec, reg_vec = align_scores(
                ros_floor_scores, region_floor_scores, fill=None
            )
            floor_conc = concordance(ros_vec, reg_vec)
            arm[region] = {
                "floor_available": True,
                "floor_concordance": floor_conc,
                "observed_concordance": observed[region]["spearman"],
                "input_driven_concordance": input_driven(
                    observed[region]["spearman"], floor_conc
                ),
            }
        out[shuffle] = arm
    return out


def _no_floor_block(observed: dict[str, dict], bracket: str) -> dict:
    """The floor block for a non-RAW bracket: unavailable, with the reason."""
    reason = (
        f"no {bracket} structural floor exists (Task 2.5 is raw-bracket only), and a "
        "raw floor must not be subtracted from a bracketed observed concordance"
    )
    return {
        shuffle: {
            region: {"floor_available": False, "reason": reason} for region in observed
        }
        for shuffle in SHUFFLE_KINDS
    }


# --------------------------------------------------------------------------- #
# gate G2
# --------------------------------------------------------------------------- #
def _finite_nested(payload) -> bool:
    """True when every numeric leaf under ``payload`` is finite (and at least one exists)."""
    values: list[float] = []

    def walk(node) -> bool:
        if isinstance(node, dict):
            return all(walk(v) for v in node.values())
        if isinstance(node, (list, tuple)):
            return all(walk(v) for v in node)
        if isinstance(node, bool) or node is None or isinstance(node, str):
            return True
        if isinstance(node, (int, float, np.floating, np.integer)):
            values.append(float(node))
            return bool(np.isfinite(float(node)))
        return True

    return walk(payload) and bool(values)


def nonfinite_result_paths(results: dict) -> list[str]:
    """Dotted paths of every non-finite reported concordance / p / input-driven value.

    The Task-2.5 driver refuses to write a non-finite quantity (``_assert_finite``);
    this is the Task-2.7 equivalent, except that the offending entries are NAMED and
    routed into the gate rather than raising, so a partially degenerate family is
    reported in full instead of leaving no output at all.
    """
    bad: list[str] = []

    def check(value, path: str) -> None:
        if value is None or not np.isfinite(float(value)):
            bad.append(path)

    for bracket, bracket_block in results.items():
        for granularity, gran_block in bracket_block.items():
            for target, block in gran_block.items():
                stem = f"{bracket}.{granularity}.{target}"
                for region, res in block["rosmap_vs_region"].items():
                    for field in ("spearman", "p", "p_bh"):
                        check(res.get(field), f"{stem}.rosmap_vs_region.{region}.{field}")
                for shuffle, arm in block.get("floor", {}).items():
                    for region, entry in arm.items():
                        if entry.get("floor_available"):
                            check(
                                entry["input_driven_concordance"],
                                f"{stem}.floor.{shuffle}.{region}.input_driven_concordance",
                            )
    return bad


def verify_g2(
    rosmap_floor: dict | None,
    region_floors: dict[str, dict | None],
    anchor_report: dict | None,
    *,
    results: dict,
    regions_evaluated,
    corrupt_floors: dict[str, str] | None = None,
) -> dict:
    """Explicit GATE G2 verification with a per-item, per-cohort/region breakdown.

    Fails CLOSED on every one of:
      (i)   both structural-floor shuffles (P-floor: gene_axis + marginal_matched)
            missing / non-finite, for ROSMAP or ANY region,
      (ii)  the label-permutation null missing / non-finite / built with < 1000 draws,
      (iii) the random-model control missing / non-finite,
      (iv)  the G1 fidelity anchor missing or no longer all_pass ("G1 still holds"),
      (v)   an INCOMPLETE region roster: an operator-supplied ``--regions`` subset is
            recorded as scope PARTIAL and cannot certify the gate,
      (vi)  the concordance outputs themselves absent for the primary bracket, or any
            reported concordance / p / input-driven value non-finite.
    """
    corrupt_floors = corrupt_floors or {}
    items: dict[str, dict] = {}
    entries = [("rosmap", rosmap_floor)] + [(r, region_floors[r]) for r in region_floors]
    for name, payload in entries:
        if name in corrupt_floors:
            items[name] = {
                "structural_floor": {k: "CORRUPT (structural_floor.json)" for k in SHUFFLE_KINDS},
                "label_permutation_null": "CORRUPT (structural_floor.json)",
                "random_model_control": "CORRUPT (structural_floor.json)",
                "detail": corrupt_floors[name],
                "ok": False,
            }
            continue
        if payload is None:
            items[name] = {
                "structural_floor": {k: "MISSING (no structural_floor.json)" for k in SHUFFLE_KINDS},
                "label_permutation_null": "MISSING (no structural_floor.json)",
                "random_model_control": "MISSING (no structural_floor.json)",
                "ok": False,
            }
            continue
        floors = payload.get("structural_floor", {})
        floor_status = {}
        for kind in SHUFFLE_KINDS:
            if kind not in floors:
                floor_status[kind] = f"MISSING (structural_floor.{kind})"
            elif not _finite_nested(floors[kind]):
                floor_status[kind] = f"NON-FINITE (structural_floor.{kind})"
            else:
                floor_status[kind] = "ok"
        null_block = payload.get("label_permutation_null")
        floor_n_perm = payload.get("provenance", {}).get("n_perm")
        if not null_block:
            null_status = "MISSING (label_permutation_null)"
        elif not _finite_nested(null_block):
            null_status = "NON-FINITE (label_permutation_null)"
        elif floor_n_perm is None:
            null_status = "MISSING (provenance.n_perm; cannot verify P12 >= 1000 draws)"
        elif int(floor_n_perm) < _MIN_PERM:
            null_status = (
                f"UNDER-POWERED (provenance.n_perm={int(floor_n_perm)} < {_MIN_PERM}, P12)"
            )
        else:
            null_status = "ok"
        control_block = payload.get("random_model_control")
        control_status = (
            "MISSING (random_model_control)"
            if not control_block
            else ("ok" if _finite_nested(control_block) else "NON-FINITE (random_model_control)")
        )
        items[name] = {
            "structural_floor": floor_status,
            "label_permutation_null": null_status,
            "random_model_control": control_status,
            "ok": (
                all(v == "ok" for v in floor_status.values())
                and null_status == "ok"
                and control_status == "ok"
            ),
        }

    g1_ok = bool(anchor_report is not None and anchor_report.get("all_pass") is True)
    g1_status = {
        "all_pass": None if anchor_report is None else anchor_report.get("all_pass"),
        "status": "ok" if g1_ok else "MISSING or NOT all_pass (G1 fidelity anchor)",
    }

    evaluated = list(regions_evaluated)
    scope_complete = set(evaluated) == set(REGIONS)
    scope = {
        "regions_expected": list(REGIONS),
        "regions_evaluated": evaluated,
        "complete": scope_complete,
        "status": "ok" if scope_complete else "PARTIAL (an incomplete region roster cannot certify G2)",
    }

    # "Present" means an actual ROSMAP-vs-region comparison exists, not merely that the
    # granularity block was created (a region-only run leaves the comparisons empty).
    primary = results.get(PRIMARY_BRACKET, {})
    primary_present = bool(primary) and all(
        any(block["rosmap_vs_region"] for block in primary.get(g, {}).values())
        for g in GRANULARITIES
    )
    nonfinite = nonfinite_result_paths(results)
    outputs = {
        "primary_bracket": PRIMARY_BRACKET,
        "primary_bracket_all_granularities_present": primary_present,
        "n_nonfinite": len(nonfinite),
        "nonfinite": nonfinite[:20],
        "status": (
            "ok"
            if primary_present and not nonfinite
            else (
                "MISSING (no concordance output for the primary bracket)"
                if not primary_present
                else f"NON-FINITE ({len(nonfinite)} reported value(s))"
            )
        ),
    }

    missing = sorted(name for name, item in items.items() if not item["ok"])
    return {
        "g2_met": bool(
            g1_ok and not missing and scope_complete and outputs["status"] == "ok"
        ),
        "criterion": (
            "structural floors (both shuffles) + label-perm null (>= 1000 draws) + "
            "random-model control all COMPUTED and FINITE for every cohort/region, over "
            "the FULL region roster, with the primary-bracket concordances present and "
            "finite, and G1 still holds"
        ),
        "g1_still_holds": g1_status,
        "scope": scope,
        "concordance_outputs": outputs,
        "failing_cohorts_regions": missing,
        "per_cohort_region": items,
    }


# --------------------------------------------------------------------------- #
# assembly
# --------------------------------------------------------------------------- #
def build_results(
    args: argparse.Namespace, missing: list[str], corrupt: list[str]
) -> tuple[dict, dict[str, np.ndarray]]:
    """Concordance + null + region matrix for every combination, plus the null draws."""
    results: dict[str, dict] = {}
    null_arrays: dict[str, np.ndarray] = {}
    for bracket in args.brackets:
        bracket_block: dict[str, dict] = {}
        for granularity in GRANULARITIES:
            gran_block: dict[str, dict] = {}
            for target in args.targets:
                ros_entry, region_entries = collect_vectors(
                    args.rosmap_root, args.seaad_root, args.regions,
                    granularity, bracket, target, missing, corrupt,
                )
                if not region_entries:
                    continue
                rosmap_vs_region: dict[str, dict] = {}
                if ros_entry is not None:
                    for region, entry in region_entries.items():
                        names, vec_r, vec_s = align_scores(
                            ros_entry["scores"], entry["scores"], fill=_FILL[granularity]
                        )
                        res = concordance_with_null(
                            vec_r, vec_s, n_perm=args.n_perm, seed=args.seed
                        )
                        key = f"{bracket.replace('-', '_')}__{granularity}__{target}__{region}"
                        null_arrays[key] = res.pop("null")
                        res["n_filled_rosmap"] = int(
                            sum(1 for n in names if n not in ros_entry["scores"])
                        )
                        res["n_filled_region"] = int(
                            sum(1 for n in names if n not in entry["scores"])
                        )
                        if granularity == "pathway":
                            res["n_terms_total_rosmap"] = ros_entry["n_terms_total"]
                            res["n_terms_total_region"] = entry["n_terms_total"]
                        rosmap_vs_region[region] = res
                gran_block[target] = {
                    "rosmap_vs_region": rosmap_vs_region,
                    "region_matrix": region_matrix(
                        {r: e["scores"] for r, e in region_entries.items()},
                        fill=_FILL[granularity],
                    ),
                }
            if gran_block:
                bracket_block[granularity] = gran_block
        if bracket_block:
            results[bracket] = bracket_block
    return results, null_arrays


def attach_bh(results: dict) -> int:
    """Add ``p_bh`` to every ROSMAP-vs-region record (BH over the WHOLE file's family).

    Multiplicity is real here (up to 3 targets x 3 granularities x 10 regions x 2
    brackets), and the project precedent (EXP-070) reports an FDR-adjusted p as primary,
    so the adjustment spans every comparison written to this file. Returns the family
    size.
    """
    records = [
        res
        for bracket_block in results.values()
        for gran_block in bracket_block.values()
        for block in gran_block.values()
        for res in block["rosmap_vs_region"].values()
    ]
    if not records:
        return 0
    adjusted = bh_fdr(np.array([r["p"] for r in records], dtype=float))
    for res, p_bh in zip(records, adjusted):
        res["p_bh"] = float(p_bh)
    return len(records)


def attach_floors(
    results: dict, args: argparse.Namespace, missing: list[str], corrupt: list[str]
) -> tuple[dict, dict | None, dict, dict[str, str]]:
    """Add the per-CT floor subtraction (RAW bracket only) and return the floor payloads."""
    corrupt_floors: dict[str, str] = {}
    ros_floor_path = Path(args.rosmap_root) / "structural_floor" / "structural_floor.json"
    try:
        rosmap_floor = load_json(ros_floor_path, cohort="rosmap", region=None)
    except CorruptInputError as exc:
        corrupt.append(str(exc))
        corrupt_floors["rosmap"] = str(exc)
        rosmap_floor = None
    if rosmap_floor is None and "rosmap" not in corrupt_floors:
        missing.append(str(ros_floor_path))

    region_floors: dict[str, dict | None] = {}
    for region in args.regions:
        path = Path(args.seaad_root) / "structural_floor" / region / "structural_floor.json"
        try:
            payload = load_json(path, cohort="seaad", region=region)
        except CorruptInputError as exc:
            corrupt.append(str(exc))
            corrupt_floors[region] = str(exc)
            payload = None
        else:
            if payload is None:
                missing.append(str(path))
        region_floors[region] = payload

    present = {r: p for r, p in region_floors.items() if p is not None}
    for bracket, bracket_block in results.items():
        for target, block in bracket_block.get("per_ct", {}).items():
            block["floor"] = (
                floor_concordances(
                    rosmap_floor, present, target, block["rosmap_vs_region"]
                )
                if bracket == RAW
                else _no_floor_block(block["rosmap_vs_region"], bracket)
            )
    return results, rosmap_floor, region_floors, corrupt_floors


def build_summary(args: argparse.Namespace) -> tuple[dict, dict[str, np.ndarray]]:
    """The output payload + the per-comparison permutation draws for the npz."""
    missing: list[str] = []
    corrupt: list[str] = []
    results, null_arrays = build_results(args, missing, corrupt)
    n_comparisons = attach_bh(results)
    results, rosmap_floor, region_floors, corrupt_floors = attach_floors(
        results, args, missing, corrupt
    )

    try:
        anchor_report = load_json(args.anchor_report)
    except CorruptInputError as exc:
        corrupt.append(str(exc))
        anchor_report = None
    if anchor_report is None and not any(str(args.anchor_report) in c for c in corrupt):
        missing.append(str(args.anchor_report))

    gate = verify_g2(
        rosmap_floor,
        region_floors,
        anchor_report,
        results=results,
        regions_evaluated=args.regions,
        corrupt_floors=corrupt_floors,
    )

    summary = {
        "targets": list(args.targets),
        "regions": list(args.regions),
        "granularities": list(GRANULARITIES),
        "primary_granularity": PRIMARY_GRANULARITY,
        "primary_bracket": PRIMARY_BRACKET,
        "brackets": list(args.brackets),
        "n_comparisons": n_comparisons,
        "results": results,
        "gate_g2": gate,
        "missing_inputs": sorted(set(missing)),
        "corrupt_inputs": sorted(set(corrupt)),
        "scoring": _SCORING,
        "provenance": {
            "git_commit": git_sha(_WORKTREE_ROOT),
            "n_perm": int(args.n_perm),
            "seed": int(args.seed),
            # Overwritten by main() with the measured wall time; a direct
            # build_summary() call (tests, notebooks) reports 0.
            "elapsed_min": 0.0,
            "rosmap_root": str(args.rosmap_root),
            "seaad_root": str(args.seaad_root),
            "anchor_report": str(args.anchor_report),
            "null_draws": (
                "transport_concordance_nulls.npz, keyed "
                "<bracket>__<granularity>__<target>__<region>, so every add-one p can be "
                "re-derived from its draws"
            ),
            "inputs": {
                granularity: {
                    "rosmap": str(granularity_path(args.rosmap_root, granularity, RAW, None)),
                    "seaad": str(
                        granularity_path(args.seaad_root, granularity, RAW, "<region>")
                    ),
                }
                for granularity in GRANULARITIES
            },
        },
    }
    return summary, null_arrays


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--rosmap-root", type=Path, default=ROSMAP_ROOT_DEFAULT)
    p.add_argument("--seaad-root", type=Path, default=SEAAD_ROOT_DEFAULT)
    p.add_argument(
        "--anchor-report", type=Path, default=ANCHOR_DEFAULT,
        help="Phase-1 G1 fidelity anchor report; G2 requires its all_pass to still hold.",
    )
    p.add_argument("--out-dir", type=Path, default=OUT_DEFAULT)
    p.add_argument(
        "--regions", nargs="+", default=list(REGIONS),
        help="Regions to score. A SUBSET of the full roster cannot certify G2 (the gate "
             "records scope PARTIAL and fails).",
    )
    p.add_argument("--targets", nargs="+", default=list(TARGETS))
    p.add_argument(
        "--brackets", nargs="+", default=list(BRACKETS), choices=list(BRACKETS),
        help="P13 brackets to report. 'raw' is PRIMARY; a bracket with no outputs on "
             "disk is skipped and recorded in missing_inputs.",
    )
    p.add_argument(
        "--n-perm", type=int, default=1000,
        help="Label-permutation draws for the concordance null (P12 requires >= 1000).",
    )
    p.add_argument("--seed", type=int, default=42)
    return p


def main(args: argparse.Namespace) -> int:
    if args.n_perm < _MIN_PERM:
        raise ValueError(
            f"--n-perm must be >= {_MIN_PERM} for a stable add-one empirical p (P12); "
            f"got {args.n_perm}."
        )
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

    t_start = time.time()
    summary, null_arrays = build_summary(args)
    summary["provenance"]["elapsed_min"] = round((time.time() - t_start) / 60.0, 2)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "transport_concordance_nulls.npz", **null_arrays)
    (out_dir / "transport_concordance.json").write_text(json.dumps(summary, indent=2))

    gate = summary["gate_g2"]
    logger.info("wrote %s", out_dir / "transport_concordance.json")
    logger.info(
        "GATE G2: %s%s",
        "MET" if gate["g2_met"] else "NOT MET",
        "" if gate["g2_met"] else (
            f" -- failing: {gate['failing_cohorts_regions']} "
            f"| G1: {gate['g1_still_holds']['status']} "
            f"| scope: {gate['scope']['status']} "
            f"| outputs: {gate['concordance_outputs']['status']}"
        ),
    )
    for label, entries in (
        ("missing", summary["missing_inputs"]), ("corrupt", summary["corrupt_inputs"])
    ):
        if entries:
            logger.warning("%d %s input(s); first: %s", len(entries), label, entries[0])
    return 0


if __name__ == "__main__":
    raise SystemExit(main(build_parser().parse_args()))
