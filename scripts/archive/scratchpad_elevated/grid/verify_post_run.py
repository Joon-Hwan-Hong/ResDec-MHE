#!/usr/bin/env python
"""RUNBOOK section 11 items 4-6 and section 14: per-artifact stamp checks and the G1 anchor.

Items 1-3 (lane sentinels, the consumer paths, the deployed md5) are covered by the lane
files, ``dryparse_grid.py`` and ``md5sum``. What is left is the part no aggregate check can
see: whether each artifact's OWN stamps describe the invocation that was meant to produce it.
A grid can complete with every file present and every file mislabelled.

G1 is a TOLERANCE, per-CT Spearman >= 0.99, never bit-equality: the producer's forward runs
``scatter_add_`` on CUDA, which is not deterministic, so an equality bar would fail on correct
output.

Phase selection is EXPLICIT and is always printed. ``--phases auto`` (the default) verifies
every phase that has at least one summary on disk, so the tool run against a grid where a
later phase has not been produced reports the phases it covered instead of failing on files
no one asked it about. Inside a SELECTED phase a missing summary is a failure, never a skip:
silently passing over an absent artifact is the one outcome worse than failing.

    .venv/bin/python .scratchpad/grid/verify_post_run.py
    .venv/bin/python .scratchpad/grid/verify_post_run.py --phases C
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

G = Path("/host/milan/tank/Joon/proj_ml_snrna")
sys.path.insert(0, str(G / ".scratchpad/grid"))
import grid_manifest as gm  # noqa: E402

N_FOLDS = 5
N_CELL_TYPES = 31
ROSMAP_N = 516
SEAAD_ENCODER_CHUNK = 6
G1_MIN = 0.99
DEPLOYED_IG = G / "outputs/canonical/interpretability/captum_ig/composite_attribution_summary.json"

PHASES = ("A", "B", "C")

# run_attention_attribution.READOUTS, and fold_ensemble's two estimand names. Restated
# rather than imported because this file must stay CPU-only and importable without the
# torch stack the producer pulls at module scope.
READOUTS = ("attnlrp", "gmar", "gaf_af", "gaf_gf", "gaf_agf")
PRIMARY_ESTIMAND = "signed_mean_then_abs"
ABSFIRST_ESTIMAND = "abs_first"

# The seaad-only stamps. Their ABSENCE on ROSMAP is load-bearing: ``fold_ensembled``'s
# presence is the content-derived cohort discriminator the transport consumer branches on,
# so one of these appearing on a ROSMAP summary kills that guard with no error anywhere.
SEAAD_ONLY_STAMPS = ("fold_ensembled", "n_folds_ensembled", "folds_ensembled",
                     "encoder_chunk_size")

fails: list[str] = []


def check(ok: bool, label: str) -> None:
    if not ok:
        fails.append(label)


def summary_paths(inv) -> list[Path]:
    """The summary jsons one invocation must leave behind.

    Drives the presence probe that selects phases under ``auto``, and must therefore list
    the same files each phase's own loop reports missing: a phase judged absent by one file
    set and verified against another would go unchecked with nothing saying so. The
    abs-first sidecar is seaad-only for the same reason ``grid_manifest._absfirst_output``
    is: a ROSMAP fold set partitions the cohort, so there is no collapse and no second
    reading of it.
    """
    d = G / inv.resolved_dir
    if inv.phase == "A":
        return [d / "composite_attribution_summary.json"]
    if inv.phase == "B":
        return [d / "gradientshap_attribution_summary.json",
                d / "smoothgrad_attribution_summary.json"]
    out = [d / gm.ATTENTION_SUMMARY]
    if inv.cohort == "seaad":
        out.append(d / gm.ATTENTION_ABSFIRST_SUMMARY)
    return out


def phases_on_disk(invs) -> list[str]:
    return [p for p in PHASES
            if any(q.exists() for i in invs if i.phase == p for q in summary_paths(i))]


def attention_summary_failures(s: dict, *, inv, estimand: str, where: str) -> list[str]:
    """Every stamp and readout check for ONE attention summary, as failure labels.

    Pure over the payload, so each check can be exercised against a constructed fixture
    that differs from a valid summary in exactly the one variable the check reads.
    """
    bad: list[str] = []

    def want(ok: bool, label: str) -> None:
        if not ok:
            bad.append(label)

    # Stamps are FLAT. This producer ALSO writes a nested ``provenance`` block, and that
    # block holds git and path provenance only, so the ``summary.get("provenance", summary)``
    # idiom the gradient phases use would read every arm stamp as absent here.
    nested = s.get("provenance")
    if isinstance(nested, dict):
        strayed = sorted(set(nested) & ({"cohort", "region", "input_shuffle", "estimand"}
                                        | set(SEAAD_ONLY_STAMPS)))
        want(not strayed, f"{where}: stamps moved into the nested provenance block {strayed}")

    want(s.get("cohort") == inv.cohort, f"{where}: cohort stamp {s.get('cohort')!r}")
    want(s.get("input_shuffle") == inv.arm,
         f"{where}: input_shuffle stamp {s.get('input_shuffle')!r}")
    want(s.get("estimand") == estimand, f"{where}: estimand stamp {s.get('estimand')!r}")
    want(int(s.get("n_cell_types", -1)) == N_CELL_TYPES,
         f"{where}: n_cell_types {s.get('n_cell_types')} != {N_CELL_TYPES}")

    if inv.cohort == "seaad":
        want(s.get("region") == inv.region, f"{where}: region stamp {s.get('region')!r}")
        want(int(s.get("n_subjects", -1)) == int(inv.roster_n),
             f"{where}: n_subjects {s.get('n_subjects')} != roster {inv.roster_n}")
        want(s.get("fold_ensembled") is True,
             f"{where}: fold_ensembled {s.get('fold_ensembled')!r}")
        want(list(s.get("folds_ensembled") or []) == list(range(N_FOLDS)),
             f"{where}: folds_ensembled {s.get('folds_ensembled')!r}")
        want(s.get("n_folds_ensembled") == N_FOLDS,
             f"{where}: n_folds_ensembled {s.get('n_folds_ensembled')!r}")
        want(s.get("encoder_chunk_size") == SEAAD_ENCODER_CHUNK,
             f"{where}: encoder_chunk_size {s.get('encoder_chunk_size')!r}")
    else:
        want("region" in s and s["region"] is None,
             f"{where}: region stamp {s.get('region', '<absent>')!r}, want null")
        want(int(s.get("n_subjects", -1)) == ROSMAP_N,
             f"{where}: n_subjects {s.get('n_subjects')} != {ROSMAP_N}")
        present = [k for k in SEAAD_ONLY_STAMPS if k in s]
        want(not present, f"{where}: ROSMAP carries seaad-only stamp(s) {present}")

    for m in READOUTS:
        block = s.get(m)
        if not isinstance(block, dict):
            want(False, f"{where}: readout block {m!r} missing")
            continue
        rank = block.get("rank_by_mean_importance")
        if not isinstance(rank, list):
            want(False, f"{where}/{m}: rank_by_mean_importance missing")
            continue
        want(len(rank) == N_CELL_TYPES,
             f"{where}/{m}: rank_by_mean_importance has {len(rank)} entries, "
             f"want {N_CELL_TYPES}")
        nonfinite = [e.get("cell_type") for e in rank
                     if not math.isfinite(float(e.get("mean_importance", float("nan"))))]
        # Contract section 9: a degenerate input is FATAL. A non-finite importance is
        # reported by name, never dropped from the vector and never rank-ordered around.
        want(not nonfinite, f"{where}/{m}: non-finite mean_importance for {nonfinite}")
    return bad


def per_ct_vector(summary: dict) -> tuple[list[str], np.ndarray]:
    """Per-cell-type score: the MEAN over each cell type's top genes of mean_abs_attribution.

    Never total_abs_attribution, which scales with how many genes a cell type happens to
    contribute and would rank cell types by gene count.
    """
    top = summary["top_genes_per_cell_type"]
    cts = sorted(top)
    return cts, np.array(
        [float(np.mean([g["mean_abs_attribution"] for g in top[ct]])) for ct in cts]
    )


def parse_phases(spec: str, invs) -> list[str]:
    """Resolve the ``--phases`` spec to the phase list this run will verify.

    ``auto`` means every phase with a summary on disk. Anything else is taken literally,
    so a phase named explicitly is verified even when its directory is empty and the
    missing files are reported.
    """
    if spec == "auto":
        return phases_on_disk(invs)
    wanted = [c for c in spec.replace(",", "").upper() if not c.isspace()]
    unknown = sorted(set(wanted) - set(PHASES))
    if unknown:
        raise SystemExit(f"unknown phase(s) {unknown}; known phases are {list(PHASES)}")
    return [p for p in PHASES if p in wanted]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--phases", default="auto",
                    help="Phases to verify: 'auto' (every phase with a summary on disk, "
                         "the default) or a literal set such as 'C' or 'AB'.")
    args = ap.parse_args()

    invs = gm.invocations()
    phases = parse_phases(args.phases, invs)
    skipped = [q for q in PHASES if q not in phases]
    print(f"[phases] verifying {', '.join(phases) or '(none)'}"
          f"  [spec={args.phases}]"
          + (f"  NOT verified: {', '.join(skipped)}" if skipped else ""))
    if not phases:
        print("\nFAIL: no phase selected, so nothing was verified")
        return 1

    # The encoder-chunk bar is a constant here and a per-invocation FLAG in the manifest,
    # so the two can drift: an operator who launches with a different chunk gets a tool
    # that verifies against a size nothing was produced at. Compared rather than derived,
    # because deriving it would make the check agree with whatever it was handed.
    if "A" in phases and gm.SEAAD_CHUNK not in ("", str(SEAAD_ENCODER_CHUNK)):
        check(False, f"phase A: manifest SEAAD_CHUNK={gm.SEAAD_CHUNK!r}, "
                     f"tool checks {SEAAD_ENCODER_CHUNK}")
    if "C" in phases and gm.ATTENTION_SEAAD_CHUNK != str(SEAAD_ENCODER_CHUNK):
        check(False, f"phase C: manifest ATTENTION_SEAAD_CHUNK="
                     f"{gm.ATTENTION_SEAAD_CHUNK!r}, tool checks {SEAAD_ENCODER_CHUNK}")

    ig = [i for i in invs if i.phase == "A"]

    # ---- items 4 and 5: every phase-A summary's stamps describe its own invocation --------
    for inv in ig if "A" in phases else []:
        p = G / inv.resolved_dir / "composite_attribution_summary.json"
        if not p.exists():
            check(False, f"{inv.ident}: summary missing")
            continue
        s = json.loads(p.read_text())
        prov = s.get("provenance", s)
        where = f"{inv.ident} ({inv.cohort} {inv.region or '-'} {inv.arm})"

        check(prov.get("cohort") == inv.cohort, f"{where}: cohort stamp {prov.get('cohort')!r}")
        check(prov.get("input_shuffle") == inv.arm,
              f"{where}: input_shuffle stamp {prov.get('input_shuffle')!r}")

        if inv.cohort == "seaad":
            check(prov.get("region") == inv.region, f"{where}: region stamp {prov.get('region')!r}")
            check(list(prov.get("folds_ensembled") or []) == list(range(N_FOLDS)),
                  f"{where}: folds_ensembled {prov.get('folds_ensembled')!r}")
            check(prov.get("encoder_chunk_size") == 6,
                  f"{where}: encoder_chunk_size {prov.get('encoder_chunk_size')!r}")
            check(int(s.get("n_subjects", -1)) == int(inv.roster_n),
                  f"{where}: n_subjects {s.get('n_subjects')} != roster {inv.roster_n}")
        else:
            check(prov.get("region") in (None, "-"), f"{where}: region stamp {prov.get('region')!r}")
            check("folds_ensembled" not in prov or prov.get("folds_ensembled") is None,
                  f"{where}: ROSMAP carries folds_ensembled {prov.get('folds_ensembled')!r}")
            check(int(s.get("n_subjects", -1)) == ROSMAP_N,
                  f"{where}: n_subjects {s.get('n_subjects')} != {ROSMAP_N}")

    if "A" in phases:
        print(f"[stamps] {len(ig)} phase-A summaries checked")

    # ---- the same checks on phase B, because the consumer reads all 99 ---------------------
    # One phase-B invocation writes TWO summaries into one directory, so the arm and cohort
    # stamps have to hold on each independently: a method that inherited the other's stamps
    # would be invisible to any check that looked at the directory rather than the file.
    gs = [i for i in invs if i.phase == "B"]
    n_b = 0
    for inv in gs if "B" in phases else []:
        for name in ("gradientshap_attribution_summary.json", "smoothgrad_attribution_summary.json"):
            p = G / inv.resolved_dir / name
            if not p.exists():
                check(False, f"{inv.ident}: {name} missing")
                continue
            n_b += 1
            s = json.loads(p.read_text())
            prov = s.get("provenance", s)
            where = f"{inv.ident}/{name.split('_')[0]} ({inv.cohort} {inv.region or '-'} {inv.arm})"
            check(prov.get("cohort") == inv.cohort, f"{where}: cohort {prov.get('cohort')!r}")
            check(prov.get("input_shuffle") == inv.arm,
                  f"{where}: input_shuffle {prov.get('input_shuffle')!r}")
            if inv.cohort == "seaad":
                check(prov.get("region") == inv.region, f"{where}: region {prov.get('region')!r}")
                check(list(prov.get("folds_ensembled") or []) == list(range(N_FOLDS)),
                      f"{where}: folds_ensembled {prov.get('folds_ensembled')!r}")
                check(int(s.get("n_subjects", -1)) == int(inv.roster_n),
                      f"{where}: n_subjects {s.get('n_subjects')} != roster {inv.roster_n}")
            else:
                check(int(s.get("n_subjects", -1)) == ROSMAP_N,
                      f"{where}: n_subjects {s.get('n_subjects')} != {ROSMAP_N}")
    if "B" in phases:
        print(f"[stamps] {n_b} phase-B summaries checked")

    # ---- section 14: the attention family, five readouts inside one summary ---------------
    # One phase-C run writes ONE summary carrying all five readout blocks, plus, on SEA-AD
    # only, a second summary of the same collapse read abs-first. The sidecar is checked in
    # BOTH directions: its absence on SEA-AD hides a produced artifact from every downstream
    # reader, and its presence on ROSMAP would mean a fold collapse happened where the fold
    # set partitions the cohort and none can exist.
    at = [i for i in invs if i.phase == "C"]
    n_c = 0
    for inv in at if "C" in phases else []:
        d = G / inv.resolved_dir
        where = f"{inv.ident} ({inv.cohort} {inv.region or '-'} {inv.arm})"
        primary = d / gm.ATTENTION_SUMMARY
        if not primary.exists():
            check(False, f"{where}: {gm.ATTENTION_SUMMARY} missing at {primary}")
        else:
            n_c += 1
            fails.extend(attention_summary_failures(
                json.loads(primary.read_text()), inv=inv,
                estimand=PRIMARY_ESTIMAND, where=where,
            ))
        sidecar = d / gm.ATTENTION_ABSFIRST_SUMMARY
        if inv.cohort == "seaad":
            if not sidecar.exists():
                check(False, f"{where}: abs-first sidecar missing at {sidecar}")
            else:
                n_c += 1
                fails.extend(attention_summary_failures(
                    json.loads(sidecar.read_text()), inv=inv,
                    estimand=ABSFIRST_ESTIMAND, where=f"{where}/absfirst",
                ))
        else:
            check(not sidecar.exists(),
                  f"{where}: ROSMAP carries an abs-first sidecar at {sidecar}")
    if "C" in phases:
        print(f"[stamps] {n_c} phase-C summaries checked")

    # ---- item 6: G1, the fresh ROSMAP observed arm against the DEPLOYED cached vector -----
    # Phase A's artifact, so it rides with phase A's selection.
    if "A" in phases:
        obs = next(i for i in ig if i.cohort == "rosmap" and i.arm == "none")
        fresh_path = G / obs.resolved_dir / "composite_attribution_summary.json"
        fresh = json.loads(fresh_path.read_text())
        deployed = json.loads(DEPLOYED_IG.read_text())
        ct_f, v_f = per_ct_vector(fresh)
        ct_d, v_d = per_ct_vector(deployed)
        check(ct_f == ct_d, "G1: cell-type sets differ between fresh and deployed")
        rho = float(spearmanr(v_f, v_d).statistic) if ct_f == ct_d else float("nan")
        check(rho >= G1_MIN, f"G1: per-CT Spearman {rho:.10f} < {G1_MIN}")
        print(f"[G1] {obs.ident} vs deployed: per-CT Spearman {rho:.10f} over {len(ct_f)} "
              f"cell types (tolerance >= {G1_MIN})")

    if fails:
        print(f"\nFAIL: {len(fails)} check(s)")
        for f in fails:
            print("  " + f)
        return 1
    print("\nPOST-RUN VERIFICATION PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
