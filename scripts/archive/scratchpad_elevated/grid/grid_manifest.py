#!/usr/bin/env python
"""Single source of truth for the whole-model attribution grid: 99 producer invocations.

Phases A and B are the GRADIENT TRIO: 3 methods x 11 roots (ROSMAP + 10 SEA-AD regions)
x 3 arms = 99 OUTPUTS, produced by 66 PRODUCER RUNS, because one
``gradient_shap_smoothgrad_attribution.py`` run writes both the GradientSHAP and the
SmoothGrad artifacts into the same ``captum_robustness`` directory.

Phase C is the ATTENTION FAMILY: 11 roots x 3 arms = 33 PRODUCER RUNS, each writing all
five readouts (AttnLRP, GMAR, GAF AF/GF/AGF) as five blocks of ONE summary file, so the
family's five members cost 33 runs rather than 165. It writes to its own ROSMAP root,
disjoint from the gradient trio's, and shares the SEA-AD per-region root.

Nothing here restates a producer default. The tunables below are the ones the runbook
declares OPEN or environment-dependent; every other flag value is either a path this
grid owns or a value the deployed G1-anchored ROSMAP run used.

Emits, and is consumed by, three things: ``dryparse_grid.py`` (which parses every argv
against the producers' real ``build_parser``), ``run_invocation.sh`` (which executes one
row), and ``costs.tsv`` (whose rows are keyed by the ids minted here).
"""
from __future__ import annotations

import argparse
import os
import shlex
import sys
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path("/host/milan/tank/Joon/proj_ml_snrna")

IG_PRODUCER = "scripts/resdec_mhe/interpretability/captum_composite_attribution.py"
GSSG_PRODUCER = "scripts/resdec_mhe/interpretability/gradient_shap_smoothgrad_attribution.py"
ATTENTION_PRODUCER = "scripts/resdec_mhe/interpretability/run_attention_attribution.py"
CONSUMER = "scripts/resdec_mhe/whole_model/run_gradient_trio_transport.py"
ATTENTION_CONSUMER = "scripts/resdec_mhe/whole_model/run_attention_family_transport.py"

# Roots, from run_gradient_trio_transport.ROSMAP_ROOT_DEFAULT / SEAAD_ROOT_DEFAULT.
# Relative to the repo root, because both producers default --out-dir to a relative path
# and are run from the repo root; inputs.is_canonical_interpretability_child resolves
# before comparing, so relative is the form the guard was built for.
ROSMAP_ROOT = "outputs/canonical/interpretability/whole_model/gradient_trio/rosmap"
SEAAD_ROOT = "outputs/replication/seaad/interpretability"

# The attention family's OWN ROSMAP root, from
# run_attention_family_transport.ROSMAP_ROOT_DEFAULT. It is a DIFFERENT tree from the
# gradient trio's, and dryparse_grid.py checks it against that consumer rather than
# trusting this line. The SEA-AD side is the shared per-region root above, which is what
# lets one region directory carry both families' subdirectories side by side.
ATTENTION_ROSMAP_ROOT = "outputs/canonical/interpretability/whole_model/attention_family/rosmap"

# inputs.SEAAD_REGIONS order, which is load-bearing: it is written into the committed
# transport_concordance region matrix. Restated here only as an EXECUTION order for the
# grid; dryparse_grid.py asserts this tuple equals inputs.SEAAD_REGIONS.
REGIONS = ("DFC", "MTG", "MEC", "AnG", "FI", "HIP", "ITG", "LEC", "STG", "V1C")

# Donors per region roster, counted from outputs/replication/seaad/pseudobulk/<R>/*.pt
# on 2026-07-26. Used for two things only: the cost table's size column, and the
# pre-flight mirror of _refuse_stacked_interpolation_steps. preflight.sh re-counts them
# from disk rather than trusting this table.
ROSTER_N = {
    "DFC": 80, "MTG": 84, "MEC": 81, "AnG": 43, "FI": 41,
    "HIP": 40, "ITG": 43, "LEC": 34, "STG": 43, "V1C": 43,
}

# structural_floor.SHUFFLE_KINDS, plus the observed arm's inputs.INPUT_SHUFFLE_NONE.
ARMS = ("none", "gene_axis", "marginal_matched")

# Per-method subdirectory and summary filename, from the contract §4 table and from
# run_gradient_trio_transport.METHODS. The two GS/SG rows share one directory.
IG_SUBDIR = "captum_ig"
ROBUSTNESS_SUBDIR = "captum_robustness"

# The attention family's per-root subdirectory and its artifact names, from
# run_attention_family_transport.METHODS and the producer's own OUTPUT_FILENAMES.
# All five readouts share the one summary and are told apart by a block key inside it.
ATTENTION_SUBDIR = "attention_attribution"
ATTENTION_NPZ = "per_subject_attribution.npz"
ATTENTION_SUMMARY = "attention_attribution_summary.json"
ATTENTION_ABSFIRST_SUMMARY = "attention_attribution_summary_absfirst.json"

# Shared paths every invocation needs because configs/default.yaml ships placeholder
# data paths. Same values the deployed G1 run and the in-flight D75 measurement use.
CONFIG = "configs/resdec_mhe/canonical.yaml"
PRED_ROOT = "outputs/canonical/p5_canonical_seed42"
SPLITS_PATH = "outputs/splits.json"
METADATA_PATH = "data/metadata_ROSMAP"
PRECOMPUTED_DIR = "data/precomputed"

# ---------------------------------------------------------------------------
# TUNABLES. Overridable from the environment so the launcher and the dry-parse
# cannot disagree about what is about to run.
# ---------------------------------------------------------------------------
# IG's Captum step-axis micro-batch. PINNED at 4, not open: 4 is what the deployed v8
# ROSMAP IG run used and what run_fidelity_anchor's ig job passes, so the pilot's ROSMAP
# observed arm must keep it for the G1 Spearman >= 0.99 check to be a before/after pair
# rather than a comparison of two different settings. Inert on SEA-AD (one roster batch).
IBS_IG = os.environ.get("IBS_IG", "4")

# SmoothGrad's Captum step-axis micro-batch is NOT a tunable here and is not passed. The
# GS+SG producer defaults --internal-batch-size to 1, which is the value that reaches
# _BatchTilingWrapper's bypass, and restating a default is how a grid silently keeps
# running an arm the producer has already moved off.
#
# SEA-AD encoder donor-chunk. EMPTY means "omit the flag and take the code default",
# which D66 pinned at SEAAD_ENCODER_CHUNK_DEFAULT = 6. Set it to a number only to
# deviate; the value lands in the summary's encoder_chunk_size stamp either way.
SEAAD_CHUNK = os.environ.get("SEAAD_CHUNK", "")

# The ATTENTION producer's SEA-AD encoder donor-chunk, and unlike the IG producer's this
# one is PASSED, not inherited. Its flag defaults to None, which encodes the whole roster
# as one batch, and MEC does not fit that way. So an omitted flag here is not a restated
# default, it is a different and failing configuration. Every SEA-AD phase-C invocation
# carries it; ROSMAP carries no chunk flag at all, the flag being read on seaad only.
ATTENTION_SEAAD_CHUNK = os.environ.get("ATTENTION_SEAAD_CHUNK", "6")

# Both are producer defaults and both are what the deployed run used. Passed explicitly
# ONLY because the G1 anchor's ig job passes them explicitly and the ROSMAP observed arm
# has to reproduce that invocation, not merely a numerically equal one.
N_STEPS = os.environ.get("N_STEPS", "50")
TOP_K = os.environ.get("TOP_K", "50")


@dataclass(frozen=True)
class Invocation:
    """One producer run: what it is, where it lands, and exactly how to call it."""

    ident: str
    phase: str            # "A" (IG), "B" (GradientSHAP + SmoothGrad), "C" (attention)
    producer: str
    cohort: str
    region: str | None
    arm: str
    roster_n: int | None
    # The cohort/region root this invocation writes under. Carried per row rather than
    # derived from the cohort, because the two families do NOT share a ROSMAP root: the
    # attention family has its own, and a single derivation would have to encode which
    # family is asking.
    root_dir: str
    out_dir_arg: str      # the --out-dir VALUE, i.e. the OBSERVED directory
    resolved_dir: str     # where the producer will actually write, after the arm suffix
    outputs: tuple[str, ...]
    argv: list[str] = field(default_factory=list)

    @property
    def root(self) -> str:
        return self.root_dir

    @property
    def root_key(self) -> str:
        """The ROOT this invocation belongs to, the unit phase C schedules in.

        A root is one cohort/region pair, i.e. one set of region files to load. Its three
        arms read the same files, so they belong on one lane back to back.
        """
        return self.cohort if self.region is None else f"{self.cohort}/{self.region}"

    def command(self) -> str:
        return " ".join(shlex.quote(a) for a in [".venv/bin/python", self.producer, *self.argv])


def _per_fold_output(cohort: str) -> tuple[str, ...]:
    """The per-fold sidecar, on the cohorts that write one.

    Both producers persist the signed per-(fold, donor) stack, but only where the folds
    ensemble: a ROSMAP fold set partitions the cohort, so each donor has exactly one row
    and no cross-fold stack exists to keep.

    It belongs in ``outputs`` because that tuple drives the two operations that must agree
    with the producers' own refusal lists. ``preflight.sh`` proves every destination is
    clean, and ``retry_invocation.sh`` quarantines what is present before a re-run. An
    artifact the producer refuses to replace but this tuple omits would leave a retry
    permanently refused, with nothing on the retry path saying why.
    """
    return () if cohort == "rosmap" else ("per_fold_attributions.npz",)


def _absfirst_output(cohort: str) -> tuple[str, ...]:
    """The abs-first sensitivity summary, on the cohorts that write one.

    The attention producer's ``OUTPUT_FILENAMES`` is cohort-INVARIANT but the set it
    PRODUCES is not: the sensitivity summary is a second reading of the fold collapse,
    and a ROSMAP fold set partitions the cohort, so there is no collapse and no second
    reading to take. Declaring it on ROSMAP would report a missing artifact on every
    ROSMAP invocation; omitting it on SEA-AD would leave a real output unverified by the
    destination-clean and quarantine paths that read this tuple.

    Same shape and same reason as :func:`_per_fold_output`, one cohort-conditional
    element, and dryparse_grid.py checks BOTH cohorts' tuples against the producer's own
    refusal list rather than against this function.
    """
    return () if cohort == "rosmap" else (ATTENTION_ABSFIRST_SUMMARY,)


def arm_dir(base: str, arm: str) -> str:
    """The directory a producer writes, given the OBSERVED directory and the arm.

    Mirrors inputs.shuffle_arm_dir_name: a SIBLING suffixed ``_shuffle_<kind>``, never
    nested and never a filename suffix. dryparse_grid.py checks this against the
    producers' own shuffle_arm_out_dir rather than trusting the mirror.
    """
    return base if arm == "none" else f"{base}_shuffle_{arm}"


def _roots() -> list[tuple[str, str | None]]:
    return [("rosmap", None)] + [("seaad", r) for r in REGIONS]


def ig_invocations() -> list[Invocation]:
    out: list[Invocation] = []
    n = 0
    for cohort, region in _roots():
        root = ROSMAP_ROOT if cohort == "rosmap" else f"{SEAAD_ROOT}/{region}"
        base = f"{root}/{IG_SUBDIR}"
        for arm in ARMS:
            n += 1
            resolved = arm_dir(base, arm)
            argv = [
                "--config", CONFIG,
                "--pred-root", PRED_ROOT,
                "--splits-path", SPLITS_PATH,
                "--metadata-path", METADATA_PATH,
                "--precomputed-dir", PRECOMPUTED_DIR,
                "--out-dir", base,
                "--n-steps", N_STEPS,
                "--internal-batch-size", IBS_IG,
                "--top-k", TOP_K,
                "--cohort", cohort,
                "--input-shuffle", arm,
            ]
            if cohort == "seaad":
                argv += ["--region", str(region)]
                if SEAAD_CHUNK:
                    argv += ["--seaad-encoder-chunk", SEAAD_CHUNK]
            out.append(Invocation(
                ident=f"A{n:02d}", phase="A", producer=IG_PRODUCER,
                cohort=cohort, region=region, arm=arm,
                roster_n=None if region is None else ROSTER_N[region],
                root_dir=root, out_dir_arg=base, resolved_dir=resolved,
                outputs=("composite_attributions.npz",
                         "composite_attribution_summary.json",
                         *_per_fold_output(cohort)),
                argv=argv,
            ))
    return out


def gssg_invocations() -> list[Invocation]:
    out: list[Invocation] = []
    n = 0
    for cohort, region in _roots():
        root = ROSMAP_ROOT if cohort == "rosmap" else f"{SEAAD_ROOT}/{region}"
        base = f"{root}/{ROBUSTNESS_SUBDIR}"
        for arm in ARMS:
            n += 1
            resolved = arm_dir(base, arm)
            # SAME root, SAME arm. The producer's default points at the DEPLOYED ROSMAP
            # IG npz, whose summary carries no input_shuffle at all, so the default
            # raises on every one of these 33 runs, AFTER the GPU work and AFTER the four
            # artifacts are written. Always explicit.
            ig_npz = f"{arm_dir(f'{root}/{IG_SUBDIR}', arm)}/composite_attributions.npz"
            argv = [
                "--config", CONFIG,
                "--pred-root", PRED_ROOT,
                "--splits-path", SPLITS_PATH,
                "--metadata-path", METADATA_PATH,
                "--precomputed-dir", PRECOMPUTED_DIR,
                "--out-dir", base,
                "--n-steps", N_STEPS,
                "--top-k", TOP_K,
                "--cohort", cohort,
                "--input-shuffle", arm,
                "--ig-npz-path", ig_npz,
            ]
            if cohort == "seaad":
                argv += ["--region", str(region)]
            out.append(Invocation(
                ident=f"B{n:02d}", phase="B", producer=GSSG_PRODUCER,
                cohort=cohort, region=region, arm=arm,
                roster_n=None if region is None else ROSTER_N[region],
                root_dir=root, out_dir_arg=base, resolved_dir=resolved,
                outputs=("gradientshap_attributions.npz",
                         "gradientshap_attribution_summary.json",
                         "smoothgrad_attributions.npz",
                         "smoothgrad_attribution_summary.json",
                         *_per_fold_output(cohort)),
                argv=argv,
            ))
    return out


def attention_invocations() -> list[Invocation]:
    """Phase C: one run per (root, arm), each writing all five attention readouts.

    Restates no producer default. ``--top-k`` (10) and ``--n-folds`` (5) are inherited,
    and the consumer reads the full ``rank_by_mean_importance`` block rather than the
    truncated ``top_k_cell_types`` list, so ``--top-k`` does not reach the scored
    quantity at all. ``--config`` and ``--splits-path`` are passed for one reason only,
    that every row of this grid carries the same input set explicitly; both equal the
    producer default and dryparse_grid.py pins those defaults so the restatement cannot
    outlive them.
    """
    out: list[Invocation] = []
    n = 0
    for cohort, region in _roots():
        root = ATTENTION_ROSMAP_ROOT if cohort == "rosmap" else f"{SEAAD_ROOT}/{region}"
        base = f"{root}/{ATTENTION_SUBDIR}"
        for arm in ARMS:
            n += 1
            resolved = arm_dir(base, arm)
            argv = [
                "--config", CONFIG,
                "--pred-root", PRED_ROOT,
                "--splits-path", SPLITS_PATH,
                "--metadata-path", METADATA_PATH,
                "--precomputed-dir", PRECOMPUTED_DIR,
                "--out-dir", base,
                "--cohort", cohort,
                "--input-shuffle", arm,
            ]
            if cohort == "seaad":
                argv += ["--region", str(region),
                         "--seaad-encoder-chunk", ATTENTION_SEAAD_CHUNK]
            out.append(Invocation(
                ident=f"C{n:02d}", phase="C", producer=ATTENTION_PRODUCER,
                cohort=cohort, region=region, arm=arm,
                roster_n=None if region is None else ROSTER_N[region],
                root_dir=root, out_dir_arg=base, resolved_dir=resolved,
                outputs=(ATTENTION_NPZ, ATTENTION_SUMMARY, *_absfirst_output(cohort)),
                argv=argv,
            ))
    return out


def invocations() -> list[Invocation]:
    return ig_invocations() + gssg_invocations() + attention_invocations()


def by_id() -> dict[str, Invocation]:
    return {inv.ident: inv for inv in invocations()}


# ---------------------------------------------------------------------------
# Lane assignment. Two RTX 6000 Ada cards on mate, 49140 MiB each.
#
# The two phases have OPPOSITE shapes and one lane count cannot serve both.
#
# Phase A is memory-bound. MEASURED: ROSMAP IG peaks at 47939 MiB of card and SEA-AD DFC
# IG at 45420 MiB, so a single phase-A invocation leaves 1201 MiB. One job per card is
# the only configuration that fits, and it is enforced in three places rather than
# defaulted: lanes() REFUSES any phase-A lane count other than one per card, the lane
# count is not readable from the environment, and run_invocation.sh forces
# --max-coresident 1 for phase A from the manifest's own phase field, so a hand-launched
# second phase-A job on an occupied card is refused before it allocates.
#
# Phase B is memory-cheap. MEASURED: 4109 MiB on ROSMAP, so eleven fit on one card by
# memory alone. Memory is not the binding constraint there and SM contention is, which is
# UNMEASURED. The default is therefore one job per card, the only configuration any
# phase-B wall time has been measured in, and raising it is a parameter backed by the
# co-residency trial in run_coresidency_trial.sh rather than by the memory arithmetic.
# ---------------------------------------------------------------------------
N_CARDS = 2

# Concurrent grid jobs allowed on ONE card, per phase. Phase A's is a constant, not a
# default: lanes() refuses to produce a split that would exceed it.
PHASE_A_JOBS_PER_CARD = 1
PHASE_B_JOBS_PER_CARD_DEFAULT = 1

# Phase C runs TWO jobs per card, and that is a measurement rather than an arithmetic
# ceiling. Two processes on one card are 1.54x faster per donor than one (matched arms,
# same card, both region pairs cold: 81 donors in 110 s against 86 in 180 s). Memory is
# not the constraint anywhere near it: the whole-card peak with two concurrent jobs is
# 3927 MiB of 49140.
PHASE_C_JOBS_PER_CARD_DEFAULT = 2


def phase_jobs_per_card(phase: str, n_lanes: int) -> int:
    """Concurrent grid jobs one card carries under a given lane count."""
    if phase == "A":
        return PHASE_A_JOBS_PER_CARD
    return n_lanes // N_CARDS


def _lanes_by_root(n_lanes: int) -> list[list[str]]:
    """Phase C's split: whole ROOTS round-robined, the three arms kept adjacent.

    ORDERED BY ROOT, NOT BY ARM, and the ordering is the schedule's whole point. The
    three arms of a root read the SAME region files, so running them back to back on one
    lane pays one cold region load instead of three. A cold load is 155 to 240 s and a
    warm one under 100 s, against about 15 s of attribution for all five folds, so the
    load dominates and the arm-major order that phases A and B use would pay it every
    time.

    It also bounds HOST memory, which is where this grid's only failures have been.
    ROSMAP peaks at 28.90 GiB RSS against SEA-AD's 15 to 16, and ROSMAP is ONE root, so
    under a root-major split its three arms are on one lane and at most one of them can
    ever be live.

    Roots are cost-sorted largest-roster-first before the round robin, same as the
    arm-major split, so the rosters most likely to exhaust something surface first.
    """
    rows = [i for i in invocations() if i.phase == "C"]
    roots: dict[str, list[Invocation]] = {}
    for inv in rows:
        roots.setdefault(inv.root_key, []).append(inv)
    ordered = sorted(roots.values(), key=lambda g: (-(g[0].roster_n or 0), g[0].root_key))
    if n_lanes > len(ordered):
        raise ValueError(
            f"phase C has {len(ordered)} roots and cannot fill {n_lanes} lanes; a root "
            "is the indivisible scheduling unit here, so a lane count above the root "
            "count would leave a lane empty rather than splitting a root's arms."
        )
    out: list[list[str]] = [[] for _ in range(n_lanes)]
    for k, group in enumerate(ordered):
        out[k % n_lanes].extend(inv.ident for inv in group)
    return out


def lanes(phase: str, n_lanes: int) -> list[list[str]]:
    """Round-robin ids over ``n_lanes``, largest roster first inside each phase.

    Lane ``k`` runs on card ``k % N_CARDS``, so the lane count is also the co-residency
    decision and the two cannot be set inconsistently.

    Round-robin over a cost-sorted list, not a measured bin-pack: the per-invocation
    costs are not known until costs.tsv is filled, and a lane list is a plain text
    argument, so re-balancing later is editing one line rather than re-running this.
    """
    allowed = N_CARDS * PHASE_A_JOBS_PER_CARD
    if phase == "A" and n_lanes != allowed:
        raise ValueError(
            f"phase A takes exactly {allowed} lanes ({PHASE_A_JOBS_PER_CARD} job per "
            f"card on {N_CARDS} cards), not {n_lanes}. A phase-A invocation peaks at "
            "42529 MiB of a 49140 MiB card (MEASURED), so two do not fit and a second job "
            "on the same card does not fail slowly, it fails at the allocation. This is "
            "not a default to raise."
        )
    if phase in ("B", "C") and (n_lanes < 1 or n_lanes % N_CARDS):
        raise ValueError(
            f"phase {phase} takes a positive multiple of {N_CARDS} lanes (one card per "
            f"lane index, round robin), not {n_lanes}; {n_lanes} would load the cards "
            "unevenly and make the co-residency count differ between them."
        )
    if phase == "C":
        return _lanes_by_root(n_lanes)
    rows = [i for i in invocations() if i.phase == phase]
    rows.sort(key=lambda i: (-(i.roster_n or 0), i.ident))
    out: list[list[str]] = [[] for _ in range(n_lanes)]
    for k, inv in enumerate(rows):
        out[k % n_lanes].append(inv.ident)
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--list", action="store_true", help="TSV manifest to stdout.")
    p.add_argument("--commands", action="store_true", help="One shell command per line.")
    p.add_argument("--argv", metavar="ID", help="Print one invocation's argv, one per line.")
    p.add_argument("--producer", metavar="ID", help="Print one invocation's producer path.")
    p.add_argument("--field", metavar="ID:NAME", help="Print one field of one invocation.")
    p.add_argument("--lanes", type=int, metavar="N",
                   help="Lane split for --phase. Phase A accepts only "
                        f"{N_CARDS * PHASE_A_JOBS_PER_CARD}; phases B and C accept any "
                        f"positive multiple of {N_CARDS}, up to the phase's scheduling "
                        f"unit count, and default to "
                        f"{N_CARDS * PHASE_B_JOBS_PER_CARD_DEFAULT} and "
                        f"{N_CARDS * PHASE_C_JOBS_PER_CARD_DEFAULT}.")
    p.add_argument("--launch", action="store_true",
                   help="Print the tmux launch lines for --lanes/--phase, with the "
                        "per-card co-residency limit baked in.")
    p.add_argument("--phase", default="A", choices=["A", "B", "C"])
    a = p.parse_args()

    table = by_id()
    if a.argv:
        print("\n".join(table[a.argv].argv))
        return 0
    if a.producer:
        print(table[a.producer].producer)
        return 0
    if a.field:
        ident, name = a.field.split(":", 1)
        print(getattr(table[ident], name))
        return 0
    if a.lanes or a.launch:
        default_per_card = {"A": PHASE_A_JOBS_PER_CARD,
                            "B": PHASE_B_JOBS_PER_CARD_DEFAULT,
                            "C": PHASE_C_JOBS_PER_CARD_DEFAULT}[a.phase]
        n = a.lanes or N_CARDS * default_per_card
        try:
            split = lanes(a.phase, n)
        except ValueError as exc:
            print(f"REFUSED: {exc}", file=sys.stderr)
            return 2
        per_card = phase_jobs_per_card(a.phase, n)
        if not a.launch:
            for k, lane in enumerate(split):
                print(f"{k}\tgpu{k % N_CARDS}\t{' '.join(lane)}")
            return 0
        print(f"# phase {a.phase}, {n} lane(s) over {N_CARDS} card(s), "
              f"{per_card} concurrent job(s) per card")
        print(f"cd {REPO}")
        for k, lane in enumerate(split):
            name = f"trio{a.phase}{k}"
            # JOBS_PER_CARD is the phase-agnostic name run_invocation.sh reads first.
            # Phase B keeps emitting PHASE_B_JOBS_PER_CARD, the name its own runbook
            # section and its completed lane commands carry.
            env = ""
            if a.phase == "B":
                env = f"PHASE_B_JOBS_PER_CARD={per_card} "
            elif a.phase != "A":
                env = f"JOBS_PER_CARD={per_card} "
            print(f"tmux new -d -s {name} \"{env}.scratchpad/grid/launch_lane.sh "
                  f"{a.phase}{k} {k % N_CARDS} {' '.join(lane)} 2>&1 | "
                  f"tee .scratchpad/grid/logs/lane_{a.phase}{k}.log\"")
        return 0
    if a.commands:
        for inv in invocations():
            print(f"# {inv.ident}  {inv.resolved_dir}")
            print(inv.command())
        return 0
    cols = ("id", "phase", "cohort", "region", "roster_n", "arm", "resolved_dir")
    print("\t".join(cols))
    for inv in invocations():
        print("\t".join([
            inv.ident, inv.phase, inv.cohort, inv.region or "-",
            str(inv.roster_n or "-"), inv.arm, inv.resolved_dir,
        ]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
