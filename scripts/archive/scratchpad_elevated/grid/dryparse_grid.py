#!/usr/bin/env python
"""Parse every one of the 99 grid invocations against the producers' REAL parsers.

CPU only, allocates nothing on a GPU, executes no attribution. It imports the three
producer modules (which pull torch and captum at module scope but touch no device at
import), calls their own parser builder, and parses each generated argv.

What it checks, and why each check is here rather than in prose:

1.  Every argv PARSES. A typo in a flag name is an ``argparse`` error, not a silent
    no-op, and finding it here costs seconds instead of a GPU-hour forty minutes in.
2.  The RESOLVED write directory equals what the manifest predicted, computed by the
    producer's OWN ``shuffle_arm_out_dir`` rather than by the manifest's mirror of it.
3.  ``refuse_canonical_interpretability_write`` does NOT fire on any of the 66, and
    ``--allow-canonical-overwrite`` appears in none of them.
4.  The guard is shown to FAIL on the defect it names: the same predicate is run on the
    two DEPLOYED directories and on a shuffle arm derived from one, and each must raise.
    A guard that has only ever been seen to pass is unverified.
5.  The DEFAULTS the runbook relies on are what it says they are. The commands
    deliberately do not restate a default, so a moved default would silently change the
    grid; this pins each one and fails loudly instead.
6.  The consumer's expectations are met by construction: its ``summary_path`` for every
    (method, root, arm) must land inside a directory some invocation writes.
7.  SEA-AD only: ``--internal-batch-size`` stays below twice the roster, mirroring
    ``_refuse_stacked_interpolation_steps``, which otherwise raises after the pre-flight
    cohort build.
8.  The phase-A lane count REFUSES anything but one job per card, and the phase-B count
    refuses a split the two cards cannot carry evenly. Phase A peaks at 47939 MiB of a
    49140 MiB card, so a second job on the same card is an out-of-memory failure rather
    than a slow run, and a merely-defaulted-low lane count is not enough.
9.  ``card_state.decide`` REFUSES on each defect it names: a foreign compute process, VRAM
    held by nothing visible, and one grid job too many. Its refusal is a pure function of
    its inputs, so it is exercised here rather than only on a device.

Run:  .venv/bin/python .scratchpad/grid/dryparse_grid.py
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import os
import sys
from pathlib import Path

# Belt and braces: this script must not be able to touch a device even by accident,
# because a measurement is holding both cards whenever it is likely to be run.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

REPO = Path("/host/milan/tank/Joon/proj_ml_snrna")
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / ".scratchpad" / "grid"))

import card_state as cs  # noqa: E402
import grid_manifest as gm  # noqa: E402

from src.analysis.whole_model.fold_ensemble import (  # noqa: E402
    N_FOLDS,
    PER_FOLD_ATTRIBUTIONS_FILENAME,
)
from src.analysis.whole_model.inputs import (  # noqa: E402
    INPUT_SHUFFLE_NONE,
    SEAAD_REGIONS,
    is_canonical_interpretability_child,
    refuse_canonical_interpretability_write,
)
from src.analysis.whole_model.structural_floor import SHUFFLE_KINDS  # noqa: E402

FAILURES: list[str] = []
CHECKS = 0


def check(ok: bool, label: str) -> None:
    global CHECKS
    CHECKS += 1
    if not ok:
        FAILURES.append(label)


def load(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    os.chdir(REPO)
    ig_mod = load(REPO / gm.IG_PRODUCER)
    gs_mod = load(REPO / gm.GSSG_PRODUCER)
    at_mod = load(REPO / gm.ATTENTION_PRODUCER)
    tr_mod = load(REPO / gm.CONSUMER)
    atr_mod = load(REPO / gm.ATTENTION_CONSUMER)

    # The attention producer names its builder _build_argparser, not build_parser like
    # the two gradient producers. Reached by its real name rather than normalised here,
    # because a wrapper in this file would parse a parser no operator can build.
    parsers = {
        gm.IG_PRODUCER: ig_mod.build_parser(),
        gm.GSSG_PRODUCER: gs_mod.build_parser(),
        gm.ATTENTION_PRODUCER: at_mod._build_argparser(),
    }

    # ---- 5. relied-upon defaults ------------------------------------------------
    ig_d = vars(parsers[gm.IG_PRODUCER].parse_args([]))
    gs_d = vars(parsers[gm.GSSG_PRODUCER].parse_args([]))
    # The attention parser makes --pred-root and --out-dir REQUIRED, so its defaults can
    # only be read with those two supplied. That is a difference worth having in the
    # record: the two gradient producers default --out-dir to the DEPLOYED tree, and this
    # one cannot be run without being told where to write.
    at_d = vars(parsers[gm.ATTENTION_PRODUCER].parse_args(
        ["--pred-root", gm.PRED_ROOT, "--out-dir", "/dev/null/unused"]))
    for missing in ([], ["--pred-root", gm.PRED_ROOT], ["--out-dir", "/dev/null/unused"]):
        refused = False
        try:
            # argparse prints its usage to stderr before exiting, and an expected
            # refusal printing a usage block reads as a failure in the run's output.
            with contextlib.redirect_stderr(io.StringIO()):
                parsers[gm.ATTENTION_PRODUCER].parse_args(missing)
        except SystemExit:
            refused = True
        check(refused,
              f"attention parser accepted {missing or 'an empty argv'}; --pred-root and "
              "--out-dir must both stay required, an omitted --out-dir being the "
              "deployed-tree hazard the gradient producers carry and this one does not")
    pinned = [
        ("IG n_steps", ig_d["n_steps"], 50),
        ("IG internal_batch_size", ig_d["internal_batch_size"], 4),
        ("IG top_k", ig_d["top_k"], 50),
        ("IG seaad_encoder_chunk", ig_d["seaad_encoder_chunk"], 6),
        ("IG input_shuffle", ig_d["input_shuffle"], INPUT_SHUFFLE_NONE),
        ("IG allow_canonical_overwrite", ig_d["allow_canonical_overwrite"], False),
        ("IG allow_overwrite", ig_d["allow_overwrite"], False),
        ("GSSG sg_nt_batch_size", gs_d["sg_nt_batch_size"], 1),
        ("GSSG gs_batched_samples", gs_d["gs_batched_samples"], False),
        ("GSSG attribution_batch_size", gs_d["attribution_batch_size"], 1),
        ("GSSG gs_n_samples", gs_d["gs_n_samples"], 20),
        ("GSSG gs_n_baselines", gs_d["gs_n_baselines"], 5),
        ("GSSG gs_stdevs", gs_d["gs_stdevs"], 0.1),
        ("GSSG sg_n_samples", gs_d["sg_n_samples"], 10),
        ("GSSG sg_stdevs", gs_d["sg_stdevs"], 0.1),
        ("GSSG baseline_seed", gs_d["baseline_seed"], 42),
        ("GSSG smoke", gs_d["smoke"], False),
        # 1, not 4. Together with sg_nt_batch_size 1 this is the JOINT condition that
        # reaches _BatchTilingWrapper's bypass. The grid does not restate it: a phase-B
        # argv carrying an explicit 4 would keep running the tiled arm after the producer
        # moved off it, which is the defect this pin exists to catch.
        ("GSSG internal_batch_size", gs_d["internal_batch_size"], 1),
        ("GSSG allow_canonical_overwrite", gs_d["allow_canonical_overwrite"], False),
        # ATTENTION. top_k is inherited at 10 and does NOT reach the scored quantity:
        # the transport driver reads mean_importance off the full
        # rank_by_mean_importance block, not the truncated top_k_cell_types list.
        # seaad_encoder_chunk defaults to None here, meaning ONE whole-roster encoder
        # batch, which MEC does not fit; the grid therefore PASSES 6 rather than
        # inheriting, and this pin records that the omission would be a real
        # configuration change and not a restated default.
        ("ATTN top_k", at_d["top_k"], 10),
        ("ATTN n_folds", at_d["n_folds"], N_FOLDS),
        ("ATTN seaad_encoder_chunk", at_d["seaad_encoder_chunk"], None),
        ("ATTN cohort", at_d["cohort"], "rosmap"),
        ("ATTN region", at_d["region"], None),
        ("ATTN input_shuffle", at_d["input_shuffle"], INPUT_SHUFFLE_NONE),
        ("ATTN allow_canonical_overwrite", at_d["allow_canonical_overwrite"], False),
        ("ATTN allow_overwrite", at_d["allow_overwrite"], False),
        # Restated on the command line for uniformity across the grid's rows, so both
        # are pinned here and the restatement cannot outlive the value it restates.
        ("ATTN config", str(at_d["config"]), gm.CONFIG),
        ("ATTN splits_path", str(at_d["splits_path"]), gm.SPLITS_PATH),
    ]
    for name, got, want in pinned:
        check(got == want, f"DEFAULT MOVED: {name} is {got!r}, runbook relies on {want!r}")
    print(f"[defaults] {len(pinned)} relied-upon defaults pinned")

    # The two producer --out-dir defaults are the DEPLOYED tree. The runbook's rule that
    # --out-dir is never omitted rests on that; if a default ever moved off the deployed
    # tree the rule would still be right but its stated reason would be wrong.
    check(ig_d["out_dir"] == "outputs/canonical/interpretability/captum_ig",
          f"IG --out-dir default moved: {ig_d['out_dir']}")
    check(gs_d["out_dir"] == "outputs/canonical/interpretability/captum_robustness",
          f"GSSG --out-dir default moved: {gs_d['out_dir']}")
    check("captum_ig/composite_attributions.npz" in gs_d["ig_npz_path"],
          f"GSSG --ig-npz-path default moved: {gs_d['ig_npz_path']}")

    # ---- manifest agrees with the single-home symbols ---------------------------
    check(gm.REGIONS == SEAAD_REGIONS, f"REGIONS drifted from inputs.SEAAD_REGIONS")
    check(gm.ARMS == (INPUT_SHUFFLE_NONE, *SHUFFLE_KINDS), "ARMS drifted from SHUFFLE_KINDS")
    check(tuple(tr_mod.METHODS) == ("ig", "gradientshap", "smoothgrad"),
          "consumer METHODS drifted")

    check(str(tr_mod.ROSMAP_ROOT_DEFAULT) == str(REPO / gm.ROSMAP_ROOT),
          f"ROSMAP root drifted: {tr_mod.ROSMAP_ROOT_DEFAULT}")
    check(str(tr_mod.SEAAD_ROOT_DEFAULT) == str(REPO / gm.SEAAD_ROOT),
          f"SEA-AD root drifted: {tr_mod.SEAAD_ROOT_DEFAULT}")
    check(N_FOLDS == 5, f"N_FOLDS is {N_FOLDS}")

    # The attention family reads a DIFFERENT ROSMAP root and the SAME SEA-AD one. Both
    # come off its own consumer: writing this phase where its builder cannot see it is
    # the failure this check exists for, and the two roots are the only place it can
    # happen.
    check(str(atr_mod.ROSMAP_ROOT_DEFAULT) == str(REPO / gm.ATTENTION_ROSMAP_ROOT),
          f"attention ROSMAP root drifted: {atr_mod.ROSMAP_ROOT_DEFAULT}")
    check(str(atr_mod.SEAAD_ROOT_DEFAULT) == str(REPO / gm.SEAAD_ROOT),
          f"attention SEA-AD root drifted: {atr_mod.SEAAD_ROOT_DEFAULT}")
    check(gm.ATTENTION_ROSMAP_ROOT != gm.ROSMAP_ROOT,
          "the attention family and the gradient trio share a ROSMAP root")
    check(tuple(atr_mod.REGIONS) == SEAAD_REGIONS, "attention consumer REGIONS drifted")
    check(sorted(atr_mod.METHODS) == sorted(("attnlrp", "gmar", "gaf_af", "gaf_agf",
                                             "gaf_gf")),
          f"attention consumer METHODS drifted: {sorted(atr_mod.METHODS)}")

    # ---- 1,2,3,7. every invocation ----------------------------------------------
    invs = gm.invocations()
    check(len(invs) == 99, f"expected 99 invocations, got {len(invs)}")
    for phase, want_n in (("A", 33), ("B", 33), ("C", 33)):
        got_n = len([i for i in invs if i.phase == phase])
        check(got_n == want_n, f"phase {phase} has {got_n} invocations, expected {want_n}")
    written: set[str] = set()
    for inv in invs:
        ns = parsers[inv.producer].parse_args(inv.argv)          # 1: parses
        # Each producer's OWN arm derivation. The attention producer imports the same
        # function the IG producer defines, so reaching it through the attention module
        # follows the import the producer actually makes rather than assuming it.
        arm_deriver = (at_mod if inv.phase == "C" else ig_mod).shuffle_arm_out_dir
        resolved = arm_deriver(Path(ns.out_dir), ns.input_shuffle)
        check(str(resolved) == inv.resolved_dir,                 # 2: arm derivation
              f"{inv.ident}: resolved {resolved} != manifest {inv.resolved_dir}")
        check(not is_canonical_interpretability_child(resolved),  # 3: canonical guard
              f"{inv.ident}: {resolved} is a direct child of outputs/canonical/interpretability")
        try:
            refuse_canonical_interpretability_write(resolved, allow_canonical_overwrite=False)
        except ValueError as exc:
            check(False, f"{inv.ident}: producer guard would refuse: {exc}")
        check("--allow-canonical-overwrite" not in inv.argv,
              f"{inv.ident}: passes --allow-canonical-overwrite")
        check("--allow-overwrite" not in inv.argv,
              f"{inv.ident}: passes --allow-overwrite")
        check("--smoke" not in inv.argv,
              f"{inv.ident}: passes --smoke (consumer demands folds {list(range(N_FOLDS))})")
        check(ns.cohort == inv.cohort, f"{inv.ident}: cohort mismatch")
        check(ns.input_shuffle == inv.arm, f"{inv.ident}: arm mismatch")
        if inv.cohort == "seaad":
            check(ns.region == inv.region, f"{inv.ident}: region mismatch")
            if inv.phase in ("A", "B"):
                # 7: mirror of _refuse_stacked_interpolation_steps. The attention
                # producer has no interpolation axis and therefore no such flag.
                check(int(ns.internal_batch_size) < 2 * int(inv.roster_n),
                      f"{inv.ident}: --internal-batch-size {ns.internal_batch_size} >= "
                      f"2 x roster {inv.roster_n}, pre-flight would refuse")
        else:
            check(ns.region is None, f"{inv.ident}: --region set on rosmap")
        if inv.phase == "A":
            # IG's 4 IS restated, and only because run_fidelity_anchor's ig job passes it
            # explicitly and the ROSMAP observed arm must reproduce that invocation.
            check("--internal-batch-size" in inv.argv,
                  f"{inv.ident}: IG must pass --internal-batch-size explicitly")
            check(int(ns.internal_batch_size) == 4,
                  f"{inv.ident}: IG --internal-batch-size is {ns.internal_batch_size}, "
                  "the G1 anchor's value is 4")
        if inv.phase == "B":
            check("--internal-batch-size" not in inv.argv,
                  f"{inv.ident}: restates --internal-batch-size; the producer defaults it "
                  "to 1 and a restated value would silently keep the tiled arm alive")
            check(int(ns.internal_batch_size) == 1,
                  f"{inv.ident}: GS+SG --internal-batch-size resolves to "
                  f"{ns.internal_batch_size}, not the bypass value 1")
            want = Path(gm.arm_dir(f"{inv.root}/{gm.IG_SUBDIR}", inv.arm))
            check(Path(ns.ig_npz_path).parent == want,
                  f"{inv.ident}: --ig-npz-path parent {Path(ns.ig_npz_path).parent} != {want}")
            check(Path(ns.ig_npz_path).name == "composite_attributions.npz",
                  f"{inv.ident}: --ig-npz-path is not the IG npz")
        if inv.phase == "C":
            # The encoder chunk is PASSED on SEA-AD and absent on ROSMAP. The producer's
            # default is None, one whole-roster encoder batch, which the largest rosters
            # do not fit; an omitted flag here is a failing configuration rather than an
            # inherited one, so its presence is checked as well as its value.
            if inv.cohort == "seaad":
                check("--seaad-encoder-chunk" in inv.argv,
                      f"{inv.ident}: SEA-AD attention run omits --seaad-encoder-chunk; "
                      "the default encodes the whole roster in one batch and the "
                      "largest regions do not fit")
                check(ns.seaad_encoder_chunk == 6,
                      f"{inv.ident}: --seaad-encoder-chunk is "
                      f"{ns.seaad_encoder_chunk}, the value that fits every roster is 6")
            else:
                check("--seaad-encoder-chunk" not in inv.argv,
                      f"{inv.ident}: ROSMAP attention run passes --seaad-encoder-chunk, "
                      "which is read on the seaad path only")
                check(ns.seaad_encoder_chunk is None,
                      f"{inv.ident}: ROSMAP --seaad-encoder-chunk resolves to "
                      f"{ns.seaad_encoder_chunk}")
            check(str(ns.out_dir).endswith(f"/{gm.ATTENTION_SUBDIR}"),
                  f"{inv.ident}: --out-dir {ns.out_dir} is not the attention subdir")
            check("--top-k" not in inv.argv,
                  f"{inv.ident}: restates --top-k; it is inherited and does not reach "
                  "the score the transport driver reads")
        for name in inv.outputs:
            written.add(f"{inv.resolved_dir}/{name}")
    print(f"[parse] {len(invs)} invocations parsed against the built parsers")

    # The manifest's `outputs` must be exactly what the producer refuses to replace.
    # preflight.sh proves every destination is clean from that tuple and
    # retry_invocation.sh quarantines from it, so an artifact the producer refuses but the
    # tuple omits leaves a retry permanently refused, with nothing on the retry path saying
    # why. A refusal list is a producer-side fact, so it is read off the producer here
    # rather than restated.
    #
    # A refusal list is cohort-INVARIANT on all three producers, and none of the three
    # PRODUCED sets is: each writes one artifact on SEA-AD that ROSMAP has no second
    # reading to produce. So the comparison is against the refusal list MINUS that
    # producer's seaad-only name, and the subtraction is verified to be non-vacuous:
    # a renamed constant would otherwise make it a silent no-op and compare ROSMAP
    # against the full list, which is the drift this check exists to catch.
    sidecar = {PER_FOLD_ATTRIBUTIONS_FILENAME}
    absfirst = {at_mod.ABSFIRST_SUMMARY_FILENAME}
    for producer, refused, seaad_only in (
        (gm.IG_PRODUCER, ig_mod.IG_OUTPUT_FILENAMES, sidecar),
        (gm.GSSG_PRODUCER, gs_mod.GS_OUTPUT_FILENAMES, sidecar),
        (gm.ATTENTION_PRODUCER, at_mod.OUTPUT_FILENAMES, absfirst),
    ):
        check(seaad_only <= set(refused),
              f"{producer}: its seaad-only artifact {sorted(seaad_only)} is not in its "
              f"own refusal list {sorted(refused)}, so subtracting it is a no-op")
        for inv in (i for i in invs if i.producer == producer):
            want = set(refused) if inv.cohort == "seaad" else set(refused) - seaad_only
            check(set(inv.outputs) == want,
                  f"{inv.ident}: manifest outputs {sorted(inv.outputs)} != the "
                  f"{inv.cohort} refusal list {sorted(want)}")
    print(f"[outputs] {len(invs)} invocations checked against the producers' refusal lists")

    # ---- 4. the guard must FAIL on its own defect --------------------------------
    must_raise = [
        "outputs/canonical/interpretability/captum_ig",
        "outputs/canonical/interpretability/captum_robustness",
        "outputs/canonical/interpretability/captum_ig_shuffle_gene_axis",
        # the producers' own defaults, i.e. a grid command with --out-dir omitted
        ig_d["out_dir"], gs_d["out_dir"],
    ]
    for bad in must_raise:
        fired = False
        try:
            refuse_canonical_interpretability_write(bad, allow_canonical_overwrite=False)
        except ValueError:
            fired = True
        check(fired, f"GUARD DID NOT FIRE on {bad}, so its passes on the 66 prove nothing")
    # ... and the flag must still be able to disarm it, or the escape hatch is fiction.
    try:
        refuse_canonical_interpretability_write(ig_d["out_dir"], allow_canonical_overwrite=True)
    except ValueError:
        check(False, "--allow-canonical-overwrite does not disarm the guard")
    print(f"[guard] refusal verified on {len(must_raise)} deployed-tree paths")

    # ---- 8. the lane policy is a refusal, not a default --------------------------
    # Phase A peaks at 47939 MiB of a 49140 MiB card, so two jobs per card is an OOM and
    # not a slow run. A lane count that is merely defaulted low can be raised by typing a
    # different number; this asserts the manifest REFUSES to produce the split at all.
    check(len(gm.lanes("A", 2)) == 2, "phase A cannot produce its own 2-lane split")
    for bad_n in (1, 3, 4, 8):
        raised = False
        try:
            gm.lanes("A", bad_n)
        except ValueError:
            raised = True
        check(raised, f"LANE GUARD DID NOT FIRE: phase A accepted {bad_n} lanes")
    check(gm.phase_jobs_per_card("A", 2) == 1, "phase A jobs-per-card is not 1")
    for good_n in (2, 4, 6):
        try:
            split = gm.lanes("B", good_n)
        except ValueError:
            split = []
        check(len(split) == good_n, f"phase B refused a legal {good_n}-lane split")
        check(gm.phase_jobs_per_card("B", good_n) == good_n // gm.N_CARDS,
              f"phase B jobs-per-card wrong at {good_n} lanes")
    for bad_n in (0, 1, 3, -2):
        raised = False
        try:
            gm.lanes("B", bad_n)
        except ValueError:
            raised = True
        check(raised, f"LANE GUARD DID NOT FIRE: phase B accepted {bad_n} lanes")
    for good_n in (2, 4, 6):
        try:
            split = gm.lanes("C", good_n)
        except ValueError:
            split = []
        check(len(split) == good_n, f"phase C refused a legal {good_n}-lane split")
    for bad_n in (0, 1, 3, -2, 12):
        raised = False
        try:
            gm.lanes("C", bad_n)
        except ValueError:
            raised = True
        check(raised, f"LANE GUARD DID NOT FIRE: phase C accepted {bad_n} lanes")
    for phase in ("A", "B", "C"):
        n = 4 if phase == "C" else 2
        ids = [i for lane in gm.lanes(phase, n) for i in lane]
        check(sorted(ids) == sorted(i.ident for i in invs if i.phase == phase),
              f"phase {phase} lane split drops or duplicates ids")
    # Phase C is ORDERED BY ROOT: each root's three arms land CONSECUTIVELY on ONE lane,
    # which is what pays a single cold region load instead of three and is what keeps
    # ROSMAP, the largest host-memory footprint, to one live process. An arm-major split
    # passes every other check in this file and silently costs both.
    c_by_id = {i.ident: i for i in invs if i.phase == "C"}
    for n in (2, 4):
        for lane in gm.lanes("C", n):
            root_runs = [k for k, ident in enumerate(lane)
                         if k == 0 or c_by_id[ident].root_key != c_by_id[lane[k - 1]].root_key]
            check(len(root_runs) == len({c_by_id[i].root_key for i in lane}),
                  f"phase C at {n} lanes splits a root's arms: {lane}")
        seen: dict[str, int] = {}
        for k, lane in enumerate(gm.lanes("C", n)):
            for ident in lane:
                key = c_by_id[ident].root_key
                check(seen.setdefault(key, k) == k,
                      f"phase C at {n} lanes spreads root {key} over more than one lane")
    print("[lanes] phase-A lane count refuses 1, 3, 4, 8; phase-B refuses 0, 1, 3, -2; "
          "phase-C refuses 0, 1, 3, -2, 12 and keeps each root's arms on one lane")

    # ---- 9. the empty-card guard must FAIL on each defect it names ----------------
    # decide() is pure, so every refusal can be exercised here without a device. A guard
    # only ever seen to pass on an idle card proves nothing about the case it exists for.
    clean = cs.decide([], set(), 28, max_coresident=1, max_idle_mib=256)
    check(clean == [], f"card guard refused an EMPTY card: {clean}")
    foreign = cs.Proc(pid=4242, name="pytest", mib=1800)
    check(cs.decide([foreign], set(), 1828, 1, 256),
          "CARD GUARD DID NOT FIRE on a foreign compute process")
    check("4242" in " ".join(cs.decide([foreign], set(), 1828, 1, 256)),
          "card guard refusal does not name the offending pid")
    check(cs.decide([], set(), 4096, 1, 256),
          "CARD GUARD DID NOT FIRE on VRAM held with no visible process")
    mine = cs.Proc(pid=99, name="python", mib=4109)
    check(cs.decide([mine], {99}, 4109, max_coresident=1, max_idle_mib=256),
          "CARD GUARD DID NOT FIRE on a second job at a limit of 1")
    check(cs.decide([mine], {99}, 4109, max_coresident=2, max_idle_mib=256) == [],
          "card guard refused a legal second phase-B job at a limit of 2")
    check(cs.decide([mine, foreign], {99}, 5937, 2, 256),
          "CARD GUARD DID NOT FIRE on a foreign process beside a legal grid job")
    print("[card] empty-card refusal verified on 5 named defects, plus 2 clean cases")

    # ---- 6. every path the consumer will read is written by some invocation -------
    roots = [(REPO / gm.ROSMAP_ROOT, "rosmap")] + [
        (REPO / gm.SEAAD_ROOT / r, r) for r in gm.REGIONS
    ]
    n_consumer = 0
    for root, _ in roots:
        for method in tr_mod.METHODS:
            for shuffle in (None, *SHUFFLE_KINDS):
                want = tr_mod.summary_path(root, method, shuffle)
                rel = str(want.relative_to(REPO))
                n_consumer += 1
                check(rel in written, f"CONSUMER ORPHAN: nothing in the grid writes {rel}")
    check(n_consumer == 99, f"consumer reads {n_consumer} summaries, expected 99")
    print(f"[consumer] {n_consumer} summary paths, all produced by the 66 invocations")

    # The attention family's own consumer, same check on its own roots. Its five readouts
    # resolve to the SAME file per (root, arm), so 165 lookups land on 33 distinct paths
    # and every one of them must be written by a phase-C invocation.
    attn_roots = [REPO / gm.ATTENTION_ROSMAP_ROOT] + [
        REPO / gm.SEAAD_ROOT / r for r in gm.REGIONS
    ]
    attn_paths: set[str] = set()
    n_attn = 0
    for root in attn_roots:
        for method in atr_mod.METHODS:
            for shuffle in (None, *SHUFFLE_KINDS):
                rel = str(atr_mod.summary_path(root, method, shuffle).relative_to(REPO))
                attn_paths.add(rel)
                n_attn += 1
                check(rel in written,
                      f"ATTENTION CONSUMER ORPHAN: nothing in the grid writes {rel}")
    check(n_attn == 165, f"attention consumer reads {n_attn} blocks, expected 165")
    check(len(attn_paths) == 33,
          f"attention consumer's blocks resolve to {len(attn_paths)} files, expected 33")
    print(f"[consumer] {n_attn} attention blocks over {len(attn_paths)} summary paths, "
          "all produced by the 33 phase-C invocations")

    print()
    if FAILURES:
        print(f"FAIL: {len(FAILURES)} of {CHECKS} checks")
        for f in FAILURES:
            print(f"  - {f}")
        return 1
    print(f"PASS: {CHECKS} checks, {len(invs)} invocations, "
          f"{n_consumer} gradient + {len(attn_paths)} attention consumer inputs, "
          "0 failures")
    return 0


if __name__ == "__main__":
    sys.exit(main())
