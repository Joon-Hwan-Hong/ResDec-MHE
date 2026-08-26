"""#424: what the SEA-AD per-fold occlusion re-run discharges, checked one issue at a time.

The run regenerates all ten regions under ONE current producer, into a fresh tree,
with the deployed artifacts left in place. That single pass addresses four separate
things, and they must be checked separately because they can fail independently.

1. CONFOUND 1, THE ESTIMAND. SEA-AD reports mean_subj|mean_fold Delta| while ROSMAP
   reports mean_subj|Delta|. By Jensen the SEA-AD form is strictly smaller, and the
   shrinkage scales with cross-fold SIGN DISAGREEMENT, so it is non-uniform and can
   move the within-SEA-AD ranking the 10-of-10 base claim reads off. The producer
   emits `{target}_delta_per_fold` but 0 of 10 deployed artifacts carry it, so the
   two estimators are only comparable after this re-run. Here we compute BOTH from
   one artifact and compare the rankings.

2. CONFOUND 1's LABEL (D305). All ten deployed artifacts carry the scoring string
   "Per-CT importance = mean over subjects of |Delta|", which is TRUE of ROSMAP and
   FALSE of SEA-AD. D207 fixed `_scoring_string` to branch; the fix postdates every
   artifact. An artifact with a missing note under-informs; one with a WRONG note
   misinforms.

3. CONFOUND 2, THE NPT CONTEXT (D303). ROSMAP's head sees 24 donors, SEA-AD's sees
   the whole region roster (34 to 84). The producer emits `n_donors_in_context` and
   a note saying `assert_canonical_batching` validates the DISCARDED ROSMAP
   dataloader; 0 of 10 deployed artifacts carry it.

4. THE TWO-VINTAGE SPLIT (D304). The deployed ten straddle commit 6105465: DFC, V1C
   and FI predate it, the other seven follow. DFC is the PRE-REGISTERED PRIMARY. The
   commit's `raw` default is DESIGNED inert ("raw keeps the pre-bracket path") but
   design intent is not verification. Regenerating all ten under one producer tests
   it: if the values reproduce, the inertness claim becomes MEASURED.

Instrument: GPU forwards reduced to per-cell-type rankings, so rank agreement and
argmax identity; equality is not the bar for the values, though the SCHEMA checks
(keys present, strings branched) are exact.
"""
from __future__ import annotations

import datetime
import json
import pathlib

import numpy as np
from scipy.stats import spearmanr

ROOT = pathlib.Path(__file__).resolve().parents[2]
NEW = ROOT / "outputs/replication/seaad/whole_model/occlusion_perfold"
OLD = ROOT / "outputs/replication/seaad/whole_model/occlusion"
REGIONS = ("DFC", "MTG", "MEC", "V1C", "ITG", "AnG", "STG", "FI", "HIP", "LEC")
OLD_VINTAGE = {"DFC", "V1C", "FI"}          # predate commit 6105465 (D304)
# The Jensen shrinkage applies to every occlusion target, not only the one the
# 10-of-10 headline reads. base and residual are the two halves of the dissociation.
TARGETS = ("base", "residual", "composite")


def main() -> int:
    done = [r for r in REGIONS if (NEW / r / "occlusion_per_ct_importance.json").exists()]
    print(f"regions regenerated: {len(done)}/10  {done}")
    if not done:
        print(f"not written yet: {NEW}")
        return 1

    print(f"\n{'='*78}\n1+2+3. SCHEMA: does each new artifact carry what the deployed one lacked?")
    # The context block lives at provenance.npt_head_context (run_occlusion.py:652), NOT
    # in `caveat`, which is a plain string. Checking `caveat` reported a FALSE gap on
    # every region while the producer was emitting the field correctly all along.
    print(f"{'region':<7}{'per_fold':>10}{'n_donors_ctx':>14}{'scoring branched':>18}")
    for r in done:
        j = json.loads((NEW / r / "occlusion_per_ct_importance.json").read_text())
        npz = NEW / r / "occlusion_deltas.npz"
        has_pf = False
        if npz.exists():
            has_pf = any("per_fold" in k for k in np.load(npz, allow_pickle=True).files)
        ctx = (j.get("provenance") or {}).get("npt_head_context") or {}
        n_ctx = ctx.get("n_donors_in_context", "ABSENT")
        sc = str(j.get("scoring", ""))
        branched = any(k in sc for k in ("mean_fold", "ensemble", "Jensen", "fold"))
        print(f"  {r:<5}{str(has_pf):>10}{str(n_ctx):>14}{str(branched):>18}")

    # One load per region for BOTH trees, reused by the vintage and estimand sections.
    cache = {r: _region_arrays(r) for r in done}

    print(f"\n{'='*78}\n4. VINTAGE: do the regenerated values reproduce the deployed ones?")
    print("   (DFC, V1C, FI predate commit 6105465; the other seven follow it)")
    # Cross-check the hardcoded OLD_VINTAGE set against the DEPLOYED artifacts' own
    # mtimes, so the split is verified rather than asserted. The two vintages were
    # written on 2026-07-16 and 2026-07-22, which is a clean separation.
    stamps = {}
    for rr in REGIONS:
        f = OLD / rr / "occlusion_per_ct_importance.json"
        if f.exists():
            stamps[rr] = datetime.date.fromtimestamp(f.stat().st_mtime)
    if stamps:
        cutoff = datetime.date(2026, 7, 20)
        derived = {rr for rr, d in stamps.items() if d < cutoff}
        if derived == OLD_VINTAGE:
            print(f"   vintage split VERIFIED from deployed mtimes: {sorted(derived)} are older")
        else:
            print(f"   *** the hardcoded OLD_VINTAGE {sorted(OLD_VINTAGE)} disagrees with the")
            print(f"       mtime-derived split {sorted(derived)}; the labels below may be wrong ***")
    print("   NOTE: vintage is keyed on the REGION NAME, never on the artifact's")
    print("   `git_commit`. Those stamps VARY across regions in the regenerated tree")
    print("   because git_sha() is sampled at payload-write time and commits landed")
    print("   mid-run. They do NOT name different code: this producer's import closure")
    print("   is byte-identical across every stamped commit, so the values are fully")
    print("   comparable. See PROVENANCE-NOTE.md beside the artifacts.")
    # All three targets, for the same reason the estimand check uses all three: the
    # vintage question is whether the PRODUCER changed, and a producer change need not
    # show up on the one target the headline reads.
    hdr = "".join(f"{t[:4]:>9}/{'am':<3}" for t in TARGETS)
    print(f"  {'region':<7}{'vintage':>8}   {hdr}   (rho vs deployed / argmax same)")
    for r in done:
        reg = cache[r]
        cells = []
        for t in TARGETS:
            key = f"{t}_delta"
            if key not in reg["files"] or key not in reg["old_files"]:
                cells.append(f"{'n/a':>9}/{'-':<3}")
                continue
            nb = np.abs(reg["arrays"][key]).mean(0)
            ob = np.abs(reg["old_arrays"][key]).mean(0)
            rho = spearmanr(nb, ob).statistic
            same = int(nb.argmax()) == int(ob.argmax())
            cells.append(f"{rho:>9.4f}/{'Y' if same else 'N':<3}")
        print(f"  {r:<7}{('OLD' if r in OLD_VINTAGE else 'new'):>8}   {''.join(cells)}")

    print(f"\n{'='*78}\n1. THE ESTIMAND: both reductions from ONE artifact, per region")
    print("   ensemble-then-abs is what SEA-AD deployed; abs-then-mean is ROSMAP's form.")
    print("   Checked for ALL THREE targets, not just base: the Jensen shrinkage applies")
    print("   to every one, and the base-vs-residual dissociation reads off two of them,")
    print("   so checking only the base would be claiming coverage of a sampled list.")
    for target in TARGETS:
        print(f"\n  --- target: {target} ---")
        if target == "residual":
            print("  CAUTION: this arm is BATCH-WIDE, and its top will read as Splatter.")
            print("  That is the RETRACTED answer, not a live result. EXP-106/119 showed the")
            print("  batch-wide protocol attenuates the residual arm 1.963x and CHANGES its")
            print("  argmax to Fibroblast under the per-subject protocol, and BOTH structural")
            print("  floors reproduce whichever answer the protocol yields, so neither is")
            print("  writeable. `--residual-per-subject` is ROSMAP-only by design: the SEA-AD")
            print("  path reduces through residual_ct_deltas_chunked, which has no per-subject")
            print("  primitive. So this run cannot speak to the correction, and the rows below")
            print("  test the ESTIMAND only.")
        print(f"  {'region':<7}{'rho(two estimands)':>21}{'argmax same':>13}   ensemble-top / perfold-top")
        _estimand_table(done, target, cache)
    _closing_caveat()
    return 0


def _region_arrays(r: str) -> dict:
    """Open one region's npz and sibling json ONCE.

    The per-fold stacks are (n_folds, n_subjects, 31) float32 and every target is read
    for three different reductions, so reopening per target is pure repeated IO on the
    same bytes. Returns the raw arrays plus the axis metadata the checks need.
    """
    z = np.load(NEW / r / "occlusion_deltas.npz", allow_pickle=True)
    jj = json.loads((NEW / r / "occlusion_per_ct_importance.json").read_text())
    old_path = OLD / r / "occlusion_deltas.npz"
    oz = np.load(old_path, allow_pickle=True) if old_path.exists() else None
    return {
        "files": set(z.files),
        # RAW dtype, deliberately. Promoting float32 to float64 here changes the
        # accumulation precision of the later .mean(0) and flips near-tied ranks: it
        # moved ITG's vintage rho from 0.9294 to 0.9282. Each section converts as it
        # always did, so this cache is pure IO reuse and nothing else.
        "arrays": {k: z[k] for k in z.files if k.endswith("_delta")
                   or k.endswith("_delta_per_fold")},
        "old_files": set(oz.files) if oz is not None else set(),
        "old_arrays": ({k: oz[k] for k in oz.files if k.endswith("_delta")}
                       if oz is not None else {}),
        "cts": [str(c) for c in jj.get("cell_types", [])] or None,
        "want": (int(jj["n_folds"]), int(jj["n_subjects"]), int(jj["n_cell_types"])),
    }


def _estimand_table(done: list[str], target: str, cache: dict) -> None:
    for r in done:
        reg = cache[r]
        pf_key = next((k for k in reg["files"]
                       if k.startswith(f"{target}_delta") and "per_fold" in k), None)
        if pf_key is None:
            print(f"  {r:<5} per-fold stack absent; the re-run did not emit it")
            continue
        pf = np.asarray(reg["arrays"][pf_key], float)   # [folds, subjects, cell types]
        # The npz carries no cell-type axis; the names and the axis sizes live in the
        # sibling JSON (verified against a deployed artifact before this run existed).
        cts = reg["cts"]
        # ENFORCE the axis order. If it were wrong, BOTH reductions below would be
        # wrong in the SAME way and would still agree with each other, so "the argmax
        # agrees" would be vacuous. Verified once by hand as (5, 80, 31) on DFC; this
        # asserts it for every region. The sizes are mutually distinct, so a shape
        # match pins the order rather than merely being consistent with it.
        want = reg["want"]
        if pf.shape != want:
            print(f"  {r:<5} per-fold stack is {pf.shape}, expected {want}; the two "
                  "estimands would be computed over the wrong axes. SKIPPED.")
            continue
        if len(set(want)) < 3:
            print(f"  {r:<5} NOTE: two axis sizes coincide {want}, so the shape check "
                  "cannot fully pin the order for this region.")
        ens = np.abs(pf.mean(0)).mean(0)             # mean_subj |mean_fold Delta|  (SEA-AD)
        per = np.abs(pf).mean(1).mean(0)             # mean_subj mean_fold |Delta|  (ROSMAP-like)
        rho = spearmanr(ens, per).statistic
        same = int(ens.argmax()) == int(per.argmax())
        a = cts[int(ens.argmax())] if cts else int(ens.argmax())
        b = cts[int(per.argmax())] if cts else int(per.argmax())
        print(f"  {r:<5}{rho:>21.4f}{str(same):>13}   {a} / {b}")


def _closing_caveat() -> None:
    print("\n  If the argmax agrees in all ten, the Jensen shrinkage does NOT move the")
    print("  ranking the 10-of-10 claim reads off, and confound 1 discharges in the")
    print("  claim's favour. If it moves in any region, the claim needs restating.")
    print("\n  " + "!" * 72)
    print("  DO NOT READ A CLEAN RESULT HERE AS SUPPORT FOR THE CROSS-COHORT CLAIM.")
    print("  This run tests how the quantity is MEASURED (estimand, label, context,")
    print("  producer vintage). It does not touch confound 2, which is that")
    print("  `marginal_matched` reproduces Deep-layer corticothalamic and 6b as the BASE")
    print("  argmax in 10 of 10 SEA-AD regions from STRUCTURELESS input (EXP-110 2nd")
    print("  addendum / D241). That is already measured and it stands AGAINST the claim.")
    print("  A run that cleans up how a result is measured cannot change what it says.")
    print("  Pre-registered before these data landed; see D329.")
    print("  " + "!" * 72)


if __name__ == "__main__":
    raise SystemExit(main())
