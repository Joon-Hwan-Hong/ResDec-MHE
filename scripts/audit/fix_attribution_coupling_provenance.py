"""Two of the three attribution-coupling numbers were sourced to a hardcoded literal.

WHAT WAS WRONG. `scripts/audit/attribution_coupling_measured.py` computed ONE Spearman and then
wrote a fourth key beside it:

    "reference_zero_baseline": [0.9410, 0.9242, 0.9576]

Those three are typed into the producer at line 59. They are not computed, not read from anything,
and not checked against anything. `number_sources.json` pointed 0.9242 and 0.9576 at elements 1 and
2 of that list, so the ledger reported them as reproducing while comparing a literal against itself.
`fig3.py:180` reads the same list to draw panel E and asserts element 1 equals 0.9242 to 1e-9, which
a literal always satisfies. Three consumers, no measurement behind any of them.

WHERE THE NUMBERS ACTUALLY COME FROM. `.scratchpad/copath/track2_direction_recovery.json`, key
`arms.<arm>.expression_confound.spearman_meanabs_vs_meanexpr`, over three PREDICTION TARGETS scored
by one method:

    canonical_raw_cognition   0.9410426531937554
    gpath_only_resilience     0.9242299313652191
    multi_axis_resilience     0.9576095894322907

So the manuscript's "across three scoring methods" names the wrong axis: it is one scorer,
integrated gradients against a zero reference, applied to raw cognition and two resilience
residuals. That correction is applied in a separate script; this one fixes the provenance beneath
it.

THE ARTIFACT LIVED ONLY IN THE SCRATCHPAD, which is gitignored and tied to a session id, so it is
copied under `outputs/canonical/` first, the way `modalities_snapshot/` already preserves its own
producers' output. Nothing citable is left where a session teardown reaches it.

WHAT THIS SCRIPT DOES, in an order that never leaves a consumer pointing at nothing.
  1. copies the real artifact into outputs/canonical/interpretability/
  2. repoints all three ledger declarations at its real keys
  3. rewrites fig3.py panel E to read the same keys, and loosens its anchor from 1e-9 to 5e-5,
     since the full-precision value differs from the four-figure token the ledger carries
  4. drops the literal from the producer and from the artifact on disk, so it cannot be cited again

RUN: .venv/bin/python scripts/audit/fix_attribution_coupling_provenance.py
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

SCRATCH = ROOT / ".scratchpad/copath/track2_direction_recovery.json"
CANON = ROOT / "outputs/canonical/interpretability/track2_direction_recovery.json"
COUPLING = ROOT / "outputs/canonical/interpretability/captum_ig/attribution_coupling_measured.json"
PRODUCER = ROOT / "scripts/audit/attribution_coupling_measured.py"
FIG3 = ROOT / "scripts/manuscript/figures/fig3.py"
SOURCES = ROOT / "docs/manuscript/number_sources.json"

REL = "outputs/canonical/interpretability/track2_direction_recovery.json"
ARMS = [("0.9410", "canonical_raw_cognition", "raw cognition"),
        ("0.9242", "gpath_only_resilience", "the gpath-only resilience residual"),
        ("0.9576", "multi_axis_resilience", "the multi-axis resilience residual")]


def main() -> None:
    if not SCRATCH.exists():
        raise RuntimeError(f"{SCRATCH} is gone, so the real values cannot be recovered here")
    real = json.loads(SCRATCH.read_text())["arms"]
    for tok, arm, _ in ARMS:
        got = real[arm]["expression_confound"]["spearman_meanabs_vs_meanexpr"]
        if abs(got - float(tok)) > 5e-5:
            raise RuntimeError(f"{arm} holds {got}, which is not {tok}")
    print(f"  three arms verified against {SCRATCH.relative_to(ROOT)}")

    shutil.copy2(SCRATCH, CANON)
    print(f"  copied to {CANON.relative_to(ROOT)}  ({CANON.stat().st_size} bytes)")

    src = json.loads(SOURCES.read_text())
    for tok, arm, human in ARMS:
        src[tok] = {
            "artifact": REL,
            "key": ["arms", arm, "expression_confound", "spearman_meanabs_vs_meanexpr"],
            "note": f"attribution magnitude against mean expression, one scorer on {human}",
        }
    SOURCES.write_text(json.dumps(src, indent=1, ensure_ascii=False) + "\n")
    print("  three declarations repointed at their real keys")

    fig = FIG3.read_text()
    old = ('    c = S.load("outputs/canonical/interpretability/captum_ig/'
           'attribution_coupling_measured.json")\n'
           '    g = S.load("outputs/audit_ig_baseline/gene_lists_by_baseline.json")["arms"]\n'
           '    zero = c["reference_zero_baseline"]\n'
           '    assert abs(zero[1] - S.anchor("0.9242")) < 1e-9\n')
    new = ('    # The three zero-reference points are three PREDICTION TARGETS under one scorer,\n'
           '    # not three scorers. They used to be read from a hardcoded list in the coupling\n'
           '    # producer; they are now read from the run that measured them.\n'
           '    t = S.load("' + REL + '")["arms"]\n'
           '    g = S.load("outputs/audit_ig_baseline/gene_lists_by_baseline.json")["arms"]\n'
           '    zero = [t[a]["expression_confound"]["spearman_meanabs_vs_meanexpr"]\n'
           '            for a in ("canonical_raw_cognition", "gpath_only_resilience",\n'
           '                      "multi_axis_resilience")]\n'
           '    # 5e-5, not 1e-9: the anchor carries four figures and the artifact full precision.\n'
           '    assert abs(zero[1] - S.anchor("0.9242")) < 5e-5\n')
    if old not in fig:
        raise RuntimeError("fig3.py panel_e does not match the expected block")
    FIG3.write_text(fig.replace(old, new))
    print("  fig3.py panel E repointed at the measured values")

    prod = PRODUCER.read_text()
    o = ('                               "p": float(r.pvalue), "gate": GATE, "band": band,\n'
         '                               "reference_zero_baseline": [0.9410, 0.9242, 0.9576]}, '
         'indent=2))')
    n = ('                               "p": float(r.pvalue), "gate": GATE,\n'
         '                               "band": band}, indent=2))')
    if o not in prod:
        raise RuntimeError("the producer does not carry the literal in the expected form")
    PRODUCER.write_text(prod.replace(o, n))
    print("  literal removed from the producer")

    cj = json.loads(COUPLING.read_text())
    cj.pop("reference_zero_baseline", None)
    COUPLING.write_text(json.dumps(cj, indent=2) + "\n")
    print(f"  literal removed from {COUPLING.relative_to(ROOT)}")

    r = subprocess.run([sys.executable, str(ROOT / "scripts/manuscript/build_number_ledger.py"),
                        "--write"], capture_output=True, text=True, cwd=ROOT)
    for line in r.stdout.splitlines():
        if "entries" in line or "reproduce" in line or "FAIL" in line:
            print("  " + line.strip())
    if r.returncode != 0:
        raise RuntimeError("the ledger no longer reproduces; see above")


if __name__ == "__main__":
    main()
