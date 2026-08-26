"""Re-derive the base-versus-residual paragraph's numbers from primary artifacts.

Companion to `verify.py`, kept separate because that script's docstring scopes it to the
numbers added on 2026-08-06 and this paragraph was added on 2026-08-08. Same contract: every
figure the prose states must re-derive here in one command, so the paragraph can be
re-checked after any artifact refresh rather than trusted because it was checked once.

THE INSTRUMENT IS AN ARGMAX COUNT AND A RANK CORRELATION, DELIBERATELY REPORTED SEPARATELY.
The paragraph's sharpest claim is that the two floors split 1-of-10 against 10-of-10 on the
base argmax WHILE both track the base's full ranking at rho about +0.98. A check that
collapsed those into one number could not see the thing being claimed.
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
from scipy.stats import spearmanr

ROOT = pathlib.Path(__file__).resolve().parents[2]
SEAAD = ROOT / "outputs/replication/seaad/whole_model/structural_floor"
REGIONS = ["DFC", "MTG", "MEC", "AnG", "FI", "HIP", "ITG", "LEC", "STG", "V1C"]
OK, BAD = [], []


def check(label, got, want, tol=5e-3, fmt="{:.4f}"):
    same = abs(float(got) - float(want)) <= tol
    (OK if same else BAD).append(label)
    print(f"  [{'ok ' if same else 'FAIL'}] {label:<54} draft {fmt.format(want)}   "
          f"artifact {fmt.format(got)}")


def _vec(node, target):
    """Per-cell-type importance for one target, as a float vector.

    The artifact nests as ``<node>["per_ct_importance"][target]`` and stores a LIST already
    aligned to ``cell_types``, not a name-keyed dict. Indexing it positionally is only safe
    because every block in one file shares that one ordering, which is asserted by the
    length check at the call site.
    """
    return np.asarray(node["per_ct_importance"][target], dtype=float)


print("=== base argmax and its two floors, across the ten SEA-AD regions ===")
gene_hits = mm_hits = n_seen = 0
rho_gene, rho_mm = [], []
missing = []
for r in REGIONS:
    p = SEAAD / r / "structural_floor.json"
    if not p.exists():
        missing.append(r)
        continue
    j = json.loads(p.read_text())
    cts = j["cell_types"]
    obs = _vec(j["observed"], "base")
    assert len(obs) == len(cts), f"{r}: {len(obs)} scores against {len(cts)} cell types"
    top = cts[int(np.argmax(obs))]
    for name, hits, acc in (("gene_axis", "g", rho_gene), ("marginal_matched", "m", rho_mm)):
        fl = _vec(j["structural_floor"][name], "base")
        acc.append(spearmanr(obs, fl).statistic)
        if cts[int(np.argmax(fl))] == top:
            if name == "gene_axis":
                gene_hits += 1
            else:
                mm_hits += 1
    n_seen += 1
    print(f"    {r:<4} observed base argmax = {top}")

if missing:
    # A partial roster silently shrinks every denominator below, which is exactly the
    # failure mode a count-based claim cannot survive. Refuse rather than rescale.
    BAD.append(f"structural_floor.json absent for {missing}; denominators would be wrong")
    print(f"  [FAIL] regions missing an artifact: {missing}")
else:
    check("regions with a base floor artifact", n_seen, 10, tol=0, fmt="{:.0f}")
    check("gene_axis reproduces the base argmax", gene_hits, 1, tol=0, fmt="{:.0f}")
    check("marginal_matched reproduces the base argmax", mm_hits, 10, tol=0, fmt="{:.0f}")
    check("mean rho, observed base vs gene_axis", float(np.mean(rho_gene)), 0.983, tol=0.02)
    check("mean rho, observed base vs marginal_matched", float(np.mean(rho_mm)), 0.986, tol=0.02)

print("\n=== the residual head fails its floor under the CORRECTED per-subject protocol ===")
pf = ROOT / "outputs/canonical/interpretability/whole_model/structural_floor_residual_per_subject"
p = pf / "structural_floor.json"
if not p.exists():
    BAD.append(f"per-subject residual floor artifact absent at {p}")
    print(f"  [FAIL] absent: {p}")
else:
    j = json.loads(p.read_text())
    cts = j["cell_types"]
    obs = _vec(j["observed"], "residual")
    assert len(obs) == len(cts)
    top = cts[int(np.argmax(obs))]
    print(f"    observed per-subject residual argmax = {top}")
    _ok = top == "Fibroblast"
    (OK if _ok else BAD).append("per-subject residual argmax is Fibroblast")
    print(f"  [{'ok ' if _ok else 'FAIL'}] per-subject residual argmax is Fibroblast"
          f"{'':<10} draft Fibroblast   artifact {top}")
    for name, want in (("gene_axis", 0.9645), ("marginal_matched", 0.8565)):
        fl = _vec(j["structural_floor"][name], "residual")
        check(f"rho, per-subject residual vs {name}", spearmanr(obs, fl).statistic, want, tol=0.02)
        ftop = cts[int(np.argmax(fl))]
        _ok = ftop == top
        (OK if _ok else BAD).append(f"{name} reproduces the per-subject residual argmax")
        print(f"  [{'ok ' if _ok else 'FAIL'}] {name} reproduces that argmax"
              f"{'':<18} draft {top}   artifact {ftop}")

print("\n" + "=" * 78)
print(f"VERIFIED FROM ARTIFACTS: {len(OK)} of {len(OK) + len(BAD)}")
if BAD:
    print("FAILED:")
    for b in BAD:
        print(f"   {b}")
print("""
NOT verified here, and named so the gap is visible rather than implied:
  * the residual head's max |dR2| ~0.0035 is a LOCO number and lives in verify.py's scope;
  * the 84-distinct-donor count is checked by the transport paragraph's existing coverage;
  * the BATCH-WIDE residual argmax (Splatter) is deliberately not re-derived, because the
    paragraph cites it only to say the protocol changes the answer, and D338 records that
    neither the 9-of-10 nor the 10-of-10 count is quotable.""")
raise SystemExit(1 if BAD else 0)
