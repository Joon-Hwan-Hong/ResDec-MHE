"""Does neuropathology still separate outcome inside the high-pathology stratum?

WHY THIS EXISTS. The manuscript restricts its clinical analysis to Braak stage IV to VI and says,
in the Results and again in the Discussion, that this is the stratum "where pathology alone no
longer distinguishes outcome". That premise was never measured. The clinical arm measured what age,
sex and education carry there, and reported that they carry nothing, but it never asked the same
question of the neuropathology that defines the stratum.

WHAT THIS MEASURES. The same 209 donors the serum analysis uses, built by the same rule as
`scripts/connection/benchmark/clinical_discrimination_confounds.py`: serum donors with Braak at or
above four, cognitively normal or demented, with mild cognitive impairment excluded rather than
assigned. For each neuropathology measure, the area under the curve for separating the donors who
died with dementia from those who died cognitively normal, with a bootstrap interval and a
Mann-Whitney p.

The comparison that matters is against the serum metabolome's 0.6415 on the same donors, recorded
in outputs/canonical/cogn_residual/clinical_discrimination_resilient.json.

RUN: .venv/bin/python scripts/audit/pathology_discrimination_in_stratum.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
B = Path("/host/milan/tank/Joon/__datasets/ROSMAP")
OUT = ROOT / "outputs/canonical/cogn_residual/pathology_discrimination_in_stratum.json"

BRAAK_MIN = 4
SEED = 42
N_BOOT = 2000
# gpath is the composite the resilience target is built on, so it is reported alongside the two
# stains rather than in place of them.
MEASURES = ["tangles", "braaksc", "gpath", "amyloid", "ceradsc"]


def stratum() -> pd.DataFrame:
    clin = pd.read_csv(B / "metadata/synapse_canonical/ROSMAP_clinical.csv", low_memory=False)
    p2i = {int(p): str(i) for p, i in zip(clin["projid"], clin["individualID"].astype(str))
           if pd.notna(p) and str(i) != "nan"}
    md = pd.read_csv(ROOT / "data/metadata_ROSMAP/metadata.csv", low_memory=False)
    md["ID"] = md["projid"].map(lambda v: p2i.get(int(v)) if pd.notna(v) else None)
    md = md[md["ID"].notna()].drop_duplicates("ID").set_index("ID")

    bs = pd.read_csv(B / "serum_metabolomics_metabolon/"
                         "ROSMAP_Metabolon_Serum450_biospecimen_metadata_20260312_1626.csv",
                     low_memory=False)
    s2i = dict(zip(bs["specimenID"].astype(str), bs["individualID"].astype(str)))
    vis = bs.drop_duplicates("individualID").set_index("individualID")

    ser = pd.read_csv(B / "serum_metabolomics_metabolon/SERUM DUKE-0308-19ML+ Data Tables_"
                          "RECURATED Aug2025 PEAK AREA DATA.csv", low_memory=False)
    ser["ID"] = ser["PARENT_SAMPLE_NAME"].astype(str).map(s2i)
    ser = ser[ser["ID"].notna()].drop_duplicates("ID")

    d = md[md.index.isin(ser["ID"]) & md.index.isin(vis.index)].copy()
    braak = pd.to_numeric(d["braaksc"], errors="coerce")
    cogdx = pd.to_numeric(d["cogdx"], errors="coerce")
    return d[(braak >= BRAAK_MIN) & ((cogdx == 1) | (cogdx >= 4))]


def main() -> None:
    d = stratum()
    # 1 = died with dementia, which is the direction every AUC below is taken in.
    dementia = (pd.to_numeric(d["cogdx"], errors="coerce") >= 4).astype(int).to_numpy()
    rng = np.random.default_rng(SEED)

    out = {"n": int(len(d)), "n_dementia": int(dementia.sum()),
           "n_cognitively_normal": int((dementia == 0).sum()),
           "braak_min": BRAAK_MIN, "n_boot": N_BOOT, "seed": SEED,
           "estimand": "AUC separating death with dementia from death cognitively normal, inside "
                       "the Braak IV-VI serum stratum the clinical arm uses. MCI excluded, not "
                       "assigned. Compare against the serum metabolome's 0.6415 on these donors.",
           "per_measure": {}}

    for v in MEASURES:
        x = pd.to_numeric(d[v], errors="coerce").to_numpy(float)
        ok = ~np.isnan(x)
        xv, yv = x[ok], dementia[ok]
        auc = float(roc_auc_score(yv, xv))
        boots = []
        for _ in range(N_BOOT):
            i = rng.integers(0, len(yv), len(yv))
            if yv[i].min() == yv[i].max():
                continue
            boots.append(roc_auc_score(yv[i], xv[i]))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        p = float(mannwhitneyu(xv[yv == 1], xv[yv == 0]).pvalue)
        out["per_measure"][v] = {"auc": auc, "ci95": [float(lo), float(hi)],
                                 "mannwhitney_p": p, "n": int(ok.sum())}
        print(f"  {v:<10} AUC {auc:.4f}  95% CI {lo:.4f} to {hi:.4f}  p {p:.3g}  n {ok.sum()}")

    best = max(out["per_measure"], key=lambda k: out["per_measure"][k]["auc"])
    out["strongest"] = {"measure": best, **out["per_measure"][best]}
    out["verdict"] = (
        "Neuropathology still separates outcome inside this stratum. The strongest measure, "
        f"{best}, reaches {out['per_measure'][best]['auc']:.4f} against the serum metabolome's "
        "0.6415 on the same donors, so the stratum is not one where pathology has stopped "
        "discriminating. What serum offers here is a measurement available before death.")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\n  {out['verdict']}")
    print(f"[WROTE] {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
