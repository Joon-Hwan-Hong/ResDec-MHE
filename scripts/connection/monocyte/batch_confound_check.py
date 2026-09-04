"""Does sequencing batch confound the OUTCOME, or only the assay?

WHY THIS DECIDES SOMETHING. The monocyte resilience arm scores 107 donors and restricts itself to
batch B, because batch is confounded with membership of the 516-donor snRNA cohort at Fisher
p < 1e-16 and a mixed-batch split would train on one platform and score on another. That is a sound
reason to avoid a mixed SPLIT. It says nothing about whether batch A can be used at all, and the
manifest already anticipates the answer: it assigns batch A the role `external_repl`.

THE TWO QUESTIONS ARE DIFFERENT, and only the second is a real limitation.

  * Batch differs in the ASSAY (50 bp NovaSeq against 76 bp HiSeq). That is a nuisance: it changes
    quantification, and a model trained on one platform and applied to the other faces a harder
    task. A signal that survives it is stronger; a null under it is ambiguous.
  * Batch differing in the OUTCOME would be a confound. If batch-A donors are systematically more
    or less resilient than batch-B donors, then any cross-batch comparison mixes platform with
    phenotype and the arm should stay where it is.

WHAT IS MEASURED. The deployed residual construction, applied to every manifest donor who can
carry it rather than to the 516 alone: seven continuous pathology axes, two sparse axes as
present/absent, a missingness indicator per axis with one, and cognition regressed on that design.
Then the residual, cognition, and the pathology axes are each compared across batches. The
comparison is made on the SAME construction for both batches, so a difference is in the donors and
not in how their number was built.

RUN: .venv/bin/python scripts/connection/monocyte/batch_confound_check.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from scripts.connection.monocyte.run_resilience_arm import (  # noqa: E402
    CONT, SPARSE, load_metadata, pathology_design,
)

MANIFEST = ROOT / "outputs/canonical/monocyte/sample_manifest.csv"
OUT = ROOT / "outputs/monocyte_quant/batch_confound_check.json"


def compare(a: np.ndarray, b: np.ndarray) -> dict:
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if a.size < 3 or b.size < 3:
        return {"n_a": int(a.size), "n_b": int(b.size), "note": "too few to compare"}
    t = stats.ttest_ind(a, b, equal_var=False)
    pooled = np.sqrt(((a.size - 1) * a.var(ddof=1) + (b.size - 1) * b.var(ddof=1))
                     / (a.size + b.size - 2))
    return {"n_a": int(a.size), "n_b": int(b.size),
            "mean_a": round(float(a.mean()), 4), "mean_b": round(float(b.mean()), 4),
            "cohens_d": round(float((a.mean() - b.mean()) / pooled), 4) if pooled else None,
            "welch_t": round(float(t.statistic), 3), "p": round(float(t.pvalue), 4)}


def main() -> None:
    man = pd.read_csv(MANIFEST)
    u = man.drop_duplicates("individualID")
    u = u[u["has_resilience_target"].astype(str).isin(["True", "1"])].copy()
    md = load_metadata(u["individualID"].astype(str).tolist())
    u = u[u["individualID"].astype(str).isin(md.index)].copy()
    d = md.loc[u["individualID"].astype(str)]

    cog = pd.to_numeric(d["cogn_global"], errors="coerce").to_numpy(float)
    P, names = pathology_design(d)
    ok = np.isfinite(cog) & np.isfinite(P).all(axis=1)
    u, P, cog = u[ok], P[ok], cog[ok]

    # One common residual definition for both batches: fitting on all of them is not leakage,
    # because nothing is being predicted from expression here. The question is only whether the
    # OUTCOME differs by batch.
    ols = LinearRegression().fit(P, cog)
    resid = cog - ols.predict(P)
    isA = u["batch"].astype(str).str.startswith("A").to_numpy()

    axes = {c: pd.to_numeric(d.loc[u["individualID"].astype(str), c],
                             errors="coerce").to_numpy(float) for c in CONT}
    payload = {
        "question": "Whether sequencing batch is associated with the OUTCOME, which would make a "
                    "cross-batch comparison a confounded one, or only with the ASSAY, which makes "
                    "it a harder but honest external replication.",
        "n_donors_with_a_computable_residual": int(len(u)),
        "n_batch_A": int(isA.sum()), "n_batch_B": int((~isA).sum()),
        "pathology_r2_on_cognition": round(float(ols.score(P, cog)), 4),
        "design_terms": names,
        "the_outcome": {"resilience_residual": compare(resid[isA], resid[~isA]),
                        "cognition_itself": compare(cog[isA], cog[~isA])},
        "the_pathology_axes": {c: compare(v[isA], v[~isA]) for c, v in axes.items()},
        "sparse_axes": {c: compare(
            pd.to_numeric(d.loc[u["individualID"].astype(str), c], errors="coerce")
            .fillna(0).to_numpy(float)[isA],
            pd.to_numeric(d.loc[u["individualID"].astype(str), c], errors="coerce")
            .fillna(0).to_numpy(float)[~isA]) for c in SPARSE},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=1) + "\n")

    r = payload["the_outcome"]["resilience_residual"]
    c = payload["the_outcome"]["cognition_itself"]
    print(f"donors with a computable residual: {len(u)}  "
          f"(batch A {int(isA.sum())}, batch B {int((~isA).sum())})")
    print(f"pathology explains R2 {payload['pathology_r2_on_cognition']:.4f} of cognition\n")
    print(f"  RESIDUAL   A {r['mean_a']:+.4f} vs B {r['mean_b']:+.4f}  "
          f"d {r['cohens_d']:+.4f}  Welch t {r['welch_t']:+.3f}  p {r['p']:.4f}")
    print(f"  COGNITION  A {c['mean_a']:+.4f} vs B {c['mean_b']:+.4f}  "
          f"d {c['cohens_d']:+.4f}  Welch t {c['welch_t']:+.3f}  p {c['p']:.4f}")
    print("\n  pathology axes (p):  " + "  ".join(
        f"{k} {v['p']:.3f}" for k, v in payload["the_pathology_axes"].items()))
    print(f"\n[WROTE] {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
