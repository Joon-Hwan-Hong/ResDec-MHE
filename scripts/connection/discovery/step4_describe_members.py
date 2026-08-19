"""STEP 4 of Build D. DESCRIPTIVE decomposition of the two small pre-specified sets.

This is not a fourth hypothesis. The arms were tested in step 3 and their q values are fixed. This
script only asks which members of the narrow sets move with the residual, so the reported effect is
readable as biology rather than as an opaque ridge fit. Every number here is post-hoc and is labelled
so wherever it is quoted.

Both the training-donor and the held-out correlation are printed for each member. A member whose
training and held-out correlations disagree in sign is unstable at this n and must not be quoted as
a direction, which is the point of printing both.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

from common import RESULTS, SEED, bh, cohort_ids, load_serum, metadata, residual_target, serum_matrices  # noqa: E402

N_PERM = 2000


def main() -> None:
    frozen = json.loads((RESULTS / "step2_metabolite_set.json").read_text())
    rng = np.random.default_rng(SEED)
    coh = cohort_ids()
    mb, feat, ann = load_serum()
    md = metadata()
    known = set(md["ROSMAP_IndividualID"])
    inside = [i for i in mb.index if i in coh and i in known]
    outside = [i for i in mb.index if i not in coh and i in known]
    tmap = residual_target(inside + outside, set(inside))
    train = [i for i in inside if np.isfinite(tmap.get(i, np.nan))]
    test = [i for i in outside if np.isfinite(tmap.get(i, np.nan))]
    ytr = np.array([tmap[i] for i in train])
    yte = np.array([tmap[i] for i in test])

    L_tr, L_te, ok = serum_matrices(mb, feat, train, test)
    kept = [c for c, k in zip(feat, ok) if k]
    pos = {c: j for j, c in enumerate(kept)}
    Xtr, Xte = L_tr[:, ok], L_te[:, ok]

    members = sorted(set(frozen["sets"]["W_neuroactive_ligand"]) | set(frozen["sets"]["N_synaptic_vesicle_cycle"]))
    perms = np.array([rng.permutation(len(yte)) for _ in range(N_PERM)])
    rows = []
    for c in members:
        if c not in pos:
            continue
        j = pos[c]
        r_tr = float(stats.pearsonr(Xtr[:, j], ytr)[0])
        r_te = float(stats.pearsonr(Xte[:, j], yte)[0])
        null = np.array([float(stats.pearsonr(Xte[:, j], yte[p])[0]) for p in perms])
        p_two = (int((np.abs(null) >= abs(r_te)).sum()) + 1) / (N_PERM + 1)
        info = frozen["metabolites"][c]
        rows.append(
            {
                "chem_id": c,
                "chemical_name": info["chemical_name"],
                "sub_pathway": info["sub_pathway"],
                "sets": info["sets"],
                "n_train": len(train),
                "n_heldout": len(test),
                "r_train": round(r_tr, 4),
                "r_heldout": round(r_te, 4),
                "p_perm_heldout": round(p_two, 4),
                "sign_agrees": bool(np.sign(r_tr) == np.sign(r_te)),
            }
        )
    q = bh([x["p_perm_heldout"] for x in rows])
    for i, x in enumerate(rows):
        x["q_BH_within_this_descriptive_table"] = round(float(q[i]), 4)
    rows.sort(key=lambda x: -abs(x["r_heldout"]))

    print(f"DESCRIPTIVE, post-hoc. n_train {len(train)}, n_heldout {len(test)}.")
    print(f"{'metabolite':38s} {'set':6s} {'r_train':>8s} {'r_held':>8s} {'p':>7s} {'q':>7s} {'sign':>5s}")
    for x in rows:
        tag = "N" if "N_synaptic_vesicle_cycle" in x["sets"] else "W"
        print(
            f"{x['chemical_name'][:37]:38s} {tag:6s} {x['r_train']:+8.4f} {x['r_heldout']:+8.4f} "
            f"{x['p_perm_heldout']:7.4f} {x['q_BH_within_this_descriptive_table']:7.4f} "
            f"{'yes' if x['sign_agrees'] else 'NO':>5s}"
        )
    out = RESULTS / "step4_member_description.json"
    out.write_text(json.dumps({"note": "post-hoc descriptive, not a hypothesis test", "rows": rows}, indent=2))
    print(f"\nwrote {out}")


main()
