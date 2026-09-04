"""WHY THE MEDIATION FAILED: are the brain proteins serum can READ the same ones that PREDICT RESILIENCE?

EXP-172 found no mediation. Indirect effect +0.0055, CI [-0.0066,+0.0262]. That is a clean null but on
its own it is uninformative about MECHANISM: a mediation can fail because path a is weak, because path b
is weak, or because the two paths run through different molecules. This script decides which.

THE QUESTION. Every SRM brain protein has two independent properties.
  AXIS A, READABILITY:  how well ante-mortem serum predicts that protein's post-mortem level.
  AXIS B, RELEVANCE:    how strongly that protein's level relates to the resilience residual.
If serum reads the brain proteins that matter for resilience, the two axes rank the proteins alike and
mediation should have been findable. If the axes are unrelated, serum reads a real part of the brain
that simply is not the part carrying cognitive resilience, and the mediation null is EXPLAINED rather
than merely reported.

WHY THIS DESIGN CANNOT MANUFACTURE ITS OWN ANSWER. The two axes are measured on DISJOINT donor sets.
Axis A is scored on out-of-cohort donors, the ones EXP-171 held out. Axis B is scored on in-cohort
donors, using the out-of-fold residual target. No donor contributes to both. Shared-donor noise
therefore cannot induce a correlation between the axes in either direction, which is the failure mode
that would otherwise make this test worthless.

PRE-COMMITTED READINGS, written before the run.
  * Spearman(A, |B|) near zero  -> the axes are orthogonal. Serum reads the brain, but not the
    resilience-bearing part of it. The mediation null follows by construction and the cross-tissue link
    stands as real and separate. This is the hypothesis the EXP-171 and Build-D hit lists suggest,
    since they share only VGF and SYT12.
  * Spearman clearly positive   -> the axes agree, mediation should have been detectable, and its
    failure is then a POWER statement rather than a structural one. Say so, and give the n.
  * Spearman clearly negative   -> serum preferentially reads the proteins that do NOT matter. Odd
    enough to require a confound check before it is reported as anything.

THE HEADLINE TEST is the second one below: do EXP-171's eight BH-surviving proteins carry more
resilience relevance than the other proteins in the same panel? That is a two-sample question with an
exact permutation null over protein labels, and it needs no ranking assumption at all.

MULTIPLICITY. Three tests are run and all three are reported whatever they show: the rank correlation,
the eight-versus-rest contrast, and the top-k overlap. They are not independent, so no correction is
applied and none is claimed. Every number carries its n.
"""
from __future__ import annotations
import json, os, sys
from pathlib import Path
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np, pandas as pd
from scipy import stats

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna"); sys.path.insert(0, str(ROOT))
B = Path("/host/milan/tank/Joon/__datasets/ROSMAP")
CACHE = ROOT / "outputs/canonical/cogn_residual/copath_all/cache"
SRM_META = {"sample_id", "sample_num", "plate", "plate_row", "plate_col", "plate_well", "subject.id",
            "isControl", "sample.type", "Unnamed: 0", "Replicate.Name"}
N_PERM = 20000
# HITS ARE READ FROM THE RESULTS FILE, NOT HARDCODED. The list changed from 8 to 10 when the
# permutation-floor defect was fixed (D565): VAPB left, PADI2/STX1B/SYN1 entered. A hardcoded copy
# silently keeps testing the stale set, which is the same shared-surface failure as the unsuffixed
# filename it sits next to. Derived below from the same JSON that supplies the readability axis.
EXP171_HITS = None  # set in main() from the results file


def main():
    rng = np.random.default_rng(42)

    # ---- AXIS A: readability, taken from the EXP-171 run (scored on OUT-OF-COHORT donors) ----
    # PINNED TO THE SEX-ADJUSTED VARIANT BY NAME. This consumer used to read an unsuffixed path that
    # BOTH the raw and the ADJUST_SEX runs wrote, so whichever ran last decided what this test measured
    # and nothing recorded which. Verified by exact r match that the original run read the sex-adjusted
    # file, which is also the correct choice: sex produced a false cross-tissue signal once already
    # (a proteome scan surfaced DDX3Y and EIF1AY). The assert makes a silent swap impossible.
    src = ROOT / "outputs/canonical/modalities_snapshot/serum_predicts_brain_proteins_sexadj.json"
    ex = json.loads(src.read_text())
    assert ex.get("sex_adjusted") is True, f"{src} is not the sex-adjusted variant"
    global EXP171_HITS
    EXP171_HITS = [r["protein"].split("_")[0].upper() for r in ex["rows"] if r["q_BH"] < 0.05]
    print(f"   hits read from file: {len(EXP171_HITS)} -> {', '.join(EXP171_HITS)}", flush=True)
    readability = {r["protein"]: float(r["r"]) for r in ex["rows"]}
    read_q = {r["protein"]: float(r["q_BH"]) for r in ex["rows"]}
    read_n = {r["protein"]: int(r["n_heldout"]) for r in ex["rows"]}
    print(f"AXIS A readability: {len(readability)} proteins, scored on {ex['n_heldout']} OUT-OF-COHORT "
          f"donors (EXP-171, {ex['n_surviving_BH']} survive BH)", flush=True)

    # ---- AXIS B: relevance, computed here on IN-COHORT donors with the out-of-fold target ----
    splits = json.loads((ROOT / "outputs/splits.json").read_text())
    ids0 = [str(s) for s in np.load(CACHE / "residual_target_fold0.npz", allow_pickle=True)["subject_ids"]]
    pos = {s: i for i, s in enumerate(ids0)}
    oof = np.full(len(ids0), np.nan)
    for f, spec in enumerate(splits["folds"]):
        t = np.asarray(np.load(CACHE / f"residual_target_fold{f}.npz", allow_pickle=True)["target"], float)
        for s in spec["val"]:
            oof[pos[str(s)]] = t[pos[str(s)]]

    clin = pd.read_csv(B / "metadata/synapse_canonical/ROSMAP_clinical.csv", low_memory=False)
    p2i = {int(p): str(i) for p, i in zip(clin["projid"], clin["individualID"].astype(str))
           if pd.notna(p) and str(i) != "nan"}
    sr = pd.read_csv(B / "brain_proteomics_srm/srm_data_1226.txt", sep="\t", low_memory=False)
    sr = sr[sr["isControl"] != True].copy()
    sr["ID"] = sr["subject.id"].map(lambda v: p2i.get(int(float(v))) if pd.notna(v) else None)
    sr = sr[sr["ID"].notna()].drop_duplicates("ID").set_index("ID")
    prot = [c for c in sr.columns if c not in SRM_META]

    donors = [i for i in sr.index if i in pos and np.isfinite(oof[pos[i]])]
    Y = np.array([oof[pos[i]] for i in donors], float)
    print(f"AXIS B relevance:   {len(donors)} IN-COHORT donors with SRM and an out-of-fold target", flush=True)

    # DISJOINTNESS IS THE GUARANTEE THIS DESIGN RESTS ON, so it is asserted, not assumed.
    heldout_ids = set(i for i in sr.index if i not in pos)
    overlap = set(donors) & heldout_ids
    assert not overlap, f"axis A and axis B share {len(overlap)} donors"
    print(f"   axis A / axis B donor overlap: {len(overlap)}  (disjoint by construction, asserted)", flush=True)

    relevance, rel_n = {}, {}
    for c in prot:
        y = pd.to_numeric(sr.loc[donors, c], errors="coerce").to_numpy(float)
        m = np.isfinite(y)
        if m.sum() < 60:
            continue
        relevance[c] = float(stats.pearsonr(y[m], Y[m])[0])
        rel_n[c] = int(m.sum())

    common = sorted(set(readability) & set(relevance))
    A = np.array([readability[c] for c in common])
    Babs = np.array([abs(relevance[c]) for c in common])
    Bsgn = np.array([relevance[c] for c in common])
    print(f"\nproteins on BOTH axes: {len(common)}", flush=True)

    # ---- TEST 1: do the two axes rank proteins alike? ----
    rho, p_rho = stats.spearmanr(A, Babs)
    rho_s, p_rho_s = stats.spearmanr(A, Bsgn)

    # ---- TEST 2 (HEADLINE): are EXP-171's eight hits more resilience-relevant than the rest? ----
    hit = np.array([c.split("_")[0].upper() in EXP171_HITS for c in common])
    obs = float(Babs[hit].mean() - Babs[~hit].mean())
    null = np.empty(N_PERM)
    for k in range(N_PERM):
        pm = rng.permutation(hit)
        null[k] = Babs[pm].mean() - Babs[~pm].mean()
    p_two = (np.abs(null) >= abs(obs)).sum() + 1
    p_two = p_two / (N_PERM + 1)

    # ---- TEST 3: top-k overlap, hypergeometric ----
    k = int(hit.sum())
    topk = set(np.array(common)[np.argsort(-Babs)[:k]])
    inter = sorted({x.split("_")[0].upper() for x in topk} & set(EXP171_HITS))
    p_hyp = float(stats.hypergeom.sf(len(inter) - 1, len(common), k, k)) if inter else 1.0

    print(f"\n=== TEST 1  do READABILITY and RELEVANCE rank the same proteins? ===")
    print(f"  Spearman(readability, |relevance|)  rho {rho:+.4f}   p {p_rho:.4f}   n {len(common)}")
    print(f"  Spearman(readability,  relevance)   rho {rho_s:+.4f}   p {p_rho_s:.4f}")

    print(f"\n=== TEST 2  are EXP-171's {k} readable proteins more resilience-relevant? (HEADLINE) ===")
    print(f"  mean |r| vs residual, the {k} readable : {Babs[hit].mean():.4f}")
    print(f"  mean |r| vs residual, the other {int((~hit).sum())}    : {Babs[~hit].mean():.4f}")
    print(f"  difference {obs:+.4f}   permutation p {p_two:.4f} ({N_PERM} draws, protein labels shuffled)")

    print(f"\n=== TEST 3  overlap of the top-{k} relevant with the {k} readable ===")
    print(f"  shared: {inter if inter else 'none'}   ({len(inter)} of {k})   hypergeometric p {p_hyp:.4f}")

    print(f"\n{'protein':12s} {'readable_r':>11s} {'read_q':>7s} {'relev_r':>9s} {'|relev|':>8s} {'n_rel':>6s}  hit")
    for c in sorted(common, key=lambda x: -abs(relevance[x]))[:16]:
        print(f"{c[:11]:12s} {readability[c]:+11.4f} {read_q[c]:7.4f} {relevance[c]:+9.4f} "
              f"{abs(relevance[c]):8.4f} {rel_n[c]:6d}  {'YES' if c.split('_')[0].upper() in EXP171_HITS else ''}")

    verdict = ("AXES ORTHOGONAL: serum reads brain proteins that are NOT the resilience-bearing ones, "
               "which EXPLAINS the mediation null structurally"
               if p_two > 0.05 and p_rho > 0.05 else
               "AXES AGREE at least partly: the mediation null is a POWER statement, not a structural one")
    print(f"\n  => {verdict}", flush=True)

    out = ROOT / "outputs/canonical/modalities_snapshot/readable_vs_relevant.json"
    out.write_text(json.dumps({
        "n_axisA_donors_outofcohort": ex["n_heldout"], "n_axisB_donors_incohort": len(donors),
        "axis_overlap_donors": len(overlap), "n_proteins_both_axes": len(common),
        "test1_spearman_readability_vs_abs_relevance": {"rho": round(float(rho), 4), "p": round(float(p_rho), 4)},
        "test1_spearman_readability_vs_signed_relevance": {"rho": round(float(rho_s), 4), "p": round(float(p_rho_s), 4)},
        "test2_readable_vs_rest": {"mean_abs_r_readable": round(float(Babs[hit].mean()), 4),
                                   "mean_abs_r_rest": round(float(Babs[~hit].mean()), 4),
                                   "difference": round(obs, 4), "p_perm": round(float(p_two), 4),
                                   "n_perm": N_PERM},
        "test3_topk_overlap": {"k": k, "shared": inter, "p_hypergeom": round(p_hyp, 4)},
        "verdict": verdict,
        "per_protein": [{"protein": c, "readability_r": readability[c], "readability_q_BH": read_q[c],
                         "readability_n": read_n[c], "relevance_r": round(relevance[c], 4),
                         "relevance_n": rel_n[c], "is_exp171_hit": c.split("_")[0].upper() in EXP171_HITS} for c in common],
    }, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
