"""EXP-181. Do the SRM and TMT assays agree about the SAME protein in the SAME donor's DLPFC?

WHY THIS EXISTS, AND WHY IT WAS THE MISSING TEST. EXP-171 found that ante-mortem serum predicts the
level of 10 of 67 brain proteins measured by targeted LC-SRM. Repeating that against the 8,817-protein
TMT discovery proteome returned nothing: the same hits had a mean TMT correlation of +0.0253, below the
proteome-wide mean, and set-level and tail-level tests were null on external KEGG definitions too. Read
naively that is a failed replication.

It is not, and the reason is a question nobody had asked: the two assays are both DLPFC mass
spectrometry, but DO THEY MEASURE THE SAME THING? If a donor's SRM value for a protein does not predict
their own TMT value for that protein, then no downstream replication between the two could succeed, and
the "failure" says nothing about serum at all.

WHAT THIS SCRIPT MEASURES.
  1. Per-protein cross-assay agreement, r(SRM, TMT) over donors carrying BOTH assays.
  2. The attenuation this forces. If serum predicts the SRM measurement at r_srm, and TMT shares only
     r_xa with SRM, then the EXPECTED serum-to-TMT correlation is about r_srm * r_xa. The right question
     is not "did it replicate" but "is the observed TMT value consistent with THAT expectation at its n".

THE JOIN TRAP, WHICH SILENTLY LOSES 22 PERCENT. The TMT matrix column names zero-pad the batch
(`b01.127C`) while the specimen metadata does not (`b1.127C`), so batches 1 to 9 fail to match and 72 of
400 channels vanish WITH NO ERROR. `_norm_batch_channel` normalises both sides, and the script asserts
the joined channel count rather than trusting it.

SCALE. TMT ships LINEAR reporter abundance and needs a log; SRM ships already log-scale and must NOT be
logged again. This is the per-dataset scale check that this project requires and never infers from the
assay family.

NO VARIANCE FILTER IS APPLIED TO TMT. A log-sd threshold carried over from the metabolomics pipeline
drops thousands of proteins that are detected in 100 percent of donors and fail only on variance, which
is reporter-ion ratio compression rather than missingness, and it destroys the signal monotonically.
"""
from __future__ import annotations
import json, os, sys
from pathlib import Path
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np, pandas as pd
from scipy import stats

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
B = Path("/host/milan/tank/Joon/__datasets/ROSMAP")
OUT = ROOT / ".scratchpad/modalities"
SRM_META = {"sample_id", "sample_num", "plate", "plate_row", "plate_col", "plate_well", "subject.id",
            "isControl", "sample.type", "Unnamed: 0", "Replicate.Name", "ID"}


def _norm_batch_channel(s: str) -> str:
    """`b1.127C` and `b01.127C` are the same channel. Without this, 72 of 400 channels vanish."""
    s = str(s)
    if "." in s and s.startswith("b"):
        a, b = s.split(".", 1)
        if a[1:].isdigit():
            return f"b{int(a[1:]):02d}.{b}"
    return s


def load_srm():
    clin = pd.read_csv(B / "metadata/synapse_canonical/ROSMAP_clinical.csv", low_memory=False)
    p2i = {int(p): str(i) for p, i in zip(clin["projid"], clin["individualID"].astype(str))
           if pd.notna(p) and str(i) != "nan"}
    sr = pd.read_csv(B / "brain_proteomics_srm/srm_data_1226.txt", sep="\t", low_memory=False)
    sr = sr[sr["isControl"] != True].copy()          # noqa: E712  process controls, not donors
    sr["ID"] = sr["subject.id"].map(lambda v: p2i.get(int(float(v))) if pd.notna(v) else None)
    sr = sr[sr["ID"].notna()].drop_duplicates("ID").set_index("ID")
    return sr, [c for c in sr.columns if c not in SRM_META]


def load_tmt():
    tf = next((B / "brain_proteomics_tmt").glob("C1.median_polish*8817x400.csv"))
    tm = pd.read_csv(tf, index_col=0, low_memory=False)
    mf = next((B / "brain_proteomics_tmt").glob("*specimen_metadata*batch_correction*.csv"))
    md = pd.read_csv(mf, low_memory=False)
    md["key"] = md["batch.channel"].map(_norm_batch_channel)
    cols = {_norm_batch_channel(c): c for c in tm.columns}
    joined = md[md["key"].isin(cols)]
    assert len(joined) == tm.shape[1], (
        f"batch.channel join lost {tm.shape[1]-len(joined)} of {tm.shape[1]} channels; "
        "this is the zero-padding trap")
    joined = joined[joined["IndividualID"].notna()].drop_duplicates("IndividualID")
    donor2col = {str(r["IndividualID"]): cols[r["key"]] for _, r in joined.iterrows()}
    sym = {}
    for idx in tm.index:                              # rows are keyed SYMBOL|UNIPROT
        sym.setdefault(str(idx).split("|")[0].upper(), []).append(idx)
    return tm, donor2col, sym


def main():
    sr, prot = load_srm()
    tm, donor2col, tsym = load_tmt()
    shared = [d for d in sr.index if d in donor2col]
    print(f"donors carrying BOTH SRM and TMT: {len(shared)}", flush=True)

    rows = []
    for c in prot:
        g = c.split("_")[0].upper()
        if g not in tsym:
            continue
        a = pd.to_numeric(sr.loc[shared, c], errors="coerce").to_numpy(float)   # SRM: already log
        t = tm.loc[tsym[g], [donor2col[d] for d in shared]].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        t = np.log(np.where(t > 0, t, np.nan))                                  # TMT: linear, log it
        t = np.nanmean(t, axis=0)                                               # average isoform rows
        m = np.isfinite(a) & np.isfinite(t)
        if m.sum() < 40:
            continue
        r, p = stats.pearsonr(a[m], t[m])
        rows.append({"protein": g, "n": int(m.sum()), "r_SRM_vs_TMT": round(float(r), 4), "p": float(p)})
    rows.sort(key=lambda x: -x["r_SRM_vs_TMT"])
    rr = np.array([x["r_SRM_vs_TMT"] for x in rows])
    print(f"proteins measurable on BOTH assays: {len(rows)}")
    print(f"  median cross-assay r {np.median(rr):+.4f} | mean {rr.mean():+.4f} | "
          f"above +0.3: {(rr>0.3).mean()*100:.0f}% | above +0.5: {(rr>0.5).mean()*100:.0f}%")
    print(f"\n{'protein':10s} {'n':>4s} {'SRM vs TMT r':>13s}")
    for x in rows[:10]:
        print(f"  {x['protein'][:9]:10s} {x['n']:4d} {x['r_SRM_vs_TMT']:+13.4f}")
    print("  ...")
    for x in rows[-5:]:
        print(f"  {x['protein'][:9]:10s} {x['n']:4d} {x['r_SRM_vs_TMT']:+13.4f}")

    # ---- attenuation check against the EXP-171 hits ----
    ex_path = OUT / "serum_predicts_brain_proteins_sexadj.json"
    scan_path = OUT / "serum_tmt_proteome_v2.json"
    att = None
    if ex_path.exists() and scan_path.exists():
        ex = json.loads(ex_path.read_text())
        assert ex.get("sex_adjusted") is True, f"{ex_path} is not the sex-adjusted variant"
        scan = json.loads(scan_path.read_text())
        by = {}
        for x in scan.get("all_rows", []):
            by.setdefault(str(x["protein"]).split("_")[0].split("-")[0].upper(), []).append(x)
        agree = {x["protein"]: x["r_SRM_vs_TMT"] for x in rows}
        hits = [r["protein"].split("_")[0].upper() for r in ex["rows"] if r["q_BH"] < 0.05]
        print(f"\n=== ATTENUATION CHECK on EXP-171's {len(hits)} hits ===")
        print(f"{'protein':9s} {'r_SRM':>7s} {'x-assay':>8s} {'expected':>9s} {'observed':>9s} {'n':>4s} {'z':>7s}")
        zs, det = [], []
        for g in hits:
            if g not in agree or g not in by:
                continue
            rs = [r["r"] for r in ex["rows"] if r["protein"].split("_")[0].upper() == g][0]
            xa = agree[g]; expd = rs * xa
            obs = float(np.mean([x["r"] for x in by[g]]))
            n = int(np.mean([x["n_ho"] for x in by[g]]))
            z = (obs - expd) / (1 / np.sqrt(max(n - 3, 1)))
            zs.append(z)
            det.append({"protein": g, "r_SRM": rs, "r_crossassay": xa, "expected": round(expd, 4),
                        "observed": round(obs, 4), "n": n, "z": round(float(z), 3)})
            print(f"{g:9s} {rs:+7.4f} {xa:+8.4f} {expd:+9.4f} {obs:+9.4f} {n:4d} {z:+7.2f}")
        zs = np.array(zs)
        t, p = stats.ttest_1samp(zs, 0)
        att = {"n_hits": len(zs), "mean_z": round(float(zs.mean()), 3),
               "t_vs_zero": round(float(t), 3), "p": round(float(p), 4),
               "n_inconsistent": int((np.abs(zs) > 1.96).sum()), "per_hit": det}
        print(f"\n  mean z of (observed - expected): {zs.mean():+.3f}   t {t:+.3f}, p {p:.4f}")
        print(f"  inconsistent with attenuation: {int((np.abs(zs)>1.96).sum())} of {len(zs)}")
        print("  => " + ("CONSISTENT with attenuation; the TMT non-replication is an ASSAY-AGREEMENT effect"
                         if p > 0.05 else "BELOW what attenuation predicts; attenuation alone does not explain it"))

    payload = {"n_donors": len(shared), "n_proteins": len(rows),
               "median_r": round(float(np.median(rr)), 4), "mean_r": round(float(rr.mean()), 4),
               "attenuation_check": att, "rows": rows}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "srm_vs_tmt_agreement.json").write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {OUT/'srm_vs_tmt_agreement.json'}")


if __name__ == "__main__":
    main()
