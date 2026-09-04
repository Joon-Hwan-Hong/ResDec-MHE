"""Does polygenic Alzheimer risk reach the resilience residual in ROSMAP?

THE COMPANION TO THE APOE ARM, and it covers what APOE cannot. PsychAD measured both (EXP-344): an
AD polygenic score reached the residual at +0.0671 (p 0.0726, n 717) and APOE e4 dosage at +0.0383
(p 0.2921, n 758), with both reaching about +0.20 against the clinical dementia rating itself. The
polygenic arm was the one closer to detection there, so replicating it is not redundant with the
APOE arm in `apoe_resilience_arm.py`.

THE SCORE IS BELLENGUEZ'S OWN, and it contains no APOE variant. PGS002280, `GRS83_AD`, from
Bellenguez et al., Nat Genet 2022 (PMID 35379992, doi 10.1038/s41588-022-01024-z), 83 variants, taken
from the PGS Catalog with positions harmonised to GRCh37. Its largest weight is the TREM2 R47H
variant at chr6:41129252 (0.8336) and its four chromosome-19 entries sit at 1.05, 1.85, 50.45 and
54.77 Mb, all far from the APOE region at 44.4 to 46.5 Mb. So this arm and the APOE arm measure
different halves of inherited risk rather than the same half twice.

WHY THE WHOLE GENOME SEQUENCING AND NOT THE ARRAY. The raw Affymetrix array types 8 of the 83
variants by rsID and none by GRCh37 position, so scoring from it would silently drop 90 percent of
the score. The imputed dosages cover them but are 37 GB of gzip with no index. The joint WGS is
bgzipped and tabix-indexed, so 83 targeted region queries read kilobytes, and `extract_genotypes.py`
already established that shape: one call per chromosome driven by a regions file, never one call per
variant.

ORIENTATION IS HARMONISED HERE, unlike in `extract_genotypes.py`, and the difference is not an
inconsistency. There the estimand is a Wald ratio, whose numerator and denominator flip together, so
the coding allele does not matter. A polygenic score is a weighted SUM, so counting the wrong allele
flips that variant's contribution. Every variant is therefore matched on both alleles, dosage is
taken against the score's own effect allele, and a variant whose alleles do not match the record is
DROPPED rather than guessed. Strand-ambiguous variants, whose two alleles are complements, are
dropped unless the record's own pair matches without complementing.

MISSINGNESS IS CARRIED, not filled. A donor's score is the mean weighted dosage over the variants
that donor actually has, times the number of variants, so a donor called at fewer sites is not
scored lower for that reason alone. The count of called variants is reported per donor and a donor
below a floor is dropped.

RUN: .venv/bin/python -u scripts/connection/modalities/ad_polygenic_resilience_arm.py
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
sys.path.insert(0, str(ROOT))

from scripts.connection.modalities.apoe_resilience_arm import arm, partial  # noqa: E402
from scripts.connection.modalities.serum_heldout_corrected import AXES, SEED  # noqa: E402
from src.data.cohorts.rosmap_genotype_crosswalk import crosswalk, read_vcf_samples  # noqa: E402
from src.data.residualization import (  # noqa: E402
    apply_residual, binarize_axes, fit_pathology_residual, missingness_indicators,
)

META = ROOT / "data/metadata_ROSMAP/metadata.csv"
CACHE = ROOT / "outputs/canonical/cogn_residual/copath_all/cache"
SCORE = Path("/host/milan/tank/Joon/__datasets/reference/PGS_catalog/PGS002280_hmPOS_GRCh37.txt.gz")
WGS = Path("/host/milan/tank/Joon/__datasets/ROSMAP/genotype/wgs_ampad_joint_b37")
STEM = "NIA_JG_1898_samples_GRM_WGS_b37_JointAnalysis01_2017-12-08_{c}.recalibrated_variants.vcf.gz"
TABIX = "/host/milan/tank/Joon/__external_programs/samtools/tabix"
DOSAGES = ROOT / "outputs/canonical/ad_prs_dosages.npz"
OUT = ROOT / "outputs/canonical/ad_polygenic_resilience_arm.json"
COMPLEMENT = {"A": "T", "T": "A", "C": "G", "G": "C"}
MIN_CALLED = 0.80


def read_score() -> pd.DataFrame:
    rows, hdr = [], None
    with gzip.open(SCORE, "rt") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            if hdr is None:
                hdr = line.rstrip("\n").split("\t")
                continue
            rows.append(line.rstrip("\n").split("\t"))
    s = pd.DataFrame(rows, columns=hdr)
    s["chrom"] = s["hm_chr"].astype(str)
    s["pos"] = pd.to_numeric(s["hm_pos"], errors="coerce").astype("Int64")
    s["weight"] = pd.to_numeric(s["effect_weight"], errors="coerce")
    if s["pos"].isna().any() or s["weight"].isna().any():
        raise RuntimeError("the scoring file carries a variant with no GRCh37 position or no "
                           "weight; refusing to score a partial panel silently.")
    return s[["hm_rsID", "chrom", "pos", "effect_allele", "other_allele", "weight"]]


def gt_alt_dose(field: str) -> float:
    g = field.split(":", 1)[0].replace("|", "/")
    if "." in g:
        return np.nan
    try:
        return float(sum(1 for x in g.split("/") if int(x) > 0))
    except ValueError:
        return np.nan


def orient(eff: str, oth: str, ref: str, alt: str) -> float | None:
    """+1 if the effect allele is ALT, -1 if it is REF, None if the pair does not match.

    A variant whose two alleles are complements of each other cannot be told from its own strand
    flip, so it is accepted only when the record's alleles match without complementing.
    """
    direct = ({eff, oth} == {ref, alt})
    flipped = ({COMPLEMENT.get(eff, "?"), COMPLEMENT.get(oth, "?")} == {ref, alt})
    ambiguous = COMPLEMENT.get(eff) == oth
    if direct:
        return 1.0 if eff == alt else -1.0
    if flipped and not ambiguous:
        return 1.0 if COMPLEMENT.get(eff) == alt else -1.0
    return None


def extract(s: pd.DataFrame) -> tuple[np.ndarray, list[str], pd.DataFrame]:
    """Effect-allele dosages, donors by variants, one tabix call per chromosome."""
    samples = read_vcf_samples(WGS / STEM.format(c="22"))
    dose = np.full((len(samples), len(s)), np.nan)
    audit = []
    for chrom, part in s.groupby("chrom"):
        vcf = WGS / STEM.format(c=chrom)
        if not vcf.is_file():
            for j in part.index:
                audit.append({"rsid": s.at[j, "hm_rsID"], "why": "no VCF for this chromosome"})
            continue
        with tempfile.NamedTemporaryFile("w", suffix=".regions", delete=False) as fh:
            for p in part["pos"]:
                fh.write(f"{chrom}\t{int(p)}\t{int(p)}\n")
            regions = fh.name
        try:
            out = subprocess.run([TABIX, "-R", regions, str(vcf)], capture_output=True,
                                 text=True, check=True).stdout
        finally:
            os.unlink(regions)
        by_pos: dict[int, list[list[str]]] = {}
        for line in out.splitlines():
            f = line.split("\t")
            by_pos.setdefault(int(f[1]), []).append(f)
        for j in part.index:
            pos = int(s.at[j, "pos"])
            eff, oth = s.at[j, "effect_allele"], s.at[j, "other_allele"]
            recs = by_pos.get(pos, [])
            chosen, sign = None, None
            for f in recs:
                if "," in f[4]:
                    continue                       # multi-allelic; no unambiguous ALT dosage
                g = orient(eff, oth, f[3], f[4])
                if g is not None:
                    chosen, sign = f, g
                    break
            if chosen is None:
                audit.append({"rsid": s.at[j, "hm_rsID"], "chrom": chrom, "pos": pos,
                              "records_at_this_position": len(recs),
                              "why": "no record whose alleles match the score's pair"
                                     if recs else "position absent from the VCF"})
                continue
            d = np.array([gt_alt_dose(x) for x in chosen[9:]])
            dose[:, j] = d if sign > 0 else 2.0 - d
            audit.append({"rsid": s.at[j, "hm_rsID"], "chrom": chrom, "pos": pos,
                          "why": "used", "effect_allele_is": "ALT" if sign > 0 else "REF",
                          "called_fraction": round(float(np.isfinite(d).mean()), 4)})
        print(f"  chr{chrom}: {len(part)} variants requested, "
              f"{sum(1 for a in audit if a.get('chrom') == chrom and a['why'] == 'used')} used",
              flush=True)
    return dose, samples, pd.DataFrame(audit)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh-dosages", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(SEED)

    s = read_score()
    print(f"scoring panel: {len(s)} variants, weights {s['weight'].min():.4f} to "
          f"{s['weight'].max():.4f}")

    if DOSAGES.is_file() and not args.refresh_dosages:
        z = np.load(DOSAGES, allow_pickle=True)
        dose = z["dose"]
        samples = [str(v) for v in z["samples"]]
        audit = pd.DataFrame(json.loads(str(z["audit"])))
        print(f"  dosages read from {DOSAGES.name}")
    else:
        dose, samples, audit = extract(s)
        DOSAGES.parent.mkdir(parents=True, exist_ok=True)
        np.savez(DOSAGES, dose=dose, samples=np.array(samples, dtype=object),
                 rsid=s["hm_rsID"].to_numpy(dtype=object),
                 audit=json.dumps(audit.to_dict("records")))
    used = audit["why"].eq("used").to_numpy() if len(audit) else np.zeros(0, bool)
    print(f"  variants usable: {int(used.sum())} of {len(s)}")
    print(f"  VCF samples: {len(samples)}")

    keep_v = np.isfinite(dose).any(0)
    w = s["weight"].to_numpy(float)[keep_v]
    D = dose[:, keep_v]
    called = np.isfinite(D).mean(1)
    # A donor's score is the MEAN weighted dosage over the variants that donor carries a call for,
    # scaled back to the full panel, so a donor called at fewer sites is not scored lower for that.
    num = np.nansum(np.where(np.isfinite(D), D * w, 0.0), axis=1)
    den = np.nansum(np.where(np.isfinite(D), np.abs(w), 0.0), axis=1)
    raw = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan) * np.abs(w).sum()

    cw = crosswalk(samples, "wholeGenomeSeq")
    ok = cw["resolved"].to_numpy() & (called >= MIN_CALLED) & np.isfinite(raw)
    print(f"  donors resolved by the crosswalk: {int(cw['resolved'].sum())}")
    print(f"  and called at >= {MIN_CALLED:.0%} of the usable panel: {int(ok.sum())}")
    prs_by_donor: dict[str, float] = {}
    for i in np.flatnonzero(ok):
        prs_by_donor.setdefault(str(cw.at[i, "individualID"]), float(raw[i]))

    md = pd.read_csv(META, low_memory=False).drop_duplicates("ROSMAP_IndividualID")
    md["ROSMAP_IndividualID"] = md["ROSMAP_IndividualID"].astype(str)
    md = md.set_index("ROSMAP_IndividualID")
    coh = {str(v) for v in np.load(CACHE / "residual_target_fold0.npz",
                                   allow_pickle=True)["subject_ids"]}
    cog = pd.to_numeric(md["cogn_global"], errors="coerce")
    gp = pd.to_numeric(md["gpath"], errors="coerce")
    eligible = sorted(set(prs_by_donor) & set(cog[cog.notna()].index) & set(gp[gp.notna()].index))
    print(f"  with the deployed criterion, cogn AND gpath: {len(eligible)}")
    print(f"  of those, inside the 516 model cohort:       {len(set(eligible) & coh)}")
    if len(eligible) < 200:
        raise RuntimeError(f"only {len(eligible)} donors carry both a score and the residual's "
                           f"inputs; the arm is specified against PsychAD's 717 and this is not a "
                           f"comparable replication.")

    df = md.loc[eligible].reset_index()
    d2, names = missingness_indicators(
        binarize_axes(df, ["dlbdx", "hspath_typ"], missing="nan"),
        AXES + ["dlbdx_bin", "hspath_typ_bin"], fill=0.0, return_names=True)
    design = AXES + ["dlbdx_bin", "hspath_typ_bin"] + names
    fit = fit_pathology_residual(d2, target="cogn_global", axes=design)
    tmap = dict(zip(d2["ROSMAP_IndividualID"].astype(str),
                    apply_residual(d2, target="cogn_global", fit=fit)))

    x = np.array([prs_by_donor[i] for i in eligible])
    y_res = np.array([tmap[i] for i in eligible])
    y_cog = cog.loc[eligible].to_numpy(float)
    y_gp = gp.loc[eligible].to_numpy(float)
    Z = np.column_stack([pd.to_numeric(md.loc[eligible, "age_death"], errors="coerce"),
                         pd.to_numeric(md.loc[eligible, "msex"], errors="coerce")])

    results = {}
    for tag, keep in (("all_eligible", np.ones(len(eligible), bool)),
                      ("model_cohort_516", np.array([i in coh for i in eligible]))):
        if keep.sum() < 50:
            continue
        block = {"n_donors": int(keep.sum()),
                 "score_mean": round(float(x[keep].mean()), 4),
                 "score_sd": round(float(x[keep].std()), 4)}
        block["primary_prs_vs_residual"] = arm(x[keep], y_res[keep], rng,
                                               "AD polygenic score against the residual")
        block["positive_control_prs_vs_cognition"] = arm(
            x[keep], y_cog[keep], rng, "AD polygenic score against cogn_global itself")
        block["positive_control_prs_vs_pathology"] = arm(
            x[keep], y_gp[keep], rng, "AD polygenic score against global AD pathology")
        block["prs_vs_residual_adjusted"] = partial(
            x[keep], y_res[keep], Z[keep], rng,
            "AD polygenic score against the residual, age and sex removed")
        results[tag] = block
        for k, v in block.items():
            if isinstance(v, dict):
                print(f"  [{tag}] {v['what']:56s} n {v['n']:4d}  rho {v['spearman']:+.4f}  "
                      f"p {v['p_permutation']:.4f}  detects {v['detectable_r_80pct']:.4f}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "question": "Whether polygenic Alzheimer risk, excluding APOE, reaches the resilience "
                    "residual in ROSMAP, replicating PsychAD's EXP-344 polygenic arm.",
        "score": {"pgs_id": "PGS002280", "name": "GRS83_AD", "n_variants": int(len(s)),
                  "publication": "Bellenguez C et al., Nat Genet 2022",
                  "pmid": 35379992, "doi": "10.1038/s41588-022-01024-z",
                  "build_used": "GRCh37, from the PGS Catalog harmonised positions",
                  "carries_no_apoe_variant": "its four chromosome-19 entries sit at 1.05, 1.85, "
                                             "50.45 and 54.77 Mb, outside the APOE region at 44.4 "
                                             "to 46.5 Mb, so this is the non-APOE half of "
                                             "inherited risk and apoe_resilience_arm.py is the "
                                             "other"},
        "genotype_source": {"file": "wgs_ampad_joint_b37, bgzipped and tabix-indexed",
                            "why_not_the_array": "the raw Affymetrix array types 8 of the 83 by "
                                                 "rsID and 0 by GRCh37 position",
                            "orientation": "harmonised on both alleles against the score's effect "
                                           "allele; strand-ambiguous pairs accepted only on an "
                                           "exact allele match; unmatched variants dropped",
                            "variants_used": int(used.sum()),
                            "min_called_fraction_per_donor": MIN_CALLED},
        "psychad_comparators": {"ad_polygenic_score_vs_residual": 0.0671, "n": 717,
                                "against_the_clinical_rating_itself": 0.20},
        "variant_audit": audit.to_dict("records"),
        "arms": results,
        "elapsed_min": round((time.time() - t0) / 60, 2),
    }, indent=1) + "\n")
    print(f"\n[WROTE] {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
