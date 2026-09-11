"""Build the per-fold ante-mortem signature over EVERY blood platform, not just the metabolome.

WHAT THIS EXISTS TO FIX. Every attempt to put ante-mortem data inside the model has used one
platform, the serum metabolome, which 253 of the 516 model-cohort donors carry. The cohort carries
four more ante-mortem assays, and once they are counted 346 of the 516 carry at least one blood
measurement. Offering the model only the metabolome therefore treated 93 donors who DO have blood as
if they had none, and never offered four platforms at all. This producer emits
one block per donor per fold carrying every platform's components side by side, with a separate
missingness bit for each, so the model can be given whatever a donor actually has.

THE FIT IS PER FOLD AND TRAINING-ONLY, PER PLATFORM. Every constant that touches a donor's numbers
is estimated on that fold's TRAINING donors who carry that platform, and nothing else:

  * the below-detection half-minimum and the detection-rate and variance QC (`prepared`, imported
    from the fusion producer rather than retyped),
  * the feature standardisation the PCA is fitted on,
  * the principal components themselves,
  * the per-component standardisation applied afterwards.

Held-out donors are projected through constants they did not help estimate. A donor who lacks a
platform is absent from every one of that platform's fits, so a metabolome-only donor contributes
nothing whatsoever to the lipidome's components.

HOW AN ABSENT PLATFORM IS STORED, AND WHY IT IS NOT ZERO. `serum_signature_per_fold.npz` writes a
donor with no draw as ZEROS beside a `has_serum` bit. Zero is the training mean of a standardised
component, so a consumer that ignores the bit does not crash, does not warn, and silently imputes
every one of those donors at the cohort centre. The project already had to defend against exactly
that downstream, in `build_serum_fused_base.serum_block`, which converts the stored zeros back to
NaN before use.

This file stores an absent platform's components as **NaN**. NaN is not a value the standardised
components can legitimately take, so a consumer that ignores the missingness bits gets NaN in its
forward pass and fails loudly on the first batch instead of training on a fabricated average donor.
The missingness bits stay in the block as well, so a consumer that DOES gate on them never has to
inspect the payload to learn what is present. `signature_columns` and `model_ready` give the two
correct ways to consume it, and `tests/unit/scripts/test_build_multiassay_signature.py` fails on the
zero-filled alternative.

THE BIT IS A MISSINGNESS BIT: 1.0 means the donor does NOT carry that platform. A donor with no
ante-mortem assay at all has NaN in every component slot and 1.0 in every bit.

THE BLOCK LAYOUT is [platform 0 components] .. [platform P-1 components] [bit 0] .. [bit P-1], so its
width is sum(k per platform) + one bit per platform. `component_slices` and `bit_index` in the npz
name the columns, so no consumer recomputes the offsets.

THE MONOCYTE BATCH RESTRICTION is a real choice, exposed rather than buried, and settled by
measurement. The deployed monocyte arm keeps only the 76 bp HiSeq batch, because sequencing batch is
confounded with model-cohort membership and that arm trains inside the cohort and scores outside it.
This producer splits INSIDE the cohort, where that confound does not arise, so `--monocyte-batches
all` exists and the restriction was not inherited on trust. `batch_restriction_diagnostic` projects
the five excluded cohort donors through the kept donors' own components and reports where they land.
They sit at a root-mean-square component of 2.9 to 3.6 against the kept training donors' median of
0.80 to 0.87 and 95th percentile of 1.39 to 1.60, all five above that percentile in all five folds,
and clustered within 0.3 of one another rather than scattered. Five donors landing together, far out,
is a shared axis and not five independent outliers, so lifting the restriction would not add
coverage, it would write a sequencing coordinate into those donors' rows. They are carried as an
absent platform with the bit set, which is what the bit is for. Two of them carry no other assay, and
that is the whole distance between the union here and the cohort's assay-level ante-mortem count.

RUN: .venv/bin/python -u scripts/connection/modalities/build_multiassay_signature.py --k 8
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
sys.path.insert(0, str(ROOT))

from scripts.connection.modalities.blood_assay_fusion import (  # noqa: E402
    load_monocyte, prepared,
)
from scripts.connection.discovery.common import load_srm  # noqa: E402
from scripts.connection.modalities.serum_heldout_corrected import load  # noqa: E402
from src.data.splits import load_splits  # noqa: E402

SPLITS = ROOT / "outputs/splits.json"
OUT = ROOT / "outputs/canonical/multiassay_signature_per_fold.npz"
REPORT = ROOT / "outputs/canonical/multiassay_signature_per_fold.json"

# The order here is the column order of the emitted block and must not be reordered casually: a
# consumer that stored `component_slices` from one run and the block from another would read the
# wrong platform. `metabolon` is first so its slice reproduces `serum_signature_per_fold.npz`.
PLATFORMS: tuple[str, ...] = ("metabolon", "baker", "leiden", "somascan", "monocyte")
PLATFORM_DESCRIPTION = {
    "metabolon": "serum metabolome, Metabolon peak areas",
    "baker": "serum lipidome, Baker Institute",
    "leiden": "serum oxylipins, Leiden",
    "somascan": "plasma proteome, SomaScan 7k, already log10",
    "monocyte": "monocyte transcriptome, log2 TPM",
    "srm": "brain SRM targeted proteomic panel, post-mortem tissue, already log-scale",
}
# Whether a value at or below zero means below the assay's detection floor. It does for an
# abundance; the SRM panel is already centred on a log scale, where half its cells are negative and
# its median is zero.
PLATFORM_FLOORS_NONPOSITIVE = {
    "metabolon": True, "baker": True, "leiden": True, "somascan": True, "monocyte": True,
    "srm": False,
}
SERUM_SIGNATURE = ROOT / "outputs/canonical/serum_signature_per_fold.npz"


def load_platform(name: str, monocyte_batches: str = "deployed"):
    """The (frame, features, log) contract for one platform, delegating to the deployed loaders.

    Nothing is reimplemented here. `serum_heldout_corrected.load` owns the four serum and plasma
    assays and `blood_assay_fusion.load_monocyte` owns the transcriptome, so a change to a deployed
    arm's parsing reaches this producer instead of the two copies drifting apart.
    """
    if name == "srm":
        frame, proteins = load_srm()
        return frame, proteins, False
    if name == "monocyte":
        if monocyte_batches == "deployed":
            return load_monocyte()
        if monocyte_batches == "all":
            return load_monocyte(batches=None)
        raise ValueError(f"unknown monocyte batch setting {monocyte_batches!r}")
    return load(name)


def platform_components(
    frame: pd.DataFrame, feat: list[str], dolog: bool,
    train_ids: list[str], val_ids: list[str], k: int, name: str = "",
) -> dict:
    """Fit one platform's k components on `train_ids` alone and project both sides through them.

    EVERY constant is a function of `train_ids` only. `val_ids` reaches `prepared` so the held-out
    donors can be transformed by the training half-minimums and masked by the training QC, and it
    reaches nothing that is estimated. The test
    `test_the_training_rows_do_not_move_when_the_held_out_donors_change` pins that by swapping the
    held-out block for a wildly different one and asserting the training rows are unchanged.

    The returned rows are float32 and are standardised by the mean and standard deviation of the
    TRAINING projections, gathered by donor id. Gathering them positionally is the defect the serum
    producer records in its own comments: rows come back in donor-id order, which has nothing to do
    with the split, so slicing the first `len(train_ids)` of them mixes the two sides.
    """
    if k < 1:
        raise ValueError(f"{name or 'platform'}: k must be at least 1, got {k}")
    missing = [d for d in list(train_ids) + list(val_ids) if d not in frame.index]
    if missing:
        raise KeyError(
            f"{name or 'platform'}: {len(missing)} donor(s) are not in this platform's frame, "
            f"first {missing[:3]}. Filter the fold to the donors carrying the platform before "
            f"calling this; a donor without the assay must never enter its fits.")
    if len(train_ids) <= k:
        raise RuntimeError(
            f"{name or 'platform'}: {len(train_ids)} training donors carry it against k={k}; a "
            f"signature wider than the donors fitting it is not estimable.")

    train_block, val_block, feature_mask = prepared(
        frame, feat, dolog, list(train_ids), list(val_ids),
        PLATFORM_FLOORS_NONPOSITIVE.get(name, True))
    if train_block.shape[1] < k:
        raise RuntimeError(
            f"{name or 'platform'}: {train_block.shape[1]} features survive the training QC "
            f"against k={k}; fewer components than features is required.")

    mu, sd = train_block.mean(0), train_block.std(0)
    sd = np.where(sd == 0, 1.0, sd)
    pca = PCA(n_components=k, random_state=0).fit((train_block - mu) / sd)

    rows: dict[str, np.ndarray] = {}
    for ids, block in ((list(train_ids), train_block), (list(val_ids), val_block)):
        if not ids:
            continue
        projected = pca.transform((block - mu) / sd)
        for donor, row in zip(ids, projected):
            rows[donor] = np.asarray(row, dtype=np.float32)

    # The per-component scale, taken from the TRAINING projections only, in the same float32 the
    # block is stored in so the emitted values are the ones the constants were computed from.
    train_rows = np.stack([rows[d] for d in train_ids])
    c_mu = train_rows.mean(0)
    c_sd = train_rows.std(0)
    c_sd = np.where(c_sd == 0, np.float32(1.0), c_sd).astype(np.float32)
    for donor in rows:
        rows[donor] = ((rows[donor] - c_mu) / c_sd).astype(np.float32)

    return {
        "rows": rows,
        "n_train": len(train_ids),
        "n_val": len(val_ids),
        "n_features_raw": len(feat),
        "n_features_after_training_qc": int(feature_mask.sum()),
        "variance_explained": [round(float(v), 4) for v in pca.explained_variance_ratio_],
        "cumulative_variance_explained": round(float(pca.explained_variance_ratio_.sum()), 4),
    }


def batch_restriction_diagnostic(frame: pd.DataFrame, feat: list[str], dolog: bool,
                                 splits: dict, kept: set[str], k: int) -> dict:
    """What components the donors a platform restriction excludes WOULD have received.

    The restricted artifact fits its components on the kept donors, so the question a reader needs
    answered is not whether the excluded donors exist but what value they would carry if admitted.
    They are projected through the kept donors' own components here, which are already scaled to the
    kept TRAINING donors, so a donor's root-mean-square component is directly in their units.

    THE COMPARISON IS A DONOR AGAINST A DISTRIBUTION, never a max against a max. Five excluded
    donors and a hundred kept ones do not have comparable maxima: the larger sample reaches further
    for no reason but its size, so a max-to-max reading is biased toward finding the excluded donors
    unremarkable. Each excluded donor's value is reported beside the kept donors' median, 95th
    percentile and maximum, and the count above that 95th percentile is the summary.

    A donor landing inside the kept spread would make the restriction pure coverage loss and worth
    lifting. One landing outside it would receive a technical coordinate rather than a measurement,
    and is better carried as an absent platform with its bit set.
    """
    cohort = {d for f in splits["folds"] for d in list(f["train"]) + list(f["val"])}
    have = set(frame.index.astype(str))
    excluded = sorted((have - kept) & cohort)
    per_fold = []
    for f, fold in enumerate(splits["folds"]):
        train = [d for d in fold["train"] if d in kept]
        out_ids = [d for d in list(fold["train"]) + list(fold["val"]) if d in excluded]
        if not out_ids or len(train) <= k:
            continue
        rows = platform_components(frame, feat, dolog, train, out_ids, k)["rows"]

        def rms(donor: str) -> float:
            return float(np.sqrt(np.mean(np.square(rows[donor], dtype=np.float64))))

        kept_rms = np.array([rms(d) for d in train])
        out_rms = np.array([rms(d) for d in out_ids])
        p95 = float(np.percentile(kept_rms, 95))
        per_fold.append({
            "fold": f,
            "n_excluded_in_this_fold": len(out_ids),
            "excluded_donor_rms": [round(float(v), 2) for v in sorted(out_rms, reverse=True)],
            "kept_training_rms_median": round(float(np.median(kept_rms)), 2),
            "kept_training_rms_p95": round(p95, 2),
            "kept_training_rms_max": round(float(kept_rms.max()), 2),
            "n_kept_training": len(train),
            "n_excluded_above_the_kept_p95": int((out_rms > p95).sum()),
        })
    return {
        "n_excluded_donors_inside_the_cohort": len(excluded),
        "n_excluded_donors_on_disk": len(have - kept),
        "statistic": "root-mean-square standardised component per donor, in standard deviations of "
                     "the kept training donors' own projections",
        "per_fold": per_fold,
        "what_it_decides": "an excluded donor inside the kept donors' spread makes the restriction "
                           "pure coverage loss and worth lifting; one outside it would receive a "
                           "technical coordinate rather than a measurement and is better carried "
                           "as an absent platform with its bit set",
    }


def signature_columns(platforms: tuple[str, ...], k_by_platform: dict[str, int]) -> dict:
    """Where every platform's components and missingness bit sit in the block.

    Returned rather than recomputed at each call site, and written into the npz, so a consumer never
    derives a column offset from a k it assumed.
    """
    slices, start = {}, 0
    for name in platforms:
        slices[name] = (start, start + k_by_platform[name])
        start += k_by_platform[name]
    bits = {name: start + i for i, name in enumerate(platforms)}
    return {"component_slices": slices, "bit_index": bits, "width": start + len(platforms)}


def assemble_fold(
    donors: list[str], platforms: tuple[str, ...], k_by_platform: dict[str, int],
    per_platform_rows: dict[str, dict[str, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    """One fold's block and its per-platform presence mask.

    An absent platform's components are NaN and its missingness bit is 1.0. A present platform's bit
    is 0.0. A donor carrying nothing has NaN across every component slot and 1.0 across every bit,
    which is a row a mask-blind consumer cannot mistake for a donor sitting at the cohort centre.
    """
    layout = signature_columns(platforms, k_by_platform)
    block = np.full((len(donors), layout["width"]), np.nan, dtype=np.float32)
    has = np.zeros((len(donors), len(platforms)), dtype=bool)

    for p, name in enumerate(platforms):
        lo, hi = layout["component_slices"][name]
        rows = per_platform_rows.get(name, {})
        bit = layout["bit_index"][name]
        for i, donor in enumerate(donors):
            row = rows.get(donor)
            if row is None:
                block[i, bit] = 1.0
                continue
            if row.shape != (hi - lo,):
                raise ValueError(f"{name}: donor {donor} carries {row.shape} components against "
                                 f"the declared k={hi - lo}")
            block[i, lo:hi] = row
            block[i, bit] = 0.0
            has[i, p] = True
    return block, has


def model_ready(block: np.ndarray, platforms: tuple[str, ...],
                k_by_platform: dict[str, int], fill: float = 0.0) -> np.ndarray:
    """The block with absent components replaced by `fill`, for a consumer that wants a dense array.

    This is the ONLY sanctioned way to get a dense block out of this artifact, and it is a function
    with a name rather than a default in the file, so choosing to impute is a call someone made
    rather than a property of the payload they did not read. The missingness bits are untouched and
    still say which rows were filled.
    """
    layout = signature_columns(platforms, k_by_platform)
    out = np.array(block, dtype=np.float32, copy=True)
    comp_hi = layout["component_slices"][platforms[-1]][1]
    slot = out[..., :comp_hi]
    slot[~np.isfinite(slot)] = np.float32(fill)
    out[..., :comp_hi] = slot
    if not np.isfinite(out).all():
        raise ValueError("the missingness bits are not finite; they are written as 0.0 or 1.0 and "
                         "a NaN there means the block was not produced by this file")
    return out


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--k", type=int, default=8,
                    help="components per platform, the serum signature's deployed width")
    ap.add_argument("--k-override", action="append", default=[], metavar="PLATFORM=K",
                    help="a different component count for one platform, repeatable")
    ap.add_argument("--monocyte-batches", choices=("deployed", "all"), default="deployed",
                    help="'deployed' keeps the 76 bp HiSeq batch the monocyte arm restricts to; "
                         "'all' keeps every sequencing batch")
    ap.add_argument("--platforms", nargs="+", default=list(PLATFORMS),
                    choices=sorted(PLATFORM_DESCRIPTION),
                    help="which platforms make up the block. The default is the five ante-mortem "
                         "blood assays; naming a different set builds a block over those, which is "
                         "how a panel the seams have never been offered is put through the same "
                         "per-fold training-only fit as the blood ones.")
    ap.add_argument("--splits", type=Path, default=SPLITS)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--report", type=Path, default=REPORT)
    return ap


def resolve_k(args: argparse.Namespace, platforms: tuple[str, ...]) -> dict[str, int]:
    k_by = {name: args.k for name in platforms}
    for spec in args.k_override:
        if "=" not in spec:
            raise ValueError(f"--k-override wants PLATFORM=K, got {spec!r}")
        name, value = spec.split("=", 1)
        if name not in k_by:
            raise ValueError(f"--k-override names {name!r}, which is not one of {platforms}")
        k_by[name] = int(value)
    return k_by


def main() -> None:
    args = build_parser().parse_args()
    platforms = tuple(args.platforms)
    k_by = resolve_k(args, platforms)

    splits = load_splits(str(args.splits))
    donors = sorted({s for f in splits["folds"] for s in list(f["train"]) + list(f["val"])})
    pos = {d: i for i, d in enumerate(donors)}
    n_folds = len(splits["folds"])

    frames, have = {}, {}
    for name in platforms:
        frame, feat, dolog = load_platform(name, args.monocyte_batches)
        frames[name] = (frame, feat, dolog)
        have[name] = set(frame.index.astype(str))
        print(f"{name:10s} {len(have[name]):5d} donors on disk, "
              f"{len(have[name] & set(donors)):4d} inside the model cohort, "
              f"{len(feat):6d} raw features", flush=True)

    union = {d for name in platforms for d in have[name]} & set(donors)
    print(f"\nunion: {len(union)} of {len(donors)} donors carry at least one of "
          f"{', '.join(platforms)}", flush=True)

    # What the other monocyte batch setting would have bought, measured rather than asserted, so the
    # coverage cost of the deployed restriction is on the record beside the artifact it produced.
    diagnostic = None
    if "monocyte" in platforms:
        other = "all" if args.monocyte_batches == "deployed" else "deployed"
        other_frame, other_feat, other_log = load_platform("monocyte", other)
        other_mono = set(other_frame.index.astype(str))
        other_union = ({d for name in platforms if name != "monocyte" for d in have[name]}
                       | other_mono) & set(donors)
    if "monocyte" in platforms and args.monocyte_batches == "deployed":
        diagnostic = batch_restriction_diagnostic(
            other_frame, other_feat, other_log, splits, have["monocyte"], k_by["monocyte"])
        diagnostic["donors_the_restriction_costs_the_union"] = len(other_union) - len(union)
        print(f"\nmonocyte batch restriction: "
              f"{diagnostic['n_excluded_donors_inside_the_cohort']} cohort donors excluded, "
              f"{diagnostic['donors_the_restriction_costs_the_union']} of them carrying no other "
              f"assay", flush=True)
        for r in diagnostic["per_fold"]:
            print(f"  fold {r['fold']}: excluded donors sit at "
                  f"{r['excluded_donor_rms']} standard deviations against the kept training "
                  f"donors' median {r['kept_training_rms_median']:.2f}, 95th percentile "
                  f"{r['kept_training_rms_p95']:.2f}, max {r['kept_training_rms_max']:.2f} over "
                  f"{r['n_kept_training']} donors; "
                  f"{r['n_excluded_above_the_kept_p95']} above that 95th percentile", flush=True)

    width = signature_columns(platforms, k_by)["width"]
    sig = np.full((n_folds, len(donors), width), np.nan, dtype=np.float32)
    has = np.zeros((n_folds, len(donors), len(platforms)), dtype=bool)

    report = {
        "what": "per-fold ante-mortem signature over every blood platform the cohort carries",
        "platforms": {n: PLATFORM_DESCRIPTION[n] for n in platforms},
        "k_per_platform": k_by,
        "block_layout": "[each platform's components in order] then [one missingness bit per "
                        "platform, in the same order]; width = sum(k) + one bit per platform",
        "absent_platform_is_stored_as":
            "NaN, never zero. Zero is the training mean of a standardised component, so a "
            "zero-filled donor is indistinguishable from a donor sitting at the cohort centre and a "
            "consumer that ignores the bits imputes silently. NaN cannot be mistaken for a value.",
        "missingness_bit_convention": "1.0 means the donor does NOT carry that platform",
        "why_per_fold": "the components, the QC, the below-detection half-minimums and both "
                        "standardisations are functions of the donors they are fitted on, so one "
                        "fit over everybody would put the held-out fold inside the representation "
                        "the encoder is trained toward",
        "platforms_selected": list(platforms),
        "monocyte_batches": args.monocyte_batches if "monocyte" in platforms else None,
        "coverage": {
            "model_cohort_donors": len(donors),
            "per_platform_inside_the_cohort": {n: len(have[n] & set(donors)) for n in platforms},
            "per_platform_on_disk": {n: len(have[n]) for n in platforms},
            "union_inside_the_cohort": len(union),
            "donors_with_no_antemortem_assay": len(donors) - len(union),
            "union_under_the_other_monocyte_setting": (
                {other: len(other_union)} if "monocyte" in platforms else None),
        },
        "monocyte_batch_restriction": diagnostic,
        "folds": [],
    }

    for f, fold in enumerate(splits["folds"]):
        fold_row = {"fold": f, "per_platform": {}}
        per_platform_rows = {}
        for name in platforms:
            train_ids = [d for d in fold["train"] if d in have[name]]
            val_ids = [d for d in fold["val"] if d in have[name]]
            out = platform_components(*frames[name], train_ids, val_ids, k_by[name], name=name)
            per_platform_rows[name] = out["rows"]
            fold_row["per_platform"][name] = {
                key: out[key] for key in
                ("n_train", "n_val", "n_features_raw", "n_features_after_training_qc",
                 "variance_explained", "cumulative_variance_explained")}

        block, fold_has = assemble_fold(donors, platforms, k_by, per_platform_rows)
        sig[f], has[f] = block, fold_has

        fold_row["union"] = {
            "train": int(sum(any(d in have[n] for n in platforms) for d in fold["train"])),
            "val": int(sum(any(d in have[n] for n in platforms) for d in fold["val"])),
            "total": int(fold_has.any(1).sum()),
        }
        fold_row["donors_by_number_of_platforms"] = {
            int(c): int((fold_has.sum(1) == c).sum()) for c in range(len(platforms) + 1)}
        report["folds"].append(fold_row)

        print(f"\nfold {f}: {fold_row['union']['train']} train / {fold_row['union']['val']} val "
              f"donors carry at least one assay ({fold_row['union']['total']} in total)", flush=True)
        for name in platforms:
            r = fold_row["per_platform"][name]
            print(f"  {name:10s} {r['n_train']:4d} train / {r['n_val']:4d} val | "
                  f"{r['n_features_after_training_qc']:6d} of {r['n_features_raw']:6d} features "
                  f"survive the training QC | {r['cumulative_variance_explained']:.1%} of the "
                  f"panel's variance in {k_by[name]} components", flush=True)

    # --- invariants, checked here so a bad artifact is never written ---
    if not (has == has[0]).all():
        raise RuntimeError("platform presence differs between folds; presence is a property of the "
                           "donor and the assay, not of the split")
    layout = signature_columns(platforms, k_by)
    if sig.shape[2] != sum(k_by.values()) + len(platforms):
        raise RuntimeError(f"block width {sig.shape[2]} against sum(k) + one bit per platform "
                           f"{sum(k_by.values()) + len(platforms)}")
    for p, name in enumerate(platforms):
        lo, hi = layout["component_slices"][name]
        present = np.isfinite(sig[:, :, lo:hi]).all(2)
        if not (present == has[:, :, p]).all():
            raise RuntimeError(f"{name}: the finite components and the presence mask disagree")
        bits = sig[:, :, layout["bit_index"][name]]
        if not np.array_equal(bits, (~has[:, :, p]).astype(np.float32)):
            raise RuntimeError(f"{name}: the missingness bit does not complement the presence mask")
    if int(has[0].any(1).sum()) != len(union):
        raise RuntimeError(f"union coverage {int(has[0].any(1).sum())} against the measured "
                           f"{len(union)} donors carrying at least one assay")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.out,
        signature=sig,
        has_platform=has,
        has_any=has.any(2),
        subject_ids=np.array(donors, dtype=object),
        platforms=np.array(list(platforms), dtype=object),
        k_per_platform=np.array([k_by[n] for n in platforms], dtype=np.int64),
        component_slices=np.array([layout["component_slices"][n] for n in platforms],
                                  dtype=np.int64),
        bit_index=np.array([layout["bit_index"][n] for n in platforms], dtype=np.int64),
        absent_is_nan=np.array(True),
    )

    # --- does the metabolome slice reproduce the deployed serum signature? ---
    # Same donors, same order, same QC, same PCA, same per-component standardisation, so where the
    # k match this is pure code motion and the two are compared for equality rather than closeness.
    if "metabolon" in platforms and SERUM_SIGNATURE.exists() and k_by["metabolon"] == 8:
        old = np.load(SERUM_SIGNATURE, allow_pickle=True)
        if list(old["subject_ids"]) == donors and int(old["k"]) == k_by["metabolon"]:
            lo, hi = layout["component_slices"]["metabolon"]
            mine = sig[:, :, lo:hi]
            theirs = old["signature"]
            m = old["has_serum"]
            same_mask = bool((m == has[:, :, platforms.index("metabolon")]).all())
            d = np.abs(mine[m] - theirs[m])
            report["metabolome_slice_vs_deployed_serum_signature"] = {
                "same_donor_mask": same_mask,
                "n_compared": int(m.sum()),
                "max_abs_difference": float(d.max()) if d.size else None,
                "identical": bool(d.size and d.max() == 0.0),
                "what_it_checks": "this producer refits the metabolome the deployed serum producer "
                                  "already emitted, so with k=8 the two must agree exactly or one "
                                  "of them changed a constant",
            }
            print(f"\nmetabolome slice vs the deployed serum signature: mask agrees {same_mask}, "
                  f"max abs difference {d.max() if d.size else float('nan'):.3e} over "
                  f"{int(m.sum())} donor-folds", flush=True)

    if "monocyte" in platforms:
        report["coverage"]["what_the_other_monocyte_setting_would_give"] = (
            f"{len(other_union)} donors in the union under --monocyte-batches {other}, against "
            f"{len(union)} here")
    args.report.write_text(json.dumps(report, indent=1) + "\n")
    print(f"\n[WROTE] {args.out}  signature {sig.shape}  has_platform {has.shape}")
    print(f"[WROTE] {args.report}")


if __name__ == "__main__":
    main()
