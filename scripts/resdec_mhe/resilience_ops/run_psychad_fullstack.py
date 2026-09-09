"""Score the DEPLOYED encoder, not just its tabular base, on 762 PsychAD donors.

WHAT WAS MISSING. `run_psychad_transport.py` answers a base-only question: it transports the ROSMAP
tabular base to PsychAD and never loads an encoder checkpoint, so the deep model the manuscript is
about has never been run on this cohort. The deployed full-stack number rests on SEA-AD's 77 donors.
This runs the encoder over PsychAD's 762 and adds each fold's own base, which is the same composite
the deployed arm reports.

NOTHING IS MIRRORED. `SeaadFullstackInputs` and `fullstack_transport_region` are imported from the
deployed full-stack driver, and `build_inputs` / `psychad_frame` from the PsychAD base transport, so
the batch assembly, the bracket seam, the FiLM age stats, the fold ensemble and the pooled sigma are
the objects those two already use. The dataclass is named for SEA-AD and is cohort-agnostic in
content: per-donor pseudobulk, a present-cell-type mask, per-donor cell tensors, sex, age and one
pathology scalar. Only a loader that fills it from PsychAD's own files is new.

THE PATHOLOGY SLOT IS WHERE THE COHORTS GENUINELY DIFFER, AND IT IS CONDITIONED ON, NOT REPAIRED.
SEA-AD supplies a quantitative IHC composite built to sit on the RADC `gpath` scale. PsychAD supplies
Braak stage and CERAD score, semiquantitative staging on their own scales, and those two axes are
exactly what its own residual target was built by residualising CDR against. So this runs BOTH arms
of a sensitivity the SEA-AD design already carries: `zeros`, which puts no pathology into the model
at all and invents nothing, and `composite`, which z-averages Braak and CERAD and location-scale
matches that onto ROSMAP `gpath` (mean 0.7613, sd 0.6319). The pair is the result; neither alone is.

AGE IS CENSORED IN PSYCHAD AND THAT IS THE COHORT'S OWN REPORTING. `ageDeath` is the string "90+"
for donors over 90, read here as 90. ROSMAP's `age_death` is uncensored and reaches 107, so the FiLM
age input is compressed at the top for PsychAD. Stated once, beside the result.

RUN: .venv/bin/python -u scripts/resdec_mhe/resilience_ops/run_psychad_fullstack.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_ROOT))

from scripts.resdec_mhe.resilience_ops.run_fullstack_transport import (  # noqa: E402
    DEFAULT_CANONICAL_CONFIG, DEFAULT_CKPT_ROOT, DEFAULT_MODEL_DEFAULT_CONFIG,
    DEFAULT_ROSMAP_METADATA, DEFAULT_ROSMAP_PRECOMPUTED, DEFAULT_SPLITS,
    SeaadFullstackInputs, fullstack_transport_region,
)
from scripts.resdec_mhe.resilience_ops.run_psychad_transport import (  # noqa: E402
    N_CT, PSYCHAD_PB, psychad_frame,
)
from src.data.splits import load_splits  # noqa: E402

CELL_TENSORS = _ROOT / "outputs/replication/psychad/cell_tensors"
BASE_DIR = _ROOT / "outputs/replication/psychad/efficacy_transport/base"
OUT_DIR = _ROOT / "outputs/replication/psychad/efficacy_transport/full"
REPORT = _ROOT / "outputs/canonical/psychad_fullstack.json"
# ROSMAP gpath's own location and scale, the target of the Braak+CERAD match.
ROSMAP_GPATH_MEAN, ROSMAP_GPATH_SD = 0.7613, 0.6319
# The two pathology arms the SEA-AD design already runs as a pair.
MODES = ("composite", "zeros")


def psychad_age(raw) -> np.ndarray:
    """`ageDeath` as a float, reading PsychAD's censored '90+' as 90."""
    out = []
    for v in raw:
        s = str(v).strip()
        out.append(90.0 if s.startswith("90+") else float(s) if s not in ("", "nan") else np.nan)
    return np.asarray(out, dtype=float)


def gpath_mirror_from_staging(braak: np.ndarray, cerad: np.ndarray) -> np.ndarray:
    """Braak and CERAD z-averaged, then location-scale matched onto ROSMAP `gpath`.

    These are the two axes PsychAD's own residual target residualises CDR against, so the composite
    is the cohort's own pathology design rather than a construction invented for this transport. The
    match moves it onto the scale the model's pathology encoder was fitted on; it does not claim the
    two cohorts measure the same quantity.
    """
    z = np.stack([(x - np.nanmean(x)) / np.nanstd(x) for x in (braak, cerad)])
    comp = np.nanmean(z, axis=0)
    return comp * ROSMAP_GPATH_SD + ROSMAP_GPATH_MEAN


def load_psychad_inputs(donor_ids: list[str]) -> SeaadFullstackInputs:
    """Fill the full-stack input bundle from PsychAD's own files, in `donor_ids` order."""
    z = np.load(PSYCHAD_PB, allow_pickle=True)
    pos = {str(s): i for i, s in enumerate(z["subject_ids"])}
    missing = [d for d in donor_ids if d not in pos]
    if missing:
        raise KeyError(f"{len(missing)} scored donors have no PsychAD pseudobulk row, "
                       f"e.g. {missing[:3]}")
    rows = [pos[d] for d in donor_ids]
    pb = np.asarray(z["pseudobulk"])[rows]
    ct_mask = np.asarray(z["cell_type_mask"], dtype=bool)[rows]
    if pb.shape[1] != N_CT:
        raise ValueError(f"PsychAD pseudobulk has {pb.shape[1]} cell types, expected {N_CT}")

    # PsychAD's panel does not carry 355 of the model's 4,785 genes, the same 355 in every
    # donor and every cell type it has cells for, and they arrive as NaN. The encoder consumes
    # the full panel and has never seen a NaN: ROSMAP writes an all-zero finite row for a cell
    # type a donor lacks, so zero is this model's own encoding of "nothing there". They are
    # zero-filled on that basis and the count is carried into the artifact. Note the two halves
    # of the composite handle it differently and deliberately: the tabular base DROPS these
    # columns from its top-k selection, while the encoder reads them as zero.
    # A gene counts as unmeasured when it is NaN in every donor-and-cell-type row that donor
    # actually HAS. Reducing over all rows instead would find nothing, because the rows for an
    # absent cell type are zero-filled rather than NaN.
    present_rows = np.isnan(pb)[ct_mask]          # [n_present_rows, n_genes]
    unmeasured = present_rows.all(axis=0)
    n_unmeasured = int(unmeasured.sum())
    scattered = int(present_rows.sum() - n_unmeasured * present_rows.shape[0])
    if scattered:
        raise RuntimeError(
            f"{scattered} NaN values sit outside the {n_unmeasured} wholly-unmeasured genes, so "
            f"the missingness is not gene-aligned and zero-filling it would assert values this "
            f"cohort did not measure per donor")
    pb = np.nan_to_num(pb, nan=0.0)
    if not np.isfinite(pb).all():
        raise RuntimeError("PsychAD pseudobulk still holds non-finite values after zero-filling "
                           "the unmeasured genes; the missingness is not gene-aligned")

    cell_data, cell_offsets = [], []
    for d in donor_ids:
        p = CELL_TENSORS / f"{d}.pt"
        if not p.exists():
            raise FileNotFoundError(
                f"missing PsychAD cell tensor for scored donor {d!r}: {p}. The cell-tensor "
                f"build must cover every scored donor")
        t = torch.load(p, map_location="cpu", weights_only=False)
        cd = np.asarray(t["cell_data"], dtype=np.float32)
        if not np.isfinite(cd).all():
            raise RuntimeError(f"donor {d} has non-finite cell_data; the encoder cannot read it")
        cell_data.append(cd)
        cell_offsets.append(np.asarray(t["cell_offsets"], dtype=np.int64))

    meta = psychad_frame().reindex(donor_ids)
    # A reindex against a donor the frame lacks yields a NaN row, and `str(nan).startswith("m")` is
    # False, so an unknown sex would silently become Female with the missingness bit UNSET. The
    # covariates are asserted rather than coerced.
    for col in ("sex", "ageDeath", "braak_n", "cerad_n"):
        missing = [d for d, v in zip(donor_ids, meta[col].isna()) if v]
        if missing:
            raise RuntimeError(
                f"{len(missing)} scored donor(s) have no {col!r} in the PsychAD metadata, e.g. "
                f"{missing[:3]}. Filling it would assert a covariate this cohort did not record.")
    lowered = meta["sex"].astype(str).str.lower()
    known = lowered.str.startswith("m") | lowered.str.startswith("f")
    if not bool(known.all()):
        raise RuntimeError(f"unrecognised sex value(s): {sorted(set(lowered[~known]))[:5]}")
    sex = np.where(lowered.str.startswith("m"), 1.0, 0.0)
    age = psychad_age(meta["ageDeath"].to_numpy())
    gpath = gpath_mirror_from_staging(meta["braak_n"].to_numpy(float),
                                      meta["cerad_n"].to_numpy(float))
    print(f"panel: {pb.shape[2] - n_unmeasured} of {pb.shape[2]} genes measured in PsychAD; "
          f"{n_unmeasured} zero-filled, {scattered} scattered NaN", flush=True)
    return SeaadFullstackInputs(
        donor_ids=list(donor_ids), pseudobulk=pb.astype(np.float64),
        cell_type_mask=ct_mask, cell_data=cell_data, cell_offsets=cell_offsets,
        sex=sex, age=age, gpath_mirror=gpath,
    )


def score(npz_path: Path, donor_ids: list[str]) -> dict:
    """Spearman and Pearson of the fold-ensemble composite against PsychAD's residual.

    Both arrays come from the ensemble the driver just wrote, so the target cannot drift from the
    prediction it is scored against; the donor order is asserted rather than assumed.
    """
    from scipy import stats
    e = np.load(npz_path, allow_pickle=True)
    got = [str(s) for s in e["val_subject_ids"]]
    if got != list(donor_ids):
        raise RuntimeError(f"{npz_path} donor order differs from the scored set "
                           f"({len(got)} vs {len(donor_ids)})")
    pred = np.asarray(e["y_tabpfn"], dtype=float).ravel()
    y = np.asarray(e["y_true"], dtype=float).ravel()
    ok = np.isfinite(pred) & np.isfinite(y)
    return {"n_scored": int(ok.sum()),
            "spearman": round(float(stats.spearmanr(pred[ok], y[ok]).statistic), 4),
            "pearson": round(float(stats.pearsonr(pred[ok], y[ok]).statistic), 4)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", choices=list(MODES), default=list(MODES))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--donor-chunk", type=int, default=40,
                    help="Donors per encoder chunk. PsychAD's 762 donors carry about 46 GB of "
                         "cell_data, well past a single card, and the NPT head still runs once "
                         "over the whole cohort so the prediction is unchanged.")
    ap.add_argument("--base-dir", type=Path, default=BASE_DIR)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--report", type=Path, default=REPORT)
    args = ap.parse_args()
    t0 = time.time()

    fold0 = np.load(args.base_dir / "raw/tabpfn_outer_fold0.npz", allow_pickle=True)
    donor_ids = [str(s) for s in fold0["val_subject_ids"]]
    print(f"{len(donor_ids)} scored PsychAD donors, from the fold-0 base", flush=True)

    inputs = load_psychad_inputs(donor_ids)
    print(f"inputs: pseudobulk {inputs.pseudobulk.shape}, "
          f"{sum(c.shape[0] for c in inputs.cell_data):,} nuclei, "
          f"sex {int(inputs.sex.sum())} male, age {np.nanmin(inputs.age):.0f}-"
          f"{np.nanmax(inputs.age):.0f}", flush=True)

    splits = load_splits(str(DEFAULT_SPLITS))
    arms = {}
    for mode in args.modes:
        print(f"\n=== pathology_mode {mode} ===", flush=True)
        res = fullstack_transport_region(
            region="DFC", bracket="raw", pathology_mode=mode, metadata_mode="faithful",
            inputs=inputs, base_dir=args.base_dir, splits=splits,
            rosmap_precomputed_dir=DEFAULT_ROSMAP_PRECOMPUTED,
            rosmap_metadata_csv=DEFAULT_ROSMAP_METADATA,
            ckpt_root=DEFAULT_CKPT_ROOT,
            canonical_config_path=DEFAULT_CANONICAL_CONFIG,
            default_config_path=DEFAULT_MODEL_DEFAULT_CONFIG,
            out_dir=args.out_dir, device=args.device, n_folds=5,
            donor_chunk=args.donor_chunk,
        )
        arms[mode] = {"driver_result": {k: v for k, v in res.items()
                                        if isinstance(v, (int, float, str, bool))},
                      **score(Path(res["out_path"]), donor_ids)}
        print(f"  Spearman {arms[mode]['spearman']:+.4f}  Pearson {arms[mode]['pearson']:+.4f} "
              f"on {arms[mode]['n_scored']} donors", flush=True)

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps({
        "what": "the DEPLOYED encoder plus its per-fold base, scored on PsychAD donors, against "
                "the SEA-AD full-stack number that rests on 77",
        "n_donors": len(donor_ids),
        "pathology_is_the_cohort_difference": "SEA-AD supplies a quantitative IHC composite on the "
                                              "RADC gpath scale; PsychAD supplies Braak and CERAD. "
                                              "Both arms are run: 'zeros' invents nothing, "
                                              "'composite' z-averages the two staging axes and "
                                              "location-scale matches them onto ROSMAP gpath.",
        "age_is_censored": "PsychAD reports 'ageDeath' as '90+' above 90 and it is read as 90; "
                           "ROSMAP's age_death is uncensored and reaches 107, so the FiLM age input "
                           "is compressed at the top for PsychAD",
        "orientation": "PsychAD's residual is negated upstream so higher means more resilient, "
                       "matching ROSMAP; a positive correlation means agreement",
        "npt_head_context": "the head attends across donors, so its context is part of the "
                            "estimand; each arm's n_donors_in_context is in its driver_result, and "
                            "SEA-AD's comparator was produced with 77 donors in context against "
                            "these 762",
        "arms": arms,
        "elapsed_min": round((time.time() - t0) / 60, 2),
    }, indent=1) + "\n")
    print(f"\n[WROTE] {args.report.relative_to(_ROOT)}")


if __name__ == "__main__":
    main()
