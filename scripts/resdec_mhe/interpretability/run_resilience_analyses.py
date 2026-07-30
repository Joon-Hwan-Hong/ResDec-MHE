"""Orchestrator: run resilient-vs-vulnerable analyses on canonical artefacts.

Subcommands (each writes a JSON to ``--out-dir``, which defaults to
outputs/canonical/interpretability/ on the ROSMAP cohort):

    latent_class            — Gaussian mixture on per-subject residuals
                              (BIC + AIC; tests whether resilience is
                               continuous vs discrete).

    wasserstein             — per cell type, per gene Wasserstein-1 distance
                              between resilient and vulnerable Captum-attribution
                              distributions. Flags cell types with the largest
                              distributional shift.

    stability               — stability selection over Captum attributions
                              (resampling subjects + per-gene rank-biserial)
                              with optional threshold-path sweep.

    cmi                     — conditional mutual information of per-cell-type
                              expression (raw pseudobulk) or cell-type-mean
                              Captum attribution with the model's composite
                              prediction, given pathology covariates.

Inputs (ROSMAP defaults; overridable via CLI):
  --canonical-dir   outputs/canonical/p5_canonical_seed42
  --captum-npz      outputs/canonical/interpretability/captum_ig/composite_attributions.npz
  --residual-csv    outputs/canonical/interpretability/residual_per_subject.csv
  --metadata-csv    data/metadata_ROSMAP/metadata.csv
  --out-dir         outputs/canonical/interpretability/

Cohorts
-------
``--cohort rosmap`` (default) is the deployed path for every subcommand. Its
``cmi`` conditions on the three pathology columns ROSMAP measures (``gpath``,
``amylsqrt``, ``tangsqrt``).

``--cohort seaad`` requires ``--region`` and applies to ``cmi`` only, swapping
the input SOURCES for that region's SEA-AD substrate: the region's pseudobulk
``.pt`` directory, the ``prediction`` column of the pinned per-region residual
CSV (the same composite quantity the ROSMAP path assembles from the per-fold
prediction npzs), and the ONE pathology construct SEA-AD carries (the
harmonized neuropath gpath-mirror composite). The conditioning vector is
therefore 1-dimensional against ROSMAP's 3. That is a property of what the two
cohorts measure rather than a defect: the estimator conditions on the vector
each cohort HAS, and the dimension is recorded in the output so a reader can
weigh it. The other three subcommands have their SEA-AD path in
``run_distributional_resilience.py --cohort seaad``.

Note on attribution-as-proxy: these analyses operate on Captum attributions
(what the MODEL says is important) rather than on raw pseudobulk. This is
an interpretation of the model's internal signal, not a model-free DE test.
The DE module (de_resilience.py) handles raw-pseudobulk DE separately when
the orchestrator pulls counts from precomputed_dataset.pt.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_WORKTREE_ROOT = Path(__file__).resolve().parents[3]
if str(_WORKTREE_ROOT) not in sys.path:
    sys.path.insert(0, str(_WORKTREE_ROOT))

from src.analysis.conditional_mi import conditional_mi_per_celltype
from src.analysis.pseudobulk_io import load_pseudobulk_matrix
from src.analysis.resilience_distributional import (
    latent_class_on_residuals,
    stability_selection,
    wasserstein_per_celltype,
)
from src.analysis.whole_model.batch_provider import seaad_region_roster
from src.analysis.whole_model.inputs import (
    INPUT_SHUFFLE_NONE,
    SEAAD_REGIONS,
    stamp_provenance,
)
from src.data.cohorts.seaad import SeaadCohort


logger = logging.getLogger(__name__)

# ROSMAP input / output defaults, resolved in :func:`_resolve_cohort_paths` rather
# than as argparse defaults so the cohort branch can supply its own without losing
# the ability to tell an explicit flag from an untouched default.
_ROSMAP_CANONICAL_DIR = "outputs/canonical/p5_canonical_seed42"
_ROSMAP_CAPTUM_NPZ = (
    "outputs/canonical/interpretability/captum_ig/composite_attributions.npz"
)
_ROSMAP_RESIDUAL_CSV = "outputs/canonical/interpretability/residual_per_subject.csv"
_ROSMAP_METADATA_CSV = "data/metadata_ROSMAP/metadata.csv"
_ROSMAP_OUT_DIR = "outputs/canonical/interpretability"
_ROSMAP_PRECOMPUTED_DIR = "data/precomputed"
_ROSMAP_Z_COLS = ("gpath", "amylsqrt", "tangsqrt")

# SEA-AD substrate. The residual CSV is the PINNED per-region collapse of the
# composite predictions (columns ``subject_id, target, prediction, residual``); its
# ``prediction`` column is the same composite quantity the ROSMAP path assembles
# from the per-fold ``val_predictions_best.npz``.
_SEAAD_COHORT_CONFIG = "configs/cohorts/seaad.yaml"
_SEAAD_RESIDUAL_ROOT = "outputs/replication/seaad/whole_model/composite_predictions"
_SEAAD_PSEUDOBULK_ROOT = "outputs/replication/seaad/pseudobulk"
_SEAAD_INTERP_ROOT = "outputs/replication/seaad/interpretability"
# The single pathology construct SEA-AD carries: the harmonized neuropath
# gpath-mirror composite. amylsqrt / tangsqrt have no SEA-AD analog on the ROSMAP
# silver-stain-count scale and are NOT padded with zeros, which would enter the
# residualizer as data.
_SEAAD_Z_COLS = ("neuropath_gpath_mirror",)

_SEAAD_CONDITIONING_NOTE = (
    "SEA-AD conditions on 1 pathology construct (the harmonized neuropath "
    "gpath-mirror composite) against ROSMAP's 3 (gpath, amylsqrt, tangsqrt). "
    "The conditioning vector is the one each cohort measures, so the two "
    "conditional MIs residualize against different-dimension covariate spaces."
)

# The seaad cmi path aligns every input on the region ROSTER, which is not the row
# order of the SEA-AD attribution NPZ (sorted by donor id), and no consumer reads a
# SEA-AD attribution-source CMI.
_SEAAD_SOURCES = ("raw",)

_ESTIMAND_CMI = "ksg_conditional_mi_given_pathology"

# Subcommands whose SEA-AD path lives here. The other three are seamed in
# ``run_distributional_resilience.py``, against the same per-region substrate.
_SEAAD_SUBCOMMANDS = ("cmi",)


def _load_residuals(csv_path: Path) -> pd.DataFrame:
    """Load residual_per_subject.csv with subject_id + residual columns."""
    if not csv_path.exists():
        raise FileNotFoundError(f"residual CSV missing: {csv_path}")
    df = pd.read_csv(csv_path)
    id_col = "ROSMAP_IndividualID" if "ROSMAP_IndividualID" in df.columns else df.columns[0]
    df = df.rename(columns={id_col: "subject_id"})
    if "residual" not in df.columns:
        raise ValueError(f"residual column missing in {csv_path}; columns: {df.columns.tolist()}")
    return df[["subject_id", "residual"]]


def _load_captum(npz_path: Path) -> dict:
    """Load captum_ig/composite_attributions.npz, return dict of arrays."""
    if not npz_path.exists():
        raise FileNotFoundError(f"captum npz missing: {npz_path}")
    d = np.load(npz_path, allow_pickle=True)
    return {k: d[k] for k in d.files}


def _resilient_split(residuals: np.ndarray, fraction: float = 0.25) -> np.ndarray:
    """Top fraction = resilient (True), bottom fraction = vulnerable (False).

    Subjects in the middle are dropped via NaN sentinel.
    """
    finite = np.isfinite(residuals)
    q_lo, q_hi = np.quantile(residuals[finite], [fraction, 1 - fraction])
    is_res = np.full(residuals.shape, False, dtype=bool)
    drop = np.full(residuals.shape, False, dtype=bool)
    is_res[residuals >= q_hi] = True
    drop_mask = (residuals < q_hi) & (residuals > q_lo)
    drop[drop_mask] = True
    # Combine: keep top + bottom only.
    keep = ~drop & finite
    return is_res, keep


# ----------------------------- subcommands -------------------------------


def cmd_latent_class(args):
    """Fit Gaussian mixtures on residuals; pick K by BIC."""
    df = _load_residuals(Path(args.residual_csv))
    residuals = df["residual"].to_numpy(dtype=np.float64)
    out = latent_class_on_residuals(
        residuals, k_max=int(args.k_max), n_init=int(args.n_init), seed=int(args.seed),
    )
    out_path = Path(args.out_dir) / "latent_class_on_residuals.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    logger.info(
        "wrote %s — best_k=%d, BIC[k=%d]=%.2f, is_unimodal=%s",
        out_path, out["best_k"], out["best_k"],
        out["bic_per_k"][out["best_k"] - 1], out["is_unimodal"],
    )


def cmd_wasserstein(args):
    """Per-CT, per-gene Wasserstein distance between resilient/vulnerable Captum attrs."""
    captum = _load_captum(Path(args.captum_npz))
    attrs = np.asarray(captum["attributions"], dtype=np.float64)  # (n_subj, n_ct, n_gene)
    n_subj, n_ct, n_gene = attrs.shape
    subj_ids = [str(s) for s in captum["subject_ids"]]
    res_df = _load_residuals(Path(args.residual_csv))
    res_map = dict(zip(res_df["subject_id"].astype(str), res_df["residual"].astype(float)))
    residuals = np.array([res_map.get(s, np.nan) for s in subj_ids], dtype=np.float64)

    is_res_full, keep_mask = _resilient_split(residuals, fraction=float(args.fraction))
    is_res = is_res_full[keep_mask]
    attrs_kept = attrs[keep_mask]
    logger.info(
        "wasserstein: %d resilient + %d vulnerable kept (dropped middle %d)",
        int(is_res.sum()), int((~is_res).sum()),
        int((~keep_mask).sum()),
    )

    # Axis-aligned cell-type names from CELL_TYPE_ORDER (NOT the
    # attribution-ranked list, which isn't index-aligned). This matches the
    # CT index convention used by the pseudobulk loader and the model.
    from src.data.constants import CELL_TYPE_ORDER
    ct_names = list(CELL_TYPE_ORDER[:n_ct])
    gene_names = None
    gene_names_path = Path("data/precomputed/gene_names.npy")
    if gene_names_path.exists():
        gene_names = list(np.load(gene_names_path, allow_pickle=True))

    out = wasserstein_per_celltype(attrs_kept, is_res, ct_names, gene_names)
    out_path = Path(args.out_dir) / "wasserstein_per_celltype.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    # Top 5 CT by mean per-gene W-1.
    sorted_ct = sorted(out["per_cell_type"], key=lambda r: -r["wasserstein_per_gene_mean"])
    logger.info("top-5 CT by mean per-gene W-1:")
    for r in sorted_ct[:5]:
        logger.info("  %s: %.5f", r["cell_type"], r["wasserstein_per_gene_mean"])
    logger.info("wrote %s", out_path)


def cmd_stability(args):
    """Stability selection over flattened (CT × gene) Captum attributions."""
    captum = _load_captum(Path(args.captum_npz))
    attrs = np.asarray(captum["attributions"], dtype=np.float64)
    n_subj, n_ct, n_gene = attrs.shape
    subj_ids = [str(s) for s in captum["subject_ids"]]
    res_df = _load_residuals(Path(args.residual_csv))
    res_map = dict(zip(res_df["subject_id"].astype(str), res_df["residual"].astype(float)))
    residuals = np.array([res_map.get(s, np.nan) for s in subj_ids], dtype=np.float64)

    is_res_full, keep_mask = _resilient_split(residuals, fraction=float(args.fraction))
    is_res = is_res_full[keep_mask]
    flat = attrs[keep_mask].reshape(int(keep_mask.sum()), n_ct * n_gene)
    feature_names = [
        f"CT{c}_gene{g}" for c in range(n_ct) for g in range(n_gene)
    ]
    logger.info(
        "stability: %d kept subjects × %d features", flat.shape[0], flat.shape[1],
    )
    out = stability_selection(
        flat, is_res,
        n_bootstrap=int(args.n_bootstrap),
        rb_threshold=float(args.rb_threshold),
        pi_threshold=float(args.pi_threshold),
        seed=int(args.seed),
        gene_names=feature_names,
    )
    # Drop the full selection_probability vector from the JSON to keep it small;
    # write the stable subset + config + probability summary stats only.
    probs = np.asarray(out["selection_probability"])
    summary = {
        "stable_indices": out["stable_indices"],
        "stable_genes": out["stable_genes"],
        "n_stable": len(out["stable_indices"]),
        "selection_probability_summary": {
            "mean": float(probs.mean()),
            "max": float(probs.max()),
            "p99": float(np.percentile(probs, 99)),
        },
        "config": out["config"],
    }
    out_path = Path(args.out_dir) / "stability_selection_attributions.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    logger.info(
        "wrote %s — %d stable (CT,gene) features at pi=%.2f, rb=%.2f",
        out_path, len(out["stable_indices"]), summary["config"]["pi_threshold"],
        summary["config"]["rb_threshold"],
    )


def _rosmap_cmi_out_dir() -> str:
    """Directory the consensus resolves the ROSMAP conditional-MI summary from."""
    from src.analysis.whole_model.method_registry import resolve_method_paths

    return str(Path(resolve_method_paths("rosmap")["cmi"]).parent)


def _resolve_cohort_paths(args) -> None:
    """Fill the input / output paths IN PLACE for ``args.cohort``.

    An explicitly passed flag always wins, on either cohort. Only the untouched
    ``None`` defaults are resolved here, which is what lets one flag override a
    single SEA-AD path without reverting the others to ROSMAP's. Names absent from
    the selected subparser's namespace (``precomputed_dir`` exists on ``cmi`` only)
    are skipped.

    Raises
    ------
    ValueError
        If ``--cohort seaad`` was passed on a subcommand with no SEA-AD path, or
        without ``--region``, or with a region outside the SEA-AD roster. A mistyped
        region would otherwise resolve to a directory that does not exist and fail
        as a bare loader error.
    """
    if args.cohort == "seaad":
        if args.cmd not in _SEAAD_SUBCOMMANDS:
            raise ValueError(
                f"--cohort seaad is available on {', '.join(_SEAAD_SUBCOMMANDS)} "
                f"only; got subcommand {args.cmd!r}. The SEA-AD path for "
                "latent_class / wasserstein / stability is "
                "run_distributional_resilience.py --cohort seaad."
            )
        if args.region is None:
            raise ValueError(
                "--region is required when --cohort=seaad (the SEA-AD region to "
                f"score, one of {', '.join(SEAAD_REGIONS)}); got --region=None."
            )
        if args.region not in SEAAD_REGIONS:
            raise ValueError(
                f"unknown SEA-AD region {args.region!r}; expected one of "
                f"{', '.join(SEAAD_REGIONS)}."
            )
        defaults = {
            "precomputed_dir": f"{_SEAAD_PSEUDOBULK_ROOT}/{args.region}",
            "residual_csv": f"{_SEAAD_RESIDUAL_ROOT}/{args.region}/residual_per_subject.csv",
            # The relpath the consensus builder's ``resolve_method_json_paths``
            # returns for this method, so a region's CMI lands where it is read.
            "out_dir": f"{_SEAAD_INTERP_ROOT}/{args.region}",
            # Unused on the seaad cmi path; resolved so no ROSMAP path leaks in.
            "canonical_dir": None,
            "captum_npz": None,
            "metadata_csv": None,
        }
    else:
        defaults = {
            "precomputed_dir": _ROSMAP_PRECOMPUTED_DIR,
            "residual_csv": _ROSMAP_RESIDUAL_CSV,
            # The conditional-MI output goes where the CONSUMER reads it, derived
            # from the shared registry rather than restated. Writing it to the
            # historical location would leave a fresh run in a directory nothing
            # reads, which is the drift a producer-to-consumer path check exists to
            # catch. The other subcommands keep the historical output root.
            "out_dir": (
                _rosmap_cmi_out_dir() if args.cmd == "cmi" else _ROSMAP_OUT_DIR
            ),
            "canonical_dir": _ROSMAP_CANONICAL_DIR,
            "captum_npz": _ROSMAP_CAPTUM_NPZ,
            "metadata_csv": _ROSMAP_METADATA_CSV,
        }
    for name, value in defaults.items():
        if value is not None and getattr(args, name, value) is None:
            setattr(args, name, value)


def _load_rosmap_cmi_inputs(args) -> tuple[np.ndarray, list[str], np.ndarray, np.ndarray]:
    """Attributions, subject order, composite-prediction Y and 3-column Z for ROSMAP.

    The subject ORDER is the Captum NPZ's, which is also the row order of the
    attribution source.
    """
    captum = _load_captum(Path(args.captum_npz))
    attrs = np.asarray(captum["attributions"], dtype=np.float64)
    subj_ids = [str(s) for s in captum["subject_ids"]]
    # Use composite predictions as Y (from val_predictions_best.npz across folds).
    canon = Path(args.canonical_dir)
    composite_subj = []
    composite_pred = []
    for f in range(5):
        p = canon / f"fold{f}/val_predictions_best.npz"
        if not p.exists():
            continue
        d = np.load(p, allow_pickle=True)
        composite_subj.extend([str(s) for s in d["subject_ids"]])
        composite_pred.extend(np.asarray(d["predictions"], dtype=np.float64).tolist())
    pred_map = dict(zip(composite_subj, composite_pred))
    Y = np.array([pred_map.get(s, np.nan) for s in subj_ids], dtype=np.float64)

    # Pathology covariates from metadata. Column names match the canonical
    # ROSMAP schema: gpath (global pathology), amylsqrt (sqrt-transformed
    # amyloid), tangsqrt (sqrt-transformed tangles).
    md = pd.read_csv(args.metadata_csv)
    md_map = md.set_index("ROSMAP_IndividualID").to_dict("index")
    Z = np.array([
        [md_map.get(s, {}).get(c, np.nan) for c in _ROSMAP_Z_COLS] for s in subj_ids
    ], dtype=np.float64)
    return attrs, subj_ids, Y, Z


def _load_seaad_cmi_inputs(args) -> tuple[None, list[str], np.ndarray, np.ndarray]:
    """Subject order, composite Y and the 1-column Z for one SEA-AD region.

    Row order is the region's full donor roster, which is also the row order every
    other SEA-AD producer aligns pseudobulk on. ``Y`` is the residual CSV's
    ``prediction`` column, the same composite quantity the ROSMAP path assembles
    from the per-fold prediction npzs. ``Z`` is the single pathology construct
    SEA-AD carries, taken from the cohort adapter rather than rebuilt. There is no
    attribution array on this path; the caller's source guard has already refused
    the only source that would read one.

    Raises
    ------
    FileNotFoundError
        If the pinned per-region residual CSV is absent.
    ValueError
        If the CSV lacks the ``prediction`` column, or does not cover every donor
        on the roster. A roster donor with no prediction is a mis-paired input, not
        an unlabelled donor, so it is fatal rather than filled.
    """
    residual_csv = Path(args.residual_csv)
    if not residual_csv.is_file():
        raise FileNotFoundError(
            f"SEA-AD residual CSV {residual_csv} is absent; build it with "
            "scripts/resdec_mhe/whole_model/run_composite_predictions.py then "
            "scripts/resdec_mhe/resilience_ops/build_seaad_residual_csv.py "
            f"--region {args.region}."
        )
    cohort = SeaadCohort.from_config(_SEAAD_COHORT_CONFIG, region=args.region)
    subj_ids = seaad_region_roster(cohort)

    res = pd.read_csv(residual_csv)
    if "prediction" not in res.columns:
        raise ValueError(
            f"{residual_csv} has no 'prediction' column (found "
            f"{list(res.columns)[:10]}); it is the composite Y this probe scores."
        )
    res = res.set_index(res.columns[0])
    missing = [sid for sid in subj_ids if sid not in res.index]
    if missing:
        raise ValueError(
            f"{residual_csv} covers {len(res.index)} donors but is missing "
            f"{len(missing)} of region {args.region}'s {len(subj_ids)} roster donors "
            f"(e.g. {missing[:5]}); the CSV and the roster describe different sets."
        )
    Y = res["prediction"].reindex(subj_ids).to_numpy(dtype=float)

    Z = np.column_stack([
        cohort.pathology(name).reindex(subj_ids).to_numpy(dtype=float)
        for name in _SEAAD_Z_COLS
    ])
    return None, subj_ids, Y, Z


def cmd_cmi(args):
    """Conditional MI per CT given pathology.

    Two input sources:
      --source attribution (default): per-CT mean Captum attribution, 2D.
      --source raw:                    per-CT raw pseudobulk genes, 3D.

    Aggregation controls how the per-gene MI is collapsed to a per-CT scalar
    (irrelevant for attribution-source since the collapse already happened).
    """
    source = str(args.source)
    if args.cohort == "seaad" and source not in _SEAAD_SOURCES:
        raise ValueError(
            f"--source {source!r} is not available on --cohort=seaad (available: "
            f"{', '.join(_SEAAD_SOURCES)}). The SEA-AD attribution NPZ is row-ordered "
            "by donor id rather than by the region roster this path aligns Y and Z "
            "on, and no consumer reads a SEA-AD attribution-source CMI."
        )

    if args.cohort == "seaad":
        attrs, subj_ids, Y, Z = _load_seaad_cmi_inputs(args)
        z_cols = list(_SEAAD_Z_COLS)
    else:
        attrs, subj_ids, Y, Z = _load_rosmap_cmi_inputs(args)
        z_cols = list(_ROSMAP_Z_COLS)

    from src.data.constants import CELL_TYPE_ORDER

    if source == "attribution":
        # Per-CT mean attribution (collapse genes).
        X = attrs.mean(axis=2)  # (n_subj, n_ct) — 2D
        aggregation_used = "mean"  # irrelevant for 2D input but recorded
        suffix = "attribution"
    elif source == "raw":
        # 3D raw pseudobulk (n_subj, n_ct, n_gene), aligned to subj_ids.
        X = load_pseudobulk_matrix(Path(args.precomputed_dir), subj_ids, n_jobs=1)
        aggregation_used = str(args.aggregation)
        suffix = f"raw_{aggregation_used}"
    else:
        raise ValueError(f"Unknown source: {source!r}")

    n_ct_target = X.shape[1]
    ct_names = list(CELL_TYPE_ORDER[:n_ct_target])

    out = conditional_mi_per_celltype(
        X, Y, Z,
        cell_type_names=ct_names,
        seed=int(args.seed),
        n_neighbors=int(args.n_neighbors),
        regressor=str(args.regressor),
        aggregation=aggregation_used,
        n_jobs=int(args.n_jobs),
    )
    out["conditioning_columns"] = z_cols
    out["n_conditioning"] = len(z_cols)
    if args.cohort == "seaad":
        out["conditioning_note"] = _SEAAD_CONDITIONING_NOTE
    stamp_provenance(
        out,
        cohort=args.cohort,
        region=args.region,
        smoke=False,
        estimand=_ESTIMAND_CMI,
        input_shuffle=INPUT_SHUFFLE_NONE,
    )
    out_path = Path(args.out_dir) / f"conditional_mi_per_celltype_{suffix}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    sorted_ct = sorted(
        out["per_cell_type"], key=lambda r: -(r["conditional_mi_given_pathology"] or 0),
    )
    logger.info("top-5 CT by conditional MI (%s):", suffix)
    for r in sorted_ct[:5]:
        logger.info(
            "  %s: cond=%.4f, unc=%.4f (delta=%.4f)",
            r["cell_type"], r["conditional_mi_given_pathology"],
            r["unconditional_mi"], r["delta"],
        )
    logger.info("wrote %s", out_path)


def build_parser() -> argparse.ArgumentParser:
    """The CLI.

    Split out of ``main`` so the cohort-dependent path defaults can be exercised
    through the REAL parser. Every path argument defaults to ``None`` here and is
    resolved by :func:`_resolve_cohort_paths`; a concrete default on any of them
    would silently pin one cohort's path onto the other, and on ``--out-dir`` that
    means a SEA-AD region's CMI written into the canonical ROSMAP tree.
    """
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--cohort", choices=["rosmap", "seaad"], default="rosmap",
        help="Cohort to analyse. 'rosmap' (default) is the deployed path for every "
             "subcommand. 'seaad' (requires --region) applies to cmi only and swaps "
             "the pseudobulk directory, the Y source and the output dir for that "
             "region's SEA-AD substrate, conditioning on the one pathology construct "
             "SEA-AD carries.",
    )
    p.add_argument(
        "--region", default=None,
        help="SEA-AD region (e.g. DFC/MTG/LEC). Required when --cohort=seaad; "
             "ignored for --cohort=rosmap.",
    )
    p.add_argument("--canonical-dir", default=None)
    p.add_argument("--captum-npz", default=None)
    p.add_argument("--residual-csv", default=None)
    p.add_argument("--metadata-csv", default=None)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--seed", type=int, default=42)

    sub = p.add_subparsers(dest="cmd", required=True)

    p_lc = sub.add_parser("latent_class", help="Latent class GMM on residuals")
    p_lc.add_argument("--k-max", type=int, default=5)
    p_lc.add_argument("--n-init", type=int, default=10)
    p_lc.set_defaults(func=cmd_latent_class)

    p_w = sub.add_parser("wasserstein", help="Wasserstein per CT (resilient vs vulnerable)")
    p_w.add_argument("--fraction", type=float, default=0.25,
                     help="Top/bottom fraction of residual distribution (default 0.25 = quartiles)")
    p_w.set_defaults(func=cmd_wasserstein)

    p_s = sub.add_parser("stability", help="Stability selection over Captum attributions")
    p_s.add_argument("--fraction", type=float, default=0.25)
    p_s.add_argument("--n-bootstrap", type=int, default=100)
    p_s.add_argument("--rb-threshold", type=float, default=0.2)
    p_s.add_argument("--pi-threshold", type=float, default=0.8)
    p_s.set_defaults(func=cmd_stability)

    p_c = sub.add_parser("cmi", help="Conditional MI per CT given pathology")
    p_c.add_argument("--n-neighbors", type=int, default=5)
    p_c.add_argument("--regressor", choices=["linear", "rf"], default="linear")
    p_c.add_argument(
        "--source", choices=["attribution", "raw"], default="attribution",
        help="attribution=mean Captum over genes (2D); raw=per-subject pseudobulk (3D)",
    )
    p_c.add_argument(
        "--aggregation", choices=["max", "mean", "vector"], default="max",
        help="Per-gene MI aggregation when --source raw (ignored for attribution)",
    )
    p_c.add_argument(
        "--n-jobs", type=int, default=1,
        help="joblib parallelism over cell types (>1 useful for --source raw)",
    )
    p_c.add_argument(
        "--precomputed-dir", default=None,
        help="Per-subject .pt directory; used only when --source raw",
    )
    p_c.set_defaults(func=cmd_cmi)
    return p


def main():
    args = build_parser().parse_args()
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)s | %(message)s")
    _resolve_cohort_paths(args)
    args.func(args)


if __name__ == "__main__":
    main()
