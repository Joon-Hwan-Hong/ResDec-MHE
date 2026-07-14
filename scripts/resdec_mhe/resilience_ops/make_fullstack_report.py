"""Full-stack transport report + base-vs-full contrast (Analysis 2, Tasks 4.4 + 5.1).

PURE AGGREGATION over already-produced ensemble NPZs (no GPU, no model): it READS the
five full-stack sensitivity ensembles (``run_fullstack_transport.py``) and the base-arm
ensemble (``run_base_transport.py``) and computes, on CPU, the same rank-forward metric
brackets, soft ceilings, and permutation nulls the base-arm report uses. It mirrors
``run_base_transport.build_base_report`` in structure and style: Spearman is PRIMARY,
there is NO pass/fail verdict field, and a missing artifact is recorded as an explicit
null rather than crashing.

Two products:

  * ``build_fullstack_report`` -> ``full/report.json``. Per sensitivity config that
    EXISTS on disk (primary, pathology, metadata, bracket, multiregion): the Task-2.4
    ``report_bracket`` block against ``HOME_R2_FULL``, the soft ceiling on the zero-shot
    R^2, and the permutation-null p-values (Spearman + CV-recalibrated R^2 + zero-shot
    R^2). Plus a ``sensitivities`` block = the Spearman + CV-recal GAP of each
    perturbation vs the primary (pathology composite->zeros, metadata faithful->zeros,
    bracket raw->scale-align, multiregion DFC-only->3-region), and a ``references`` block
    recording that the ceiling fraction + permutation null are arm-shared while the
    negative control + within-SEA-AD ceiling are BASE-ARM ONLY (recorded, not omitted).

  * ``contrast_base_full`` -> ``full/contrast.json``. The paired base(raw) vs
    full(raw/composite/faithful) read on the PRIMARY: per metric the base value, the full
    value, and the delta (full - base); a DATA-DRIVEN categorical read of the design's two
    stated outcomes ("both transport" vs "base transports while full degrades"); and the
    home-edge context (home full-minus-base R^2 = 0.4550 - 0.4189 = +0.036, and whether
    the transport Spearman delta directionally matches that edge). No verdict beyond the
    categorical read + the numbers/CIs.

BUILD-ONLY / CPU: the heavy artifacts are produced upstream (Phase 2 TabPFN, Phase 4
GPU inference); this driver only aggregates them.
"""
from __future__ import annotations

import argparse
import json
import logging
from collections import OrderedDict
from pathlib import Path

import numpy as np

from src.analysis.replication.transport_metrics import (
    HOME_R2_BASE,
    HOME_R2_FULL,
    ceiling,
    report_bracket,
)
from src.analysis.replication.transport_permutation_null import permutation_null

logger = logging.getLogger("make_fullstack_report")

# make_fullstack_report.py lives at scripts/resdec_mhe/resilience_ops/; parents[3] is
# the repo root (mirrors run_base_transport.py:71 / run_fullstack_transport.py:138).
_REPO_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_FULL_DIR = (
    _REPO_ROOT / "outputs" / "replication" / "seaad" / "efficacy_transport" / "full"
)
DEFAULT_BASE_DIR = (
    _REPO_ROOT / "outputs" / "replication" / "seaad" / "efficacy_transport" / "base"
)

# Config -> ensemble.npz relative path (under the full/ tree). This MIRRORS
# run_fullstack_transport.SENSITIVITY_CONFIGS + its output-path construction (the driver
# writes out_dir/<out_bracket>/<pathology_mode>_<metadata_mode>/ensemble.npz, where
# out_bracket = f"{bracket}_multiregion" if multiregion else bracket). It is kept as a
# local constant so this aggregator stays free of the GPU-driver import chain (torch +
# the model modules); test_make_fullstack_report.test_config_relpaths_match_fullstack_driver
# pins it to the driver's SENSITIVITY_CONFIGS so the two cannot silently drift.
CONFIG_ENSEMBLE_RELPATH: "OrderedDict[str, str]" = OrderedDict(
    [
        ("primary", "raw/composite_faithful/ensemble.npz"),
        ("pathology", "raw/zeros_faithful/ensemble.npz"),
        ("metadata", "raw/composite_zeros/ensemble.npz"),
        ("bracket", "scale-align/composite_faithful/ensemble.npz"),
        ("multiregion", "raw_multiregion/composite_faithful/ensemble.npz"),
    ]
)

# Sensitivity axis -> (perturbed config, human description). Each gap is the perturbed
# config's metric MINUS the primary's (how much perturbing that one axis moves the
# transport), matching the design's one-variable-at-a-time sensitivity grid (design v3
# section 2 / decisions-8).
_SENSITIVITY_AXES: "OrderedDict[str, str]" = OrderedDict(
    [
        ("pathology", "composite->zeros"),
        ("metadata", "faithful->zeros"),
        ("bracket", "raw->scale-align"),
        ("multiregion", "DFC-only->3-region"),
    ]
)

# The base-arm ensemble (raw bracket) the contrast pairs the full stack against.
_BASE_RELPATH = "raw/ensemble.npz"


def _json_default(o):
    """JSON encoder shim for numpy scalars/arrays (mirrors run_base_transport)."""
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON-serializable: {type(o)!r}")


def _write_json(report: dict, out_path: Path) -> None:
    """Write ``report`` as pretty JSON (allow_nan so ceiling/gap NaNs survive)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(report, indent=2, allow_nan=True, default=_json_default) + "\n"
    )


def config_ensemble_path(full_dir: Path | str, name: str) -> Path:
    """Resolve the ensemble.npz for full-stack config ``name`` under ``full_dir``."""
    if name not in CONFIG_ENSEMBLE_RELPATH:
        raise KeyError(
            f"unknown full-stack config {name!r}; expected one of "
            f"{list(CONFIG_ENSEMBLE_RELPATH)}"
        )
    return Path(full_dir) / CONFIG_ENSEMBLE_RELPATH[name]


def _perm_block(pn: dict) -> "OrderedDict[str, object]":
    """The permutation-null p-value block (identical shape to build_base_report)."""
    return OrderedDict(
        [
            ("spearman_obs", pn["spearman_obs"]),
            ("spearman_p", pn["spearman_p"]),
            ("cv_recal_r2_obs", pn["cv_recal_r2_obs"]),
            ("cv_recal_r2_p", pn["cv_recal_r2_p"]),
            ("zero_shot_r2_obs", pn["zero_shot_r2_obs"]),
            ("zero_shot_r2_p", pn["zero_shot_r2_p"]),
            ("n_perm", pn["n_perm"]),
        ]
    )


def _config_block(
    path: Path,
    name: str,
    *,
    home_r2: float,
    n_perm: int,
    perm_seed: int,
    n_boot: int,
    boot_seed: int,
) -> "OrderedDict[str, object]":
    """The per-config report block: metrics + soft ceiling + permutation null."""
    ens = np.load(path, allow_pickle=True)
    pred, y = ens["y_tabpfn"], ens["y_true"]

    metrics = report_bracket(pred, y, home_r2=home_r2, n_boot=n_boot, seed=boot_seed)
    soft_ceiling = ceiling(metrics["zero_shot_r2"], home_r2)
    pn = permutation_null(pred, y, n=n_perm, seed=perm_seed)

    bracket, pathology_mode, metadata_mode = _config_axes(name)
    return OrderedDict(
        [
            ("bracket", bracket),
            ("pathology_mode", pathology_mode),
            ("metadata_mode", metadata_mode),
            ("multiregion", name == "multiregion"),
            ("path", str(path)),
            ("metrics", metrics),
            ("ceiling", soft_ceiling),
            ("permutation_null", _perm_block(pn)),
        ]
    )


def _config_axes(name: str) -> tuple[str, str, str]:
    """(bracket, pathology_mode, metadata_mode) for a config, from its relpath.

    Derived from CONFIG_ENSEMBLE_RELPATH (``<out_bracket>/<pathology>_<metadata>/...``)
    so it stays consistent with the path table without importing the GPU driver. The
    ``_multiregion`` suffix on the bracket dir is stripped back to the true bracket.
    """
    out_bracket, variant, _fname = CONFIG_ENSEMBLE_RELPATH[name].split("/")
    bracket = out_bracket[: -len("_multiregion")] if out_bracket.endswith(
        "_multiregion"
    ) else out_bracket
    pathology_mode, metadata_mode = variant.split("_", 1)
    return bracket, pathology_mode, metadata_mode


def _gap(perturbed_metrics, primary_metrics, key: str):
    """Perturbed-minus-primary gap for ``key``, or None when either config is absent.

    A present-but-undefined metric (NaN) propagates as NaN (computed, undefined); a
    MISSING config (metrics is None) yields None (not computed), so the two absences
    stay distinguishable in the json.
    """
    if perturbed_metrics is None or primary_metrics is None:
        return None
    return float(perturbed_metrics[key]) - float(primary_metrics[key])


def _references_block(home_r2: float, n_perm: int) -> "OrderedDict[str, object]":
    """Which references apply to the full stack (arm-shared) vs are BASE-ARM ONLY.

    The negative control + within-SEA-AD ceiling are recorded as base-only (not silently
    omitted) per fidelity invariant 5 / design v3 sections 5.3-5.4.
    """
    return OrderedDict(
        [
            (
                "ceiling_fraction",
                OrderedDict(
                    [
                        ("applies", True),
                        ("scope", "arm-shared"),
                        ("home_r2", home_r2),
                        (
                            "note",
                            "soft ceiling fraction on the zero-shot R2 vs the "
                            "full-stack home CV R2 (0.4550).",
                        ),
                    ]
                ),
            ),
            (
                "permutation_null",
                OrderedDict(
                    [
                        ("applies", True),
                        ("scope", "arm-shared"),
                        ("n_perm", n_perm),
                        (
                            "note",
                            "add-one upper-tail p on Spearman + CV-recalibrated R2 + "
                            "zero-shot R2, permuting SEA-AD cognition vs the fixed "
                            "transported prediction.",
                        ),
                    ]
                ),
            ),
            (
                "negative_control",
                OrderedDict(
                    [
                        ("applies", False),
                        ("scope", "base-only"),
                        (
                            "note",
                            "base-only, not applicable to the full stack: the frozen "
                            "encoder never saw SEA-AD so it cannot leak SEA-AD labels, "
                            "and a shuffled-cognition deep control would need a 5-fold "
                            "GPU retrain (a different model). Recorded, not silently "
                            "omitted (design v3 section 5.3).",
                        ),
                    ]
                ),
            ),
            (
                "within_seaad_ceiling",
                OrderedDict(
                    [
                        ("applies", False),
                        ("scope", "base-only"),
                        (
                            "note",
                            "base-only, not applicable to the full stack: the "
                            "within-SEA-AD predictability ceiling is a base-arm "
                            "reference with no full-stack analog (design v3 section "
                            "5.4). Recorded, not silently omitted.",
                        ),
                    ]
                ),
            ),
        ]
    )


def build_fullstack_report(
    full_dir: Path | str,
    home_r2: float = HOME_R2_FULL,
    n_perm: int = 2000,
    *,
    perm_seed: int = 0,
    n_boot: int = 2000,
    boot_seed: int = 0,
    configs: list[str] | tuple[str, ...] | None = None,
    out_path: Path | None = None,
) -> dict:
    """Aggregate the full-stack sensitivity ensembles into ``full/report.json``.

    Per config in ``configs`` (default = all five, in design order) that EXISTS on disk
    it emits a metrics + soft-ceiling + permutation-null block (Spearman PRIMARY, ceiling
    vs ``HOME_R2_FULL``); an absent ensemble is recorded as an explicit null, never a
    crash. It then computes the one-variable-at-a-time sensitivity gaps vs the primary and
    records which references are arm-shared vs base-only. No pass/fail field (CI-first).
    """
    full_dir = Path(full_dir)
    names = list(CONFIG_ENSEMBLE_RELPATH) if configs is None else list(configs)

    config_blocks: "OrderedDict[str, object]" = OrderedDict()
    config_metrics: dict[str, object] = {}
    for name in names:
        path = config_ensemble_path(full_dir, name)
        if not path.exists():
            logger.warning(
                "full-stack config %r ensemble not found at %s; recorded null",
                name, path,
            )
            config_blocks[name] = None
            config_metrics[name] = None
            continue
        block = _config_block(
            path, name,
            home_r2=home_r2, n_perm=n_perm, perm_seed=perm_seed,
            n_boot=n_boot, boot_seed=boot_seed,
        )
        config_blocks[name] = block
        config_metrics[name] = block["metrics"]

    primary_metrics = config_metrics.get("primary")
    sensitivities: "OrderedDict[str, object]" = OrderedDict()
    for axis, description in _SENSITIVITY_AXES.items():
        perturbed_metrics = config_metrics.get(axis)
        sensitivities[axis] = OrderedDict(
            [
                ("description", description),
                ("spearman_gap", _gap(perturbed_metrics, primary_metrics, "spearman")),
                (
                    "cv_recal_r2_gap",
                    _gap(perturbed_metrics, primary_metrics, "cv_recal_r2"),
                ),
            ]
        )

    report: "OrderedDict[str, object]" = OrderedDict(
        [
            ("arm", "full"),
            ("primary_metric", "spearman"),
            ("home_r2", home_r2),
            ("configs", config_blocks),
            ("sensitivities", sensitivities),
            ("references", _references_block(home_r2, n_perm)),
        ]
    )
    out_path = full_dir / "report.json" if out_path is None else Path(out_path)
    _write_json(report, out_path)
    n_present = sum(1 for v in config_blocks.values() if v is not None)
    logger.info(
        "Wrote full-stack transport report -> %s (%d/%d configs present)",
        out_path, n_present, len(config_blocks),
    )
    return report


def _sign_match(delta: float, edge: float):
    """True iff ``delta`` and ``edge`` share a sign; None when either is non-finite/zero."""
    if not (np.isfinite(delta) and np.isfinite(edge)):
        return None
    if delta == 0 or edge == 0:
        return None
    return bool((delta > 0) == (edge > 0))


def _metric_contrast(base_m, full_m, key: str) -> "OrderedDict[str, object]":
    """Base value, full value, delta (full - base) for one metric, with CIs when present."""
    base_v = base_m[key]
    full_v = full_m[key]
    block = OrderedDict(
        [
            ("base", base_v),
            ("full", full_v),
            ("delta", float(full_v) - float(base_v)),
        ]
    )
    ci_key = f"{key}_ci"
    if ci_key in base_m or ci_key in full_m:
        block["base_ci"] = base_m.get(ci_key)
        block["full_ci"] = full_m.get(ci_key)
    return block


def _categorical_read(
    base_spearman: float,
    full_spearman: float,
    base_p: float,
    full_p: float,
    alpha: float,
) -> "OrderedDict[str, object]":
    """Data-driven read of the design's two stated outcomes (no hardcoded direction).

    "transports" = the observed Spearman beats its permutation null (add-one upper-tail
    p < ``alpha``). The categories are computed FROM the numbers:
      - both above null                         -> ``both_transport``
      - base above null, full below AND weaker  -> ``base_transports_full_degrades``
      - anything else                           -> ``other``
    """
    base_transports = bool(np.isfinite(base_p) and base_p < alpha)
    full_transports = bool(np.isfinite(full_p) and full_p < alpha)
    delta = float(full_spearman) - float(base_spearman)

    if base_transports and full_transports:
        category = "both_transport"
        interpretation = (
            "both arms transport above their permutation null: the whole stack "
            "generalizes and the deep-encoder edge transfers to SEA-AD."
        )
    elif base_transports and (delta < 0):
        category = "base_transports_full_degrades"
        interpretation = (
            "the base arm transports above its null while the full stack does not and "
            "its Spearman is below the base: consistent with the deep encoder having "
            "learned ROSMAP-specific structure that does not survive the domain shift."
        )
    else:
        category = "other"
        interpretation = (
            "neither design-stated outcome cleanly holds; read the numbers/CIs "
            f"(base_transports={base_transports}, full_transports={full_transports}, "
            f"spearman_delta={delta:.4f})."
        )
    return OrderedDict(
        [
            ("category", category),
            ("interpretation", interpretation),
            ("base_transports", base_transports),
            ("full_transports", full_transports),
            ("base_spearman_p", float(base_p) if np.isfinite(base_p) else float("nan")),
            ("full_spearman_p", float(full_p) if np.isfinite(full_p) else float("nan")),
            ("alpha", alpha),
            ("spearman_delta", delta),
        ]
    )


def contrast_base_full(
    base_npz: Path | str,
    full_primary_npz: Path | str,
    home_base: float = HOME_R2_BASE,
    home_full: float = HOME_R2_FULL,
    *,
    n_perm: int = 2000,
    perm_seed: int = 0,
    n_boot: int = 2000,
    boot_seed: int = 0,
    alpha: float = 0.05,
    out_path: Path | None = None,
) -> dict:
    """Paired base(raw)-vs-full(raw/composite/faithful) contrast on the PRIMARY arm.

    Reads the base-arm ensemble and the full-stack PRIMARY ensemble, computes each arm's
    rank-forward metrics (ceiling fraction against its OWN home CV R^2: base 0.4189, full
    0.4550), and reports per metric the base value, the full value, and the delta
    (full - base). Adds a DATA-DRIVEN categorical read of the design's two stated outcomes
    and the home-edge context (home full-minus-base R^2 = +0.036, and whether the transport
    Spearman delta directionally matches that edge). No verdict beyond the categorical read
    + the numbers/CIs. Writes ``full/contrast.json``.
    """
    base_npz = Path(base_npz)
    full_primary_npz = Path(full_primary_npz)
    for label, p in (("base", base_npz), ("full-primary", full_primary_npz)):
        if not p.exists():
            raise FileNotFoundError(
                f"{label} ensemble NPZ not found: {p}; cannot build the base-vs-full "
                "contrast (run the corresponding transport arm first)."
            )

    base = np.load(base_npz, allow_pickle=True)
    full = np.load(full_primary_npz, allow_pickle=True)
    base_pred, base_y = base["y_tabpfn"], base["y_true"]
    full_pred, full_y = full["y_tabpfn"], full["y_true"]

    base_m = report_bracket(base_pred, base_y, home_r2=home_base, n_boot=n_boot, seed=boot_seed)
    full_m = report_bracket(full_pred, full_y, home_r2=home_full, n_boot=n_boot, seed=boot_seed)

    base_pn = permutation_null(base_pred, base_y, n=n_perm, seed=perm_seed)
    full_pn = permutation_null(full_pred, full_y, n=n_perm, seed=perm_seed)

    metrics = OrderedDict(
        (key, _metric_contrast(base_m, full_m, key))
        for key in ("spearman", "cv_recal_r2", "zero_shot_r2", "ceiling_fraction")
    )

    categorical = _categorical_read(
        base_m["spearman"], full_m["spearman"],
        base_pn["spearman_p"], full_pn["spearman_p"], alpha,
    )

    home_edge_r2 = float(home_full) - float(home_base)
    spearman_delta = float(full_m["spearman"]) - float(base_m["spearman"])
    cv_recal_delta = float(full_m["cv_recal_r2"]) - float(base_m["cv_recal_r2"])
    home_edge = OrderedDict(
        [
            ("home_r2_base", home_base),
            ("home_r2_full", home_full),
            ("home_r2_full_minus_base", home_edge_r2),
            ("transport_spearman_delta", spearman_delta),
            ("transport_cv_recal_r2_delta", cv_recal_delta),
            ("directional_match_spearman", _sign_match(spearman_delta, home_edge_r2)),
            (
                "rationale",
                "the deep encoder's home advantage is +0.036 R2 (full 0.4550 vs base "
                "0.4189); a transport delta of the same sign indicates that home edge "
                "directionally persists under the domain shift.",
            ),
        ]
    )

    contrast: "OrderedDict[str, object]" = OrderedDict(
        [
            ("arm_primary", "spearman"),
            ("home_r2_base", home_base),
            ("home_r2_full", home_full),
            ("base_path", str(base_npz)),
            ("full_primary_path", str(full_primary_npz)),
            ("n_base", base_m["n"]),
            ("n_full", full_m["n"]),
            ("metrics", metrics),
            ("categorical_read", categorical),
            ("home_edge", home_edge),
        ]
    )
    if out_path is None:
        out_path = full_primary_npz.resolve().parents[2] / "contrast.json"
    _write_json(contrast, Path(out_path))
    logger.info(
        "Wrote base-vs-full transport contrast -> %s (category=%s)",
        out_path, categorical["category"],
    )
    return contrast


def main(argv: list[str] | None = None) -> dict:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-dir", type=Path, default=DEFAULT_FULL_DIR)
    parser.add_argument("--base-dir", type=Path, default=DEFAULT_BASE_DIR)
    parser.add_argument(
        "--configs",
        default="all",
        help=(
            "Comma-separated subset of "
            f"{{{','.join(CONFIG_ENSEMBLE_RELPATH)}}} or 'all' (default)."
        ),
    )
    parser.add_argument("--n-perm", type=int, default=2000)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--alpha", type=float, default=0.05)
    args = parser.parse_args(argv)

    selected = (
        list(CONFIG_ENSEMBLE_RELPATH)
        if args.configs == "all"
        else [c.strip() for c in args.configs.split(",") if c.strip()]
    )
    unknown = [c for c in selected if c not in CONFIG_ENSEMBLE_RELPATH]
    if unknown:
        raise SystemExit(
            f"unknown --configs {unknown}; choose from {list(CONFIG_ENSEMBLE_RELPATH)} "
            "or 'all'"
        )

    report = build_fullstack_report(
        args.full_dir,
        n_perm=args.n_perm,
        n_boot=args.n_boot,
        configs=selected,
    )

    contrast = None
    base_npz = Path(args.base_dir) / _BASE_RELPATH
    full_primary_npz = config_ensemble_path(args.full_dir, "primary")
    if base_npz.exists() and full_primary_npz.exists():
        contrast = contrast_base_full(
            base_npz,
            full_primary_npz,
            n_perm=args.n_perm,
            n_boot=args.n_boot,
            alpha=args.alpha,
            out_path=Path(args.full_dir) / "contrast.json",
        )
    else:
        logger.warning(
            "skipping base-vs-full contrast: missing base (%s: %s) or full primary "
            "(%s: %s) ensemble.",
            base_npz, base_npz.exists(), full_primary_npz, full_primary_npz.exists(),
        )

    n_present = sum(1 for v in report["configs"].values() if v is not None)
    logger.info(
        "Full-stack report done: %d/%d configs present; contrast=%s",
        n_present, len(report["configs"]),
        None if contrast is None else contrast["categorical_read"]["category"],
    )
    return {"report": report, "contrast": contrast}


if __name__ == "__main__":
    main()
