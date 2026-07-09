"""ROSMAP cohort adapter: the reference :class:`Cohort` implementation.

Wraps the deployed ROSMAP DLPFC inputs (the cached metadata parquet from
``cache_metadata.py`` + the per-subject pseudobulk ``.pt`` files read by
``pseudobulk_io.load_pseudobulk_matrix``) behind the
:class:`src.data.cohort.Cohort` Protocol, reproducing the positional-alignment
contract of ``run_cohort_inference._load_inputs`` EXACTLY. This is the
backward-compat anchor: SEA-AD (and later PsychAD / DiverseCohorts) adapters
must match this behavior, and ``tests/unit/data/cohorts/test_rosmap_adapter.py``
pins that the adapter reproduces ``_load_inputs`` byte-for-byte.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from numpy.typing import NDArray

from src.analysis.pseudobulk_io import load_pseudobulk_matrix
from src.data.cohort import CohortProvenance, ConstructMeta
from src.data.constants import CELL_TYPE_ORDER

_SUBJECT_KEY = "ROSMAP_IndividualID"
# rosmap.py lives at src/data/cohorts/rosmap.py; parents[3] is the repo root.
_REPO_ROOT = Path(__file__).resolve().parents[3]


class RosmapCohort:
    """Cohort adapter over the deployed ROSMAP DLPFC inputs.

    Reproduces ``run_cohort_inference._load_inputs``' positional contract: the
    metadata parquet's row order (after ``reset_index(drop=True)``) defines
    ``subject_ids``, and the pseudobulk tensor is assembled in that exact order
    (a missing ``.pt`` file becomes an all-NaN row, matching
    ``load_pseudobulk_matrix``). ``outcome``/``pathology``/``covariates``
    return per-subject Series/DataFrame INDEXED BY subject id, so a caller
    aligns them to the pseudobulk rows with ``.reindex(subject_ids)``.

    Loading is lazy + cached: the parquet is read on first
    outcome/pathology/covariate access; the (heavier) pseudobulk tensor is
    assembled on first ``pseudobulk()`` / ``genes`` access.
    """

    def __init__(
        self,
        *,
        cohort_parquet: Path,
        precomputed_dir: Path,
        gene_names_npy: Path,
        provenance: CohortProvenance,
        outcome_meta: dict[str, ConstructMeta] | None = None,
        pathology_meta: dict[str, ConstructMeta] | None = None,
        covariate_cols: list[str] | None = None,
        subject_key: str = _SUBJECT_KEY,
        n_jobs: int | None = None,
    ) -> None:
        self._cohort_parquet = Path(cohort_parquet)
        self._precomputed_dir = Path(precomputed_dir)
        self._gene_names_npy = Path(gene_names_npy)
        self._subject_key = subject_key
        self._provenance = provenance
        self._outcome_meta = dict(outcome_meta or {})
        self._pathology_meta = dict(pathology_meta or {})
        self._covariate_cols = list(covariate_cols or [])
        self._n_jobs = n_jobs
        self._cohort_df: pd.DataFrame | None = None
        self._subject_ids: list[str] | None = None
        self._gene_names: list[str] | None = None
        self._pb: NDArray | None = None

    @classmethod
    def from_config(
        cls,
        config_path: str | Path,
        *,
        root: Path | None = None,
        n_jobs: int | None = None,
    ) -> RosmapCohort:
        """Build from a ``configs/cohorts/rosmap.yaml``-style config.

        Paths are resolved against ``root`` (default: repo root). Construction
        is lazy: no data file is opened here, so this parses even when the
        referenced data is absent (useful for provenance/metadata inspection).
        """
        config_path = Path(config_path)
        cfg = yaml.safe_load(config_path.read_text())
        root = _REPO_ROOT if root is None else Path(root)
        paths = cfg["paths"]
        prov_cfg = cfg.get("provenance", {}) or {}
        provenance = CohortProvenance(
            annotation_tool_version=str(prov_cfg.get("annotation_tool_version", "")),
            annotation_config=str(prov_cfg.get("annotation_config", "")),
            data_date=str(prov_cfg.get("data_date", "")),
            source_paths={k: str(root / v) for k, v in paths.items()},
            taxonomy=str(prov_cfg.get("taxonomy", "siletti-31")),
            notes=str(prov_cfg.get("notes", "")),
        )

        def _meta_map(section: str) -> dict[str, ConstructMeta]:
            out: dict[str, ConstructMeta] = {}
            for name, m in (cfg.get(section) or {}).items():
                for req in ("instrument", "units", "comparability_caveat"):
                    if not str(m.get(req, "")).strip():
                        raise ValueError(
                            f"cohort config {section}.{name} missing required "
                            f"'{req}' (construct metadata must be explicit; the "
                            "comparability caveat guards against silent conflation)"
                        )
                out[name] = ConstructMeta(
                    instrument=str(m["instrument"]),
                    units=str(m["units"]),
                    comparability_caveat=str(m["comparability_caveat"]),
                )
            return out

        return cls(
            cohort_parquet=root / paths["cohort_parquet"],
            precomputed_dir=root / paths["precomputed_dir"],
            gene_names_npy=root / paths["gene_names_npy"],
            provenance=provenance,
            outcome_meta=_meta_map("outcomes"),
            pathology_meta=_meta_map("pathologies"),
            covariate_cols=list(cfg.get("covariates") or []),
            subject_key=str(cfg.get("subject_key", _SUBJECT_KEY)),
            n_jobs=n_jobs,
        )

    # ---- lazy loaders ------------------------------------------------------

    def _ensure_meta(self) -> None:
        if self._cohort_df is not None:
            return
        if not self._cohort_parquet.is_file():
            raise FileNotFoundError(
                f"cohort metadata parquet missing: {self._cohort_parquet}; "
                "run scripts/resdec_mhe/resilience_ops/cache_metadata.py first"
            )
        df = pd.read_parquet(self._cohort_parquet)
        if self._subject_key not in df.columns:
            raise ValueError(
                f"cohort parquet missing '{self._subject_key}' column"
            )
        df = df.reset_index(drop=True)
        self._cohort_df = df
        self._subject_ids = df[self._subject_key].astype(str).tolist()

    def _ensure_genes(self) -> None:
        if self._gene_names is not None:
            return
        if not self._gene_names_npy.is_file():
            raise FileNotFoundError(f"gene_names missing: {self._gene_names_npy}")
        self._gene_names = list(np.load(self._gene_names_npy, allow_pickle=True))

    def _ensure_pseudobulk(self) -> None:
        if self._pb is not None:
            return
        self._ensure_meta()
        self._ensure_genes()
        if not self._precomputed_dir.is_dir():
            raise FileNotFoundError(
                f"precomputed dir missing: {self._precomputed_dir}"
            )
        pb = load_pseudobulk_matrix(
            precomputed_dir=self._precomputed_dir,
            subject_ids=self._subject_ids,
            n_jobs=self._n_jobs,
        )
        n_subj, n_ct, n_gene = pb.shape
        if n_ct != len(CELL_TYPE_ORDER):
            raise ValueError(
                f"pseudobulk n_ct={n_ct} != len(CELL_TYPE_ORDER)="
                f"{len(CELL_TYPE_ORDER)}"
            )
        if n_gene != len(self._gene_names):
            raise ValueError(
                f"pseudobulk n_gene={n_gene} != len(gene_names)="
                f"{len(self._gene_names)}"
            )
        if n_subj != len(self._cohort_df):
            raise ValueError(
                f"pseudobulk n_subj={n_subj} != len(cohort_df)="
                f"{len(self._cohort_df)}"
            )
        self._pb = pb

    def _series(self, col: str) -> pd.Series:
        self._ensure_meta()
        if col not in self._cohort_df.columns:
            raise ValueError(f"cohort parquet has no column '{col}'")
        return pd.Series(
            self._cohort_df[col].to_numpy(),
            index=pd.Index(self._subject_ids, name="subject_id"),
            name=col,
        )

    # ---- Cohort Protocol ---------------------------------------------------

    def outcome(self, name: str) -> pd.Series:
        return self._series(name)

    def pathology(self, name: str) -> pd.Series:
        return self._series(name)

    def covariates(self) -> pd.DataFrame:
        self._ensure_meta()
        if self._covariate_cols:
            missing = [
                c for c in self._covariate_cols if c not in self._cohort_df.columns
            ]
            if missing:
                raise ValueError(
                    "configured covariate column(s) absent from cohort parquet: "
                    f"{missing}"
                )
            cols = list(self._covariate_cols)
        else:
            # Fallback: every column that is not the subject key, an outcome, or
            # a pathology. Those are served by outcome()/pathology() and must not
            # leak into the adjustment set (e.g. cogn_global/gpath).
            reserved = {self._subject_key, *self._outcome_meta, *self._pathology_meta}
            cols = [c for c in self._cohort_df.columns if c not in reserved]
        return pd.DataFrame(
            {c: self._cohort_df[c].to_numpy() for c in cols},
            index=pd.Index(self._subject_ids, name="subject_id"),
        )

    def pseudobulk(self) -> tuple[NDArray, list[str], list[str], list[str]]:
        """See :class:`Cohort`. The array is the cached tensor (a shared,
        read-only view); copy it before any in-place mutation such as
        standardizing for cross-cohort pooling."""
        self._ensure_pseudobulk()
        return (
            self._pb,
            list(self._subject_ids),
            list(CELL_TYPE_ORDER),
            list(self._gene_names),
        )

    def outcome_meta(self, name: str) -> ConstructMeta:
        if name not in self._outcome_meta:
            raise KeyError(f"no outcome_meta configured for '{name}'")
        return self._outcome_meta[name]

    def pathology_meta(self, name: str) -> ConstructMeta:
        if name not in self._pathology_meta:
            raise KeyError(f"no pathology_meta configured for '{name}'")
        return self._pathology_meta[name]

    @property
    def cell_types(self) -> list[str]:
        return list(CELL_TYPE_ORDER)

    @property
    def genes(self) -> list[str]:
        self._ensure_genes()
        return list(self._gene_names)

    @property
    def provenance(self) -> CohortProvenance:
        return self._provenance


__all__ = ["RosmapCohort"]
