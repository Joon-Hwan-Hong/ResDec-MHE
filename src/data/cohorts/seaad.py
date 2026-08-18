"""SEA-AD cohort adapter: a per-region :class:`Cohort` implementation.

Mirrors :class:`src.data.cohorts.rosmap.RosmapCohort` so the cohort-agnostic
moderation estimand
(:func:`src.analysis.cohort_inference.interaction_term_de.fit_interaction_term_de`)
runs on SEA-AD exactly as it does on ROSMAP. The load-bearing invariant is the
same positional contract: ``pseudobulk()`` returns ``(array, subject_ids,
cell_types, genes)`` with ``array[i]`` the block for ``subject_ids[i]``, and
``outcome``/``pathology`` return per-subject Series INDEXED BY subject id, so a
caller aligns them with ``.reindex(subject_ids)``.

Key differences from ROSMAP
---------------------------
1. Per REGION. The moderation runs DFC / MTG / MEC separately, so a
   :class:`SeaadCohort` is built for one region and loads that region's
   pseudobulk (``<pseudobulk_root>/<REGION>/{donor}.pt``). One config
   (``configs/cohorts/seaad.yaml``) serves all three regions; the region is a
   ``from_config`` argument, not a config field.
2. Metadata is MERGED from several xlsx sources by ``Donor ID`` rather than
   read from a single cached parquet. ``cohort_df`` is indexed by ``Donor ID``
   over EVERY donor in the cohort donor-metadata workbook (the join universe);
   ``subject_ids`` are the donors present in the region's pseudobulk directory
   (a subset), so ``outcome``/``pathology``/``covariates`` REINDEX ``cohort_df``
   to ``subject_ids`` (a pseudobulk donor missing a construct becomes NaN, never
   dropped).

Loading is lazy + cached, mirroring ROSMAP: the xlsx merge runs on first
outcome/pathology/covariate access; the pseudobulk tensor is assembled on first
``pseudobulk()`` / ``genes`` access; ``subject_ids`` come from listing the
region directory's ``.pt`` files (sorted).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from numpy.typing import NDArray

from src.analysis.pseudobulk_io import load_pseudobulk_matrix
from src.analysis.replication.neuropath_composite import (
    build_neuropath_composite,
    load_neuropath_long,
)
from src.data.cohort import CohortProvenance, ConstructMeta
from src.data.constants import CELL_TYPE_ORDER

_SUBJECT_KEY = "Donor ID"
# seaad.py lives at src/data/cohorts/seaad.py; parents[3] is the repo root.
_REPO_ROOT = Path(__file__).resolve().parents[3]

# --- harmonized cognitive scores workbook -----------------------------------
# Longitudinal (one row per donor-visit); the endpoint proximate to death is the
# MAX-visit row per donor. The composite z-averages the four IRT domains.
_HARMONIZED_SHEET = "in"
_VISIT_COL = "visit"
_DOMAIN_COLS = ("MEM_E", "EXF_E", "LAN_E", "VSP_E")
_DOMAIN_OUTCOME_NAMES = {
    "MEM_E": "mem_e",
    "EXF_E": "exf_e",
    "LAN_E": "lan_e",
    "VSP_E": "vsp_e",
}
_HARMONIZED_COMPOSITE = "harmonized_composite"

# --- co-pathology-corrected outcome (T1's estimand, out of cohort) -----------
# The co-pathology direction's claim is that residualizing cognition on the AD axis ALONE
# leaves non-AD burden inside what gets called resilience, so the label partly measures
# having AVOIDED a stroke or TDP-43 rather than having TOLERATED pathology. That claim is
# about the TARGET's construction, so it transfers to SEA-AD without retraining anything.
#
# `harmonized_composite_copath` is the harmonized composite residualized on the AD axis PLUS
# the seven co-pathology axes SEA-AD carries. Two properties differ from ROSMAP T1 and both
# belong beside any number derived from it:
#   * the fit is WHOLE-COHORT, because SEA-AD is a transfer cohort (ROSMAP-trained models,
#     fold=-1) with no train split to fit on. Not leakage into a trained model, but a
#     different estimator than T1's per-fold fit.
#   * HIPPOCAMPAL SCLEROSIS has no SEA-AD analog and is simply absent from the design. That
#     is a cohort difference, conditioned on rather than repaired.
_COPATH_SUFFIX = "_copath"
# Every cognition construct SEA-AD serves can be corrected; the correction is a property of
# the TARGET's construction rather than of one scale.
_CORRECTABLE_OUTCOMES = (_HARMONIZED_COMPOSITE, "casi", "mmse")
_COPATH_COMPOSITE = _HARMONIZED_COMPOSITE + _COPATH_SUFFIX
_AD_AXIS_COL = "Overall AD neuropathological Change"
_COPATH_AXIS_COLS = (
    "Overall CAA Score",                           # ROSMAP caa_4gp
    "Highest Lewy Body Disease",                   # ROSMAP dlbdx
    "Total Microinfarcts (not observed grossly)",  # ROSMAP ci_num2_gct
    "Total microinfarcts in screening sections",   # ROSMAP ci_num2_mct
    "Atherosclerosis",                             # ROSMAP cvda_4gp2
    "Arteriolosclerosis",                          # ROSMAP arteriol_scler
    "LATE",                                        # ROSMAP tdp_st4
)

# --- cohort donor-metadata workbook -----------------------------------------
_META_SHEET = "SEA-AD_Cohort_Metadata"
_AGE_COL = "Age at Death"
_SEX_COL = "Sex"
_PMI_COL = "PMI"
_CASI_COL = "Last CASI Score"
_MMSE_COL = "Last MMSE Score"
# Sex is encoded numerically Male=1, Female=0 for the covariate table; any other
# value maps to NaN. Documented here as the single source of the encoding.
_SEX_ENCODING = {"Male": 1.0, "Female": 0.0}

# --- global continuous pseudo-progression score (CPS) workbook --------------
_CPS_SHEET = "Gabitto 2024"
_CPS_COL = "CPS"

# Cognition columns higher = better (CASI/MMSE/harmonized), matching the ROSMAP
# cogn_global sign convention; pathology columns higher = more burden/progression.


class SeaadCohort:
    """Per-region cohort adapter over the SEA-AD replication inputs.

    Implements the :class:`src.data.cohort.Cohort` Protocol. Construction is
    lazy: no data file is opened until an accessor needs it, so
    ``from_config`` parses even when the referenced data is absent.

    Constructs served
    -----------------
    outcomes: ``harmonized_composite`` (PRIMARY; last-visit IRT 4-domain
    z-mean), ``mem_e`` / ``exf_e`` / ``lan_e`` / ``vsp_e`` (raw last-visit
    domains), ``casi`` (Last CASI Score), ``mmse`` (Last MMSE Score).
    pathologies: ``neuropath_gpath_mirror`` (global gpath-mirror IHC composite),
    ``cps`` (Gabitto-2024 global pseudo-progression score).
    covariates: ``age`` / ``sex`` / ``pmi``. Depth and cell-proportion
    covariates are pseudobulk/nuclei-derived and DEFERRED to the Phase-6
    sensitivity arm for both cohorts (ROSMAP defers them too); they are not
    added here.
    """

    def __init__(
        self,
        *,
        region: str,
        precomputed_dir: Path,
        gene_names_npy: Path,
        harmonized_xlsx: Path,
        donor_metadata_xlsx: Path,
        cps_xlsx: Path,
        neuropath_xlsx: Path,
        provenance: CohortProvenance,
        outcome_meta: dict[str, ConstructMeta] | None = None,
        pathology_meta: dict[str, ConstructMeta] | None = None,
        covariate_cols: list[str] | None = None,
        subject_key: str = _SUBJECT_KEY,
        neuropath_regions: list[str] | None = None,
        n_jobs: int | None = None,
    ) -> None:
        self._region = str(region)
        self._precomputed_dir = Path(precomputed_dir)
        self._gene_names_npy = Path(gene_names_npy)
        self._harmonized_xlsx = Path(harmonized_xlsx)
        self._donor_metadata_xlsx = Path(donor_metadata_xlsx)
        self._cps_xlsx = Path(cps_xlsx)
        self._neuropath_xlsx = Path(neuropath_xlsx)
        self._subject_key = subject_key
        self._provenance = provenance
        self._outcome_meta = dict(outcome_meta or {})
        self._pathology_meta = dict(pathology_meta or {})
        self._covariate_cols = list(covariate_cols or [])
        # None -> GLOBAL composite over every region in the neuropath workbook
        # (mirrors gpath's global nature; the default pathology). A region list
        # (e.g. ["DFC"]) is the region-matched sensitivity variant.
        self._neuropath_regions = (
            list(neuropath_regions) if neuropath_regions is not None else None
        )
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
        region: str,
        root: Path | None = None,
        n_jobs: int | None = None,
    ) -> SeaadCohort:
        """Build from a ``configs/cohorts/seaad.yaml``-style config for ``region``.

        ``paths.pseudobulk_root`` is resolved against ``root`` (default: repo
        root); the region's per-donor ``.pt`` directory is
        ``<pseudobulk_root>/<region>`` and ``paths.gene_names_npy`` is resolved
        relative to ``pseudobulk_root`` (the gene panel is shared across
        regions). The four xlsx paths are absolute. Construction is lazy: no
        data file is opened here.
        """
        config_path = Path(config_path)
        cfg = yaml.safe_load(config_path.read_text())
        root = _REPO_ROOT if root is None else Path(root)
        paths = cfg["paths"]
        pseudobulk_root = root / paths["pseudobulk_root"]
        precomputed_dir = pseudobulk_root / region
        gene_names_npy = pseudobulk_root / paths["gene_names_npy"]
        harmonized_xlsx = Path(paths["harmonized_xlsx"])
        donor_metadata_xlsx = Path(paths["donor_metadata_xlsx"])
        cps_xlsx = Path(paths["cps_xlsx"])
        neuropath_xlsx = Path(paths["neuropath_xlsx"])

        prov_cfg = cfg.get("provenance", {}) or {}
        provenance = CohortProvenance(
            annotation_tool_version=str(prov_cfg.get("annotation_tool_version", "")),
            annotation_config=str(prov_cfg.get("annotation_config", "")),
            data_date=str(prov_cfg.get("data_date", "")),
            source_paths={
                "pseudobulk": str(precomputed_dir),
                "gene_names": str(gene_names_npy),
                "harmonized": str(harmonized_xlsx),
                "donor_metadata": str(donor_metadata_xlsx),
                "cps": str(cps_xlsx),
                "neuropath": str(neuropath_xlsx),
            },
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
            region=region,
            precomputed_dir=precomputed_dir,
            gene_names_npy=gene_names_npy,
            harmonized_xlsx=harmonized_xlsx,
            donor_metadata_xlsx=donor_metadata_xlsx,
            cps_xlsx=cps_xlsx,
            neuropath_xlsx=neuropath_xlsx,
            provenance=provenance,
            outcome_meta=_meta_map("outcomes"),
            pathology_meta=_meta_map("pathologies"),
            covariate_cols=list(cfg.get("covariates") or []),
            subject_key=str(cfg.get("subject_key", _SUBJECT_KEY)),
            n_jobs=n_jobs,
        )

    # ---- construct builders (small private helpers) ------------------------

    def _endpoint_domains(self) -> pd.DataFrame:
        """Per-donor ENDPOINT IRT domains = the LAST VISIT WITH VALID cognition.

        The harmonized workbook is longitudinal (one row per donor-visit). The
        endpoint proximate to death is the MAX-``visit`` row per donor AMONG rows
        that carry at least one non-NaN domain. This mirrors RADC proximate-to-
        death cognition, which is the last VALID assessment: a literal-last visit
        whose cognitive testing is entirely missing is not an assessment, so
        taking it would silently DROP a donor who has valid earlier cognition.
        Restricting to valid-cognition visits reproduces the intended modeling N
        (harmonized composite: DFC 77 / MTG 81 / MEC 78; a strict last-visit rule
        loses 5 donors per region). A donor with no valid domain at ANY visit is
        absent from the returned frame and becomes NaN downstream via reindex.
        Returns the raw ``MEM_E/EXF_E/LAN_E/VSP_E`` at the selected visit.
        """
        h = pd.read_excel(self._harmonized_xlsx, sheet_name=_HARMONIZED_SHEET)
        required = [self._subject_key, _VISIT_COL, *_DOMAIN_COLS]
        missing = [c for c in required if c not in h.columns]
        if missing:
            raise KeyError(
                f"harmonized workbook sheet {_HARMONIZED_SHEET!r} missing "
                f"columns: {missing}"
            )
        domain_vals = h[list(_DOMAIN_COLS)].apply(pd.to_numeric, errors="coerce")
        visit = pd.to_numeric(h[_VISIT_COL], errors="coerce")
        # Rows eligible to be an endpoint: >=1 valid domain AND a non-NaN visit.
        eligible = domain_vals.notna().any(axis=1) & visit.notna()
        hv = h.loc[eligible].copy()
        hv[_VISIT_COL] = visit.loc[eligible]
        if hv.empty:
            return pd.DataFrame(columns=list(_DOMAIN_COLS))
        endpoint_idx = hv.groupby(self._subject_key)[_VISIT_COL].idxmax()
        endpoint = hv.loc[endpoint_idx].set_index(self._subject_key)
        domains = endpoint.loc[:, list(_DOMAIN_COLS)].apply(
            pd.to_numeric, errors="coerce"
        )
        domains.index = domains.index.astype(str)
        return domains

    @staticmethod
    def _harmonized_composite(domains: pd.DataFrame) -> pd.Series:
        """z-mean composite of the four endpoint IRT domains.

        Each domain is z-scored (mean 0, population SD 1 via ``ddof=0``, the
        codebase's StandardScaler / FiLM-age convention) ACROSS the endpoint
        donors; per donor the composite is the mean of the AVAILABLE (non-NaN)
        z-scored domains (nanmean). A donor with all four domains missing gets
        NaN. Mirrors the design's "MEM_E+EXF_E+LAN_E+VSP_E z-averaged".
        """
        z: dict[str, pd.Series] = {}
        for col in _DOMAIN_COLS:
            x = pd.to_numeric(domains[col], errors="coerce")
            mu = x.mean(skipna=True)
            sd = x.std(ddof=0)  # pandas skips NaN; ddof=0 -> population SD
            if np.isfinite(sd) and sd > 0:
                z[col] = (x - mu) / sd
            else:
                # Degenerate (constant/empty) domain contributes nothing rather
                # than emitting inf/NaN into every donor's mean.
                z[col] = pd.Series(np.nan, index=x.index)
        comp = pd.DataFrame(z).mean(axis=1, skipna=True)
        comp.name = _HARMONIZED_COMPOSITE
        return comp

    @staticmethod
    def _encode_sex(sex: pd.Series) -> pd.Series:
        """Encode ``Sex`` numerically: Male=1, Female=0; other/blank -> NaN."""
        return sex.map(_SEX_ENCODING).astype("float64")

    def _neuropath_composite(self) -> pd.Series:
        """Global gpath-mirror neuropath composite, indexed by donor.

        Delegates to the committed
        :func:`src.analysis.replication.neuropath_composite.build_neuropath_composite`
        over the SEA-AD quantitative-neuropathology workbook. ``regions=None``
        (default) builds the GLOBAL composite across every region, mirroring the
        global nature of RADC ``gpath``.
        """
        long_df = load_neuropath_long(self._neuropath_xlsx)
        composite = build_neuropath_composite(long_df, regions=self._neuropath_regions)
        composite.index = composite.index.astype(str)
        return composite

    def _load_cps(self) -> pd.Series:
        """Global Gabitto-2024 CPS, indexed by donor."""
        cps = pd.read_excel(self._cps_xlsx, sheet_name=_CPS_SHEET)
        missing = [c for c in (self._subject_key, _CPS_COL) if c not in cps.columns]
        if missing:
            raise KeyError(
                f"CPS workbook sheet {_CPS_SHEET!r} missing columns: {missing}"
            )
        s = pd.to_numeric(cps.set_index(self._subject_key)[_CPS_COL], errors="coerce")
        s.index = s.index.astype(str)
        s.name = "cps"
        return s

    @staticmethod
    def _encode_ordinal(col: pd.Series) -> pd.Series:
        """Numeric if it already is, else rank-encode the ordinal's own sorted levels.

        Rank encoding preserves ORDER without asserting an equal spacing the data does not
        carry. It is applied only where the column is not already numeric.
        """
        num = pd.to_numeric(col, errors="coerce")
        if num.notna().sum() >= col.notna().sum():
            return num
        levels = sorted(x for x in col.dropna().unique())
        return col.map({lv: i for i, lv in enumerate(levels)}).astype(float)

    @classmethod
    def _copath_composite(cls, dm: pd.DataFrame, y: pd.Series) -> pd.Series:
        """``y`` residualized on the AD axis plus the seven SEA-AD co-pathology axes.

        Missingness is the INDICATOR-PLUS-FILL method, matching
        :mod:`src.data.residualization`. The fill value is arithmetically inert: moving it
        from c to c' shifts the axis by ``(c'-c) * indicator`` and the indicator is itself in
        the design, so fitted values, residuals and the axis coefficient are unchanged and
        only the indicator's coefficient absorbs the offset. That inertness is exactly what
        separates FILLING an unmeasured value from CODING it as absent, which this project
        ruled out on evidence.

        Each axis gets its OWN coefficient; no combined burden index is formed, because the
        ROSMAP standardized coefficients span 4.9x and a single index would impose a spacing
        the data rejects.
        """
        cols = [_AD_AXIS_COL, *_COPATH_AXIS_COLS]
        missing = [c for c in cols if c not in dm.columns]
        if missing:
            raise KeyError(
                f"donor-metadata workbook missing co-pathology column(s): {missing}. "
                f"Refusing to build {_COPATH_COMPOSITE!r} from a partial design: a silently "
                f"smaller axis set is a DIFFERENT estimand, not a degraded one."
            )
        blocks, names = [np.ones(len(dm))], ["intercept"]
        for c in cols:
            v = cls._encode_ordinal(dm[c])
            na = v.isna()
            if na.any():
                blocks.append(na.astype(float).to_numpy())
                names.append(f"{c}_missing")
                v = v.fillna(0.0)
            blocks.append(v.to_numpy(dtype=float))
            names.append(c)
        X = np.column_stack(blocks)
        yv = pd.to_numeric(y.reindex(dm.index), errors="coerce").to_numpy(dtype=float)
        ok = np.isfinite(yv) & np.isfinite(X).all(axis=1)
        out = pd.Series(np.nan, index=dm.index, name=_COPATH_COMPOSITE, dtype=float)
        if ok.sum() <= X.shape[1]:
            raise ValueError(
                f"{_COPATH_COMPOSITE}: {int(ok.sum())} usable donors against "
                f"{X.shape[1]} design columns; the residual would be degenerate."
            )
        beta, *_ = np.linalg.lstsq(X[ok], yv[ok], rcond=None)
        out.loc[ok] = yv[ok] - X[ok] @ beta
        return out

    def _load_donor_metadata(self) -> pd.DataFrame:
        """The donor-metadata workbook, indexed by donor id as a string.

        One definition shared by ``_build_cohort_df`` and the on-demand co-pathology build,
        so the two cannot drift into reading the workbook differently.
        """
        dm = pd.read_excel(self._donor_metadata_xlsx, sheet_name=_META_SHEET)
        dm = dm.set_index(self._subject_key)
        dm.index = dm.index.astype(str)
        return dm

    def _build_cohort_df(self) -> pd.DataFrame:
        """Merge the per-donor metadata sources into one frame indexed by donor.

        The index is EVERY donor in the cohort donor-metadata workbook (the join
        universe). Each construct is aligned to that index by ``Donor ID``; a
        donor absent from a given source becomes NaN for that construct.
        """
        dm = self._load_donor_metadata()
        # `self._subject_key` is deliberately NOT in this list: `_load_donor_metadata`
        # has already made it the INDEX, so it is no longer a column, and its absence
        # would have raised there. Checking for it here looked correct and silently
        # failed every donor workbook once the read was factored out.
        required = [_AGE_COL, _SEX_COL, _PMI_COL, _CASI_COL, _MMSE_COL]
        missing = [c for c in required if c not in dm.columns]
        if missing:
            raise KeyError(
                f"donor-metadata workbook sheet {_META_SHEET!r} missing "
                f"columns: {missing}"
            )
        df = pd.DataFrame(index=dm.index.copy())
        df.index.name = self._subject_key

        # Covariates (Phase-6 sensitivity arm). age/sex/pmi only; depth and cell
        # proportion are pseudobulk/nuclei-derived and deferred for BOTH cohorts.
        df["age"] = pd.to_numeric(dm[_AGE_COL], errors="coerce")
        df["sex"] = self._encode_sex(dm[_SEX_COL])
        df["pmi"] = pd.to_numeric(dm[_PMI_COL], errors="coerce")

        # Cognition from the donor-metadata workbook (higher = better).
        df["casi"] = pd.to_numeric(dm[_CASI_COL], errors="coerce")
        df["mmse"] = pd.to_numeric(dm[_MMSE_COL], errors="coerce")

        # Harmonized last-visit domains + composite from the harmonized workbook.
        domains = self._endpoint_domains()
        for raw, out in _DOMAIN_OUTCOME_NAMES.items():
            df[out] = pd.to_numeric(domains[raw], errors="coerce").reindex(df.index)
        df[_HARMONIZED_COMPOSITE] = self._harmonized_composite(domains).reindex(df.index)

        # Pathologies (higher = more burden/progression).
        df["neuropath_gpath_mirror"] = self._neuropath_composite().reindex(df.index)
        df["cps"] = self._load_cps().reindex(df.index)

        return df

    # ---- lazy loaders ------------------------------------------------------

    def _ensure_subjects(self) -> None:
        if self._subject_ids is not None:
            return
        if not self._precomputed_dir.is_dir():
            raise FileNotFoundError(
                f"pseudobulk region dir missing: {self._precomputed_dir}"
            )
        ids = sorted(p.stem for p in self._precomputed_dir.glob("*.pt"))
        if not ids:
            raise FileNotFoundError(
                f"no per-donor .pt files in {self._precomputed_dir}"
            )
        self._subject_ids = ids

    def _ensure_meta(self) -> None:
        if self._cohort_df is not None:
            return
        self._cohort_df = self._build_cohort_df()

    def _ensure_genes(self) -> None:
        if self._gene_names is not None:
            return
        if not self._gene_names_npy.is_file():
            raise FileNotFoundError(f"gene_names missing: {self._gene_names_npy}")
        self._gene_names = list(np.load(self._gene_names_npy, allow_pickle=True))

    def _ensure_pseudobulk(self) -> None:
        if self._pb is not None:
            return
        self._ensure_subjects()
        self._ensure_genes()
        pb = load_pseudobulk_matrix(
            precomputed_dir=self._precomputed_dir,
            subject_ids=self._subject_ids,
            n_jobs=self._n_jobs,
        )
        _, n_ct, n_gene = pb.shape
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
        self._pb = pb

    @staticmethod
    def _copath_base(col: str) -> str | None:
        """`<base>_copath` -> `<base>`, for the three cognition constructs; else None.

        The correction is a property of the TARGET's construction, not of one particular
        cognition scale, so CASI and MMSE correct exactly as the composite does. Having all
        three lets the corrected arm carry the same across-outcome robustness check the
        uncorrected arm already has.
        """
        if not col.endswith(_COPATH_SUFFIX):
            return None
        base = col[: -len(_COPATH_SUFFIX)]
        return base if base in _CORRECTABLE_OUTCOMES else None

    def _series(self, col: str) -> pd.Series:
        self._ensure_subjects()
        self._ensure_meta()
        base = self._copath_base(col)
        if base is not None and col not in self._cohort_df.columns:
            # BUILT ON DEMAND, not with the other constructs, and deliberately so.
            # It needs EIGHT extra donor-workbook columns and more donors than design
            # columns; every other construct needs neither. Building it eagerly made those
            # requirements a precondition of building ANY construct, which broke eleven
            # tests whose donor fixture legitimately carries neither. Requirements that
            # belong to one construct should be paid by callers of THAT construct.
            self._cohort_df[col] = self._copath_composite(
                self._load_donor_metadata(), self._cohort_df[base]
            )
        if col not in self._cohort_df.columns:
            raise ValueError(f"cohort metadata has no column '{col}'")
        s = self._cohort_df[col].reindex(self._subject_ids)
        s.index = pd.Index(self._subject_ids, name="subject_id")
        s.name = col
        return s

    # ---- Cohort Protocol ---------------------------------------------------

    def outcome(self, name: str) -> pd.Series:
        return self._series(name)

    def pathology(self, name: str) -> pd.Series:
        return self._series(name)

    def covariates(self) -> pd.DataFrame:
        self._ensure_subjects()
        self._ensure_meta()
        if not self._covariate_cols:
            raise ValueError(
                "no covariate columns configured for SeaadCohort; the cohort_df "
                "mixes outcome/pathology columns, so covariates must be listed "
                "explicitly (age/sex/pmi) rather than inferred"
            )
        missing = [
            c for c in self._covariate_cols if c not in self._cohort_df.columns
        ]
        if missing:
            raise ValueError(
                "configured covariate column(s) absent from cohort metadata: "
                f"{missing}"
            )
        return pd.DataFrame(
            {
                c: self._cohort_df[c].reindex(self._subject_ids).to_numpy()
                for c in self._covariate_cols
            },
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
    def region(self) -> str:
        return self._region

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


__all__ = ["SeaadCohort"]
