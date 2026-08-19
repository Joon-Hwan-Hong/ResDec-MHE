"""Map ROSMAP genotype SAMPLE ids to donor `individualID`, per assay.

WHY THIS EXISTS. The ROSMAP WGS harmonisation pipeline running in the sibling project publishes a
plink2 fileset whose `.psam` is keyed by WGS SPECIMEN id (plink2's `--keep` has to match the psam),
and the specimen-to-donor map is not carried inside the artifact. Every consumer therefore rebuilds
it. This module is that rebuild, once, with the assay trap closed.

THE ASSAY TRAP, which cost me a wrong number on 2026-08-19 (D504). `specimenID` is unique WITHIN an
assay and NOT across assays. Joining a WGS sample list against the whole biospecimen table admits 38
columns whose specimens are registered as `snpArray`, inflating the ROSMAP WGS donor overlap from
**481 to 495**. Nothing at join time can separate a filing artifact from an id collision between two
specimen namespaces, so the join MUST be restricted to the assay being resolved. `assay_filter` is
therefore required rather than optional, and there is no default.

WHAT THIS IS NOT. It is not a general ROSMAP id resolver. It answers exactly one question: given a
genotype sample id as it appears in a VCF header or a plink `.psam`, which donor is it, restricted to
one assay.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

META = Path("/host/milan/tank/Joon/__datasets/ROSMAP/metadata/synapse_canonical")
BIOSPECIMEN = META / "ROSMAP_biospecimen_metadata.csv"

# The assay-table file per genotype modality. Keys are what a caller passes as `assay_filter`.
ASSAY_TABLES = {
    "wholeGenomeSeq": META / "ROSMAP_assay_wholeGenomeSeq_metadata.csv",
    "snpArray": META / "ROSMAP_assay_snpArray_metadata.csv",
}


def _specimen_to_individual() -> dict[str, str]:
    """`specimenID` to `individualID` over the whole biospecimen table.

    First occurrence wins. That is safe here and was verified: across all 13,345 rows, no
    `specimenID` maps to more than one `individualID` (1,742 rows repeat an id, every repeat
    agreeing). The ambiguity this module guards against is between ASSAYS, not within the map.
    """
    bio = pd.read_csv(BIOSPECIMEN, low_memory=False)
    out: dict[str, str] = {}
    for sid, ind in zip(bio["specimenID"].astype(str), bio["individualID"].astype(str)):
        out.setdefault(sid, ind)
    return out


def crosswalk(sample_ids, assay_filter: str) -> pd.DataFrame:
    """Resolve genotype sample ids to donors, restricted to one assay.

    Parameters
    ----------
    sample_ids
        Sample ids exactly as they appear in the VCF `#CHROM` line or the plink `.psam` `#IID`
        column. Not normalised: a caller that strips or rewrites them is answering a different
        question and should say so.
    assay_filter
        A key of :data:`ASSAY_TABLES`. REQUIRED, with no default, because omitting it is the
        specific error this module exists to prevent.

    Returns
    -------
    pandas.DataFrame
        One row per input id, in input order, with columns ``sample_id``, ``individualID`` and
        ``resolved``. Unresolved ids keep a null ``individualID`` rather than being dropped, so a
        caller can count and inspect them instead of silently losing them.
    """
    if assay_filter not in ASSAY_TABLES:
        raise ValueError(
            f"assay_filter must be one of {sorted(ASSAY_TABLES)}, got {assay_filter!r}. "
            "It has no default on purpose: a specimenID is unique within an assay and not "
            "across assays, and joining without it inflated a WGS donor count by 14 (D504)."
        )
    table = ASSAY_TABLES[assay_filter]
    if not table.is_file():
        raise FileNotFoundError(f"assay table for {assay_filter} not found at {table}")

    in_assay = set(pd.read_csv(table, low_memory=False)["specimenID"].astype(str))
    s2i = _specimen_to_individual()

    ids = [str(s) for s in sample_ids]
    ind = [s2i.get(s) if (s in in_assay and s in s2i) else None for s in ids]
    return pd.DataFrame(
        {"sample_id": ids, "individualID": ind, "resolved": [i is not None for i in ind]}
    )


def donors_for(sample_ids, assay_filter: str) -> set[str]:
    """Distinct donors reachable from these sample ids under one assay."""
    df = crosswalk(sample_ids, assay_filter)
    return set(df.loc[df["resolved"], "individualID"])


def read_vcf_samples(vcf_path: str | Path) -> list[str]:
    """Sample ids from a VCF `#CHROM` line, reading bgzip or plain text.

    bgzip is gzip-compatible, so `gzip.open` reaches the header without bcftools, which is not on
    PATH here even though it IS installed under `__external_programs/`.
    """
    import gzip

    p = Path(vcf_path)
    opener = gzip.open if p.suffix == ".gz" else open
    with opener(p, "rt") as fh:  # type: ignore[operator]
        for line in fh:
            if line.startswith("#CHROM"):
                return line.rstrip("\n").split("\t")[9:]
            if not line.startswith("#"):
                break
    raise ValueError(f"no #CHROM header line found in {p}")


def read_psam_samples(psam_path: str | Path) -> list[str]:
    """Sample ids from a plink2 `.psam`, which is what the harmonised artifact publishes."""
    df = pd.read_csv(psam_path, sep=r"\s+")
    col = "#IID" if "#IID" in df.columns else ("IID" if "IID" in df.columns else df.columns[0])
    return [str(x) for x in df[col]]
