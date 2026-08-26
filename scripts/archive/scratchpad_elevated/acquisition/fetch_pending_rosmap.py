#!/usr/bin/env python
"""Fetch the Synapse-gated half of the three pending ROSMAP acquisitions.

WRITTEN 2026-08-18, NOT RUN. Requires SYNAPSE_AUTH_TOKEN in the environment.

Scope, and why two of the three gaps are absent from this script:

  GAP 1, snATAC_epigenome2023.  NOT Synapse and NOT gated.  The source is the Kellis lab's
  public Apache directory https://personal.broadinstitute.org/bjames/AD_snATAC/ and the 112
  per-donor fragment files are ALREADY on disk under
  __datasets/ROSMAP/snATAC_epigenome2023/bjames/AD_snATAC/fragments/ (175.6 GB, complete
  against the saved index.html).  What is missing there is the 112 tabix .tbi sidecars and
  the analysis-ready matrices, all fetchable with plain wget and no credential.  The commands
  are in the report, not here, because putting a token-gated entry point in front of a public
  download would misrepresent the cost.  One piece of GAP 1 IS Synapse-gated and is handled
  here: the fragment files are named 230211Kel_N and D19-NNNNN, neither of which appears
  anywhere in ROSMAP_biospecimen_metadata.csv, so the donor join needs the deidentified-to-
  ROSMAP key that the source README says lives on Synapse.  See the snatac_idkey target.

  GAP 2, the WGS sample-ID key.  Nothing to fetch.  The key is already on disk.  The joint-call
  VCF header is not uniformly bare integers: of its 1894 sample columns, 1151 are Broad SM-*
  IDs, 45 are ROS/MAP + 8-digit projid, and only 698 are bare 3-to-5 digit integers (those are
  the Mayo and MSBB arms, not ROSMAP).  1189 of the 1894 join exactly and unambiguously to
  specimenID in ROSMAP_biospecimen_metadata.csv, resolving to 1173 distinct ROSMAP
  individualIDs.

  GAP 3, the blood monocyte RNA-seq, syn22024496.  Synapse-gated, and the only real download.
  The entity holds NO expression matrix: its sole child is folder syn22024498 "fastq", which
  contains 2280 raw FASTQ files covering 615 specimens.  Quantification is therefore part of
  the cost, not just transfer.

Targets implemented here:

  monocyte_fastq   (default)  syn22024498, restricted by default to the 142 specimens that
                              belong to the 516-donor model cohort, which is 302 of the 2280
                              files.  --all-specimens lifts the restriction.
  rnaseq_assay_metadata       syn21088596 ROSMAP_assay_RNAseq_metadata.csv, the assay-level
                              table for those specimens.  Opt in with --with-assay-metadata,
                              because it lands in an existing provenance-tracked directory.
  snatac_idkey                The MIT_ROSMAP_Multiomics metadata trio that should carry the
                              D19-NNNNN / 230211Kel_N to ROSMAP individualID mapping.  Opt in
                              with --with-snatac-idkey.  UNVERIFIED: the file contents are ACL
                              gated, so that these three are the right key is inference from
                              their names and their study, not something checked against data.

Both write a PROVENANCE.yaml in the house format (dataset / cohort / modality / channel / dua /
source / downloaded_utc / notes / n_files / files[name, sha256, size]).

Usage:
    export SYNAPSE_AUTH_TOKEN=...
    .venv/bin/python .scratchpad/acquisition/fetch_pending_rosmap.py            # dry run
    .venv/bin/python .scratchpad/acquisition/fetch_pending_rosmap.py --execute
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

DATASETS = Path("/host/milan/tank/Joon/__datasets/ROSMAP")
META = DATASETS / "metadata" / "synapse_canonical"
BIOSPECIMEN = META / "ROSMAP_biospecimen_metadata.csv"
COHORT_NPZ = Path(
    "/host/milan/tank/Joon/proj_ml_snrna/outputs/canonical/cogn_residual/"
    "copath_all/cache/residual_target_fold0.npz"
)

MONOCYTE_FASTQ_FOLDER = "syn22024498"
MONOCYTE_PARENT = "syn22024496"
RNASEQ_ASSAY_METADATA = "syn21088596"

MONOCYTE_DEST = DATASETS / "blood_monocyte_rnaseq" / "dejager_cd14_fastq"
# D559: Sample_615 is BC15_Control, a TECHNICAL CONTROL, and must never enter a donor-level analysis.
# It is downloaded (2 files) because the manifest is the folder listing, but every consumer of
# this directory MUST drop it. Recorded here rather than silently filtered, so the raw store
# stays a faithful mirror of the source and the exclusion is a documented analysis step.
TECHNICAL_CONTROL_SPECIMENS = {"Sample_615"}  # BC15_Control

# The MIT_ROSMAP_Multiomics metadata that should bridge the snATAC fragment filenames to
# ROSMAP individualIDs. Names and study are the evidence; the contents are ACL gated.
SNATAC_IDKEY_SYNIDS = [
    "syn52400196",  # MIT_ROSMAP_Multiomics_assay_snATACseq_metadata.csv
    "syn52430345",  # MIT_ROSMAP_Multiomics_biospecimen_metadata.csv
    "syn52430346",  # MIT_ROSMAP_Multiomics_individual_metadata.csv
]
SNATAC_IDKEY_DEST = DATASETS / "snATAC_epigenome2023" / "id_key"

SAMPLE_RE = re.compile(r"^(Sample_\d+)_")


# ----------------------------------------------------------------------------- token


def require_token() -> str:
    """Fail loudly and immediately if no Synapse personal access token is present."""
    token = os.environ.get("SYNAPSE_AUTH_TOKEN", "").strip()
    if not token:
        sys.exit(
            "FATAL: SYNAPSE_AUTH_TOKEN is not set.\n"
            "  This script downloads DUA-gated ROSMAP data and will not proceed without a\n"
            "  Synapse personal access token. Mint one at\n"
            "    https://www.synapse.org/#!PersonalAccessTokens:\n"
            "  with the 'Download' and 'View' scopes, then:\n"
            "    export SYNAPSE_AUTH_TOKEN='<token>'\n"
            "  Nothing has been downloaded and nothing has been written."
        )
    return token


def login(token: str):
    import synapseclient

    syn = synapseclient.Synapse(silent=False)
    syn.login(authToken=token)
    who = syn.getUserProfile()
    print(f"[auth] logged in as {who.get('userName')} (ownerId {who.get('ownerId')})")
    return syn


# ----------------------------------------------------------------------------- selection


def cohort_individual_ids() -> set[str]:
    """The 516 model-cohort subject_ids, which are ROSMAP individualIDs."""
    import numpy as np

    if not COHORT_NPZ.exists():
        sys.exit(f"FATAL: cohort cache not found at {COHORT_NPZ}")
    cache = np.load(COHORT_NPZ, allow_pickle=True)
    return {str(s) for s in cache["subject_ids"]}


def monocyte_specimens(restrict_to_cohort: bool) -> set[str]:
    """Sample_NNN specimenIDs for the CD14+ monocyte rnaSeq arm.

    The FASTQ filenames are prefixed with exactly these specimenIDs, so the donor join runs
    filename -> specimenID -> individualID through ROSMAP_biospecimen_metadata.csv. There is
    no other identifier on the files.
    """
    if not BIOSPECIMEN.exists():
        sys.exit(f"FATAL: {BIOSPECIMEN} not found")
    with BIOSPECIMEN.open() as handle:
        rows = [
            row
            for row in csv.DictReader(handle)
            if row["assay"] == "rnaSeq" and "monocyte" in (row["cellType"] or "").lower()
        ]
    if not restrict_to_cohort:
        return {row["specimenID"] for row in rows}
    cohort = cohort_individual_ids()
    return {row["specimenID"] for row in rows if row["individualID"] in cohort}


def list_children(syn, parent: str) -> list[dict]:
    """Every file entity directly under `parent`, as {'id', 'name'}."""
    out: list[dict] = []
    for child in syn.getChildren(parent, includeTypes=["file"]):
        out.append({"id": child["id"], "name": child["name"]})
    return out


# ----------------------------------------------------------------------------- provenance


def sha256_of(path: Path, chunk: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def write_provenance(
    directory: Path,
    *,
    dataset: str,
    modality: str,
    source: str,
    notes: str,
    names: list[str],
) -> Path:
    """Emit a PROVENANCE.yaml in the house format used across __datasets/ROSMAP/."""
    import yaml

    entries = []
    for name in sorted(names):
        path = directory / name
        if not path.exists():
            print(f"[provenance] WARNING: {name} absent, omitted from the files list")
            continue
        entries.append(
            {"name": name, "sha256": sha256_of(path), "size": path.stat().st_size}
        )
    payload = {
        "dataset": dataset,
        "cohort": "ROSMAP",
        "modality": modality,
        "channel": "synapse",
        "dua": "DUC",
        "source": source,
        "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "notes": notes,
        "n_files": len(entries),
        "files": entries,
    }
    out = directory / "PROVENANCE.yaml"
    with out.open("w") as handle:
        yaml.safe_dump(payload, handle, sort_keys=False, default_flow_style=False)
    print(f"[provenance] wrote {out} covering {len(entries)} files")
    return out


# ----------------------------------------------------------------------------- targets


def fetch_monocyte_fastq(syn, *, execute: bool, all_specimens: bool) -> None:
    wanted = monocyte_specimens(restrict_to_cohort=not all_specimens)
    children = list_children(syn, MONOCYTE_FASTQ_FOLDER)

    selected = []
    for child in children:
        match = SAMPLE_RE.match(child["name"])
        if match is None:
            print(f"[monocyte] WARNING: unparsed filename {child['name']}, skipped")
            continue
        if match.group(1) in wanted:
            selected.append(child)

    print(
        f"[monocyte] {MONOCYTE_FASTQ_FOLDER} holds {len(children)} FASTQ files; "
        f"{len(selected)} match {len(wanted)} wanted specimens "
        f"({'all 615' if all_specimens else 'cohort subset'})"
    )
    if not selected:
        sys.exit("FATAL: selection is empty, refusing to continue")

    if not execute:
        print("[monocyte] DRY RUN, nothing downloaded. Re-run with --execute.")
        for child in selected[:5]:
            print(f"    would fetch {child['id']}  {child['name']}")
        print(f"    ... and {max(0, len(selected) - 5)} more")
        return

    MONOCYTE_DEST.mkdir(parents=True, exist_ok=True)
    got: list[str] = []
    for index, child in enumerate(selected, start=1):
        entity = syn.get(
            child["id"],
            downloadLocation=str(MONOCYTE_DEST),
            ifcollision="overwrite.local",
        )
        got.append(Path(entity.path).name)
        print(f"[monocyte] {index}/{len(selected)} {Path(entity.path).name}")

    scope = "all 615 specimens" if all_specimens else "the 142 specimens of the 516-donor cohort"
    write_provenance(
        MONOCYTE_DEST,
        dataset="rosmap_monocyte_rnaseq_fastq",
        modality="rnaSeq",
        source=f"{MONOCYTE_PARENT}/{MONOCYTE_FASTQ_FOLDER}",
        notes=(
            "ROSMAP ante-mortem CD14+CD16- blood monocyte bulk RNA-seq, raw paired FASTQ. "
            "syn22024496 carries no expression matrix, so quantification is downstream work. "
            f"Restricted to {scope}. Columns/filenames are specimenIDs of the form Sample_NNN; "
            "join to individualID through ROSMAP_biospecimen_metadata.csv."
        ),
        names=got,
    )


def fetch_rnaseq_assay_metadata(syn, *, execute: bool) -> None:
    print(f"[assay-meta] target {RNASEQ_ASSAY_METADATA} -> {META}")
    print(
        "[assay-meta] NOTE: this directory already carries a PROVENANCE.yaml covering 5 files. "
        "This script writes a sidecar rather than rewriting it, so the existing integrity "
        "record is left untouched. Merge by hand if you want one file."
    )
    if not execute:
        print("[assay-meta] DRY RUN, nothing downloaded. Re-run with --execute.")
        return

    entity = syn.get(
        RNASEQ_ASSAY_METADATA,
        downloadLocation=str(META),
        ifcollision="overwrite.local",
    )
    name = Path(entity.path).name
    path = META / name
    import yaml

    sidecar = META / "PROVENANCE.rnaseq_assay_metadata.yaml"
    with sidecar.open("w") as handle:
        yaml.safe_dump(
            {
                "dataset": "rosmap_assay_rnaseq_metadata",
                "cohort": "ROSMAP",
                "modality": "metadata",
                "channel": "synapse",
                "dua": "DUC",
                "source": RNASEQ_ASSAY_METADATA,
                "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "notes": (
                    "Assay-level RNA-seq table. Sidecar, not merged into the directory's "
                    "PROVENANCE.yaml, so that the existing 5-file integrity record is unchanged."
                ),
                "n_files": 1,
                "files": [
                    {"name": name, "sha256": sha256_of(path), "size": path.stat().st_size}
                ],
            },
            handle,
            sort_keys=False,
            default_flow_style=False,
        )
    print(f"[assay-meta] wrote {sidecar}")


def fetch_snatac_idkey(syn, *, execute: bool) -> None:
    print(f"[snatac-key] targets {', '.join(SNATAC_IDKEY_SYNIDS)} -> {SNATAC_IDKEY_DEST}")
    print(
        "[snatac-key] UNVERIFIED that these carry the D19-NNNNN / 230211Kel_N namespace. "
        "After download, confirm with: grep -c 'D19-' on each file. If the count is zero on "
        "all three, the key is elsewhere and this target is wrong."
    )
    if not execute:
        print("[snatac-key] DRY RUN, nothing downloaded. Re-run with --execute.")
        return

    SNATAC_IDKEY_DEST.mkdir(parents=True, exist_ok=True)
    got: list[str] = []
    for synid in SNATAC_IDKEY_SYNIDS:
        entity = syn.get(
            synid,
            downloadLocation=str(SNATAC_IDKEY_DEST),
            ifcollision="overwrite.local",
        )
        got.append(Path(entity.path).name)
        print(f"[snatac-key] {synid} -> {Path(entity.path).name}")

    write_provenance(
        SNATAC_IDKEY_DEST,
        dataset="rosmap_snatac_epigenome2023_id_key",
        modality="metadata",
        source="; ".join(SNATAC_IDKEY_SYNIDS),
        notes=(
            "MIT_ROSMAP_Multiomics assay/biospecimen/individual metadata, fetched to bridge the "
            "deidentified snATAC fragment filenames (230211Kel_N, D19-NNNNN) to ROSMAP "
            "individualIDs. The fragment .bed.gz themselves came from the public Kellis lab "
            "server https://personal.broadinstitute.org/bjames/AD_snATAC/fragments/ and needed "
            "no credential; only this key is gated."
        ),
        names=got,
    )


# ----------------------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--execute",
        action="store_true",
        help="actually download; without it the script only reports what it would fetch",
    )
    parser.add_argument(
        "--all-specimens",
        action="store_true",
        help="fetch all 615 monocyte specimens instead of the 142 in the model cohort",
    )
    parser.add_argument(
        "--with-assay-metadata",
        action="store_true",
        help="also fetch syn21088596 ROSMAP_assay_RNAseq_metadata.csv",
    )
    parser.add_argument(
        "--with-snatac-idkey",
        action="store_true",
        help="also fetch the MIT_ROSMAP_Multiomics metadata that should key the snATAC fragments",
    )
    parser.add_argument(
        "--skip-monocyte",
        action="store_true",
        help="skip the monocyte FASTQ target",
    )
    args = parser.parse_args()

    token = require_token()
    syn = login(token)

    if not args.skip_monocyte:
        fetch_monocyte_fastq(
            syn, execute=args.execute, all_specimens=args.all_specimens
        )
    if args.with_assay_metadata:
        fetch_rnaseq_assay_metadata(syn, execute=args.execute)
    if args.with_snatac_idkey:
        fetch_snatac_idkey(syn, execute=args.execute)

    if not args.execute:
        print("\nDRY RUN complete. Add --execute to download.")


if __name__ == "__main__":
    main()
