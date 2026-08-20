"""Aggregate salmon transcript quantifications to a gene x sample matrix for the monocyte arms.

WHY A SCRIPT AND NOT tximport. tximport is an R package; this project's pipeline is Python. The
aggregation it performs for the simple case is a sum over the transcripts of a gene, which is what this
does, with the two choices it hides made explicit below rather than inherited.

THE TRANSCRIPT-TO-GENE MAP COMES FROM THE FASTA THE INDEX WAS BUILT FROM, not from the GTF and not from
a package's bundled annotation. `salmon index --gencode` strips the pipe-delimited GENCODE header down
to its first field, so `quant.sf` carries bare versioned transcript ids like `ENST00000456328.2` and
the gene id is no longer in the output. It IS in the FASTA headers, which are
`ENST|ENSG|OTT|OTT|tx-name|gene-symbol|length|biotype|`. Reading the map from that exact file, whose
sha256 is now recorded in the GENCODE raw `PROVENANCE.yaml`, guarantees the map matches the index. A
GTF-derived map would usually agree and would have no guarantee of it.

TWO QUANTITIES ARE WRITTEN, because the right one depends on the analysis and picking silently would
be the kind of hidden choice this project keeps finding.

* **TPM summed per gene.** Within-sample normalised, so it is comparable across samples of different
  depth without further work, which suits a per-donor regression. Summing TPM over a gene's transcripts
  is exact: TPM is additive by construction.
* **NumReads summed per gene.** The raw evidence, needed by any count-based model and by any later
  library-size or batch normalisation. Summing reads over transcripts is also exact.

**Effective-length-aware recomputation is deliberately NOT done.** tximport's `countsFromAbundance`
options rescale counts using a gene-level effective length averaged over transcripts. That is a
MODELLING choice about isoform composition, and adopting it silently would change values without being
recorded anywhere. If a downstream analysis needs it, it should be added explicitly and logged.

BATCH IS NOT CORRECTED HERE. Sequencing batch is confounded with cohort membership (Fisher p < 1e-16)
and the three monocyte designs are all SINGLE-PLATFORM for that reason. Correcting batch inside the
matrix builder would bake an adjustment into an artifact that several arms read differently. The
per-sample mapping rate, which differs by batch, is carried alongside so any arm can condition on it.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
FASTA = Path("/host/milan/tank/Joon/__datasets/reference/GENCODE/gencode.v44.transcripts.fa.gz")
QUANT = ROOT / "outputs/monocyte_quant"
OUTDIR = ROOT / "outputs/monocyte_quant/_matrix"
# A library this shallow cannot support a per-gene measurement. Set two orders of magnitude below
# the observed batch medians (12.5M for batch B, 32.5M for A) so it flags failures, not variation.
MIN_READS = 1_000_000


def transcript_to_gene(fasta: Path) -> pd.DataFrame:
    """{transcript_id -> gene_id, gene_symbol} from the GENCODE FASTA headers.

    Only header lines are parsed, so the 82 MB gzip is streamed rather than decompressed into memory.
    """
    tx, gene, sym = [], [], []
    with gzip.open(fasta, "rt") as fh:
        for line in fh:
            if not line.startswith(">"):
                continue
            f = line[1:].strip().split("|")
            if len(f) < 6:
                raise SystemExit(f"unexpected GENCODE header with {len(f)} fields: {line[:90]}")
            tx.append(f[0]); gene.append(f[1]); sym.append(f[5])
    return pd.DataFrame({"transcript_id": tx, "gene_id": gene, "gene_symbol": sym})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-samples", type=int, default=1,
                    help="refuse to build from fewer than this many completed samples")
    ap.add_argument("--outdir", type=Path, default=OUTDIR)
    args = ap.parse_args()

    t2g = transcript_to_gene(FASTA)
    print(f"transcript-to-gene map: {len(t2g)} transcripts, {t2g.gene_id.nunique()} genes, "
          f"{t2g.gene_symbol.nunique()} symbols")
    tx2g = dict(zip(t2g.transcript_id, t2g.gene_id))

    quants = sorted(QUANT.glob("Sample_*/quant.sf"))
    if len(quants) < args.min_samples:
        raise SystemExit(f"only {len(quants)} samples quantified, below --min-samples {args.min_samples}")
    print(f"samples with a quant.sf: {len(quants)}")

    tpm_cols: dict[str, pd.Series] = {}
    cnt_cols: dict[str, pd.Series] = {}
    qc_rows = []
    order: list[str] | None = None
    for q in quants:
        sample = q.parent.name
        df = pd.read_csv(q, sep="\t")
        if order is None:
            order = list(df["Name"])
            missing = [t for t in order if t not in tx2g]
            if missing:
                raise SystemExit(
                    f"{len(missing)} transcripts in {sample} are absent from the FASTA map "
                    f"(e.g. {missing[:3]}). The map and the index disagree; do not aggregate."
                )
        elif list(df["Name"]) != order:
            raise SystemExit(
                f"{sample} lists transcripts in a different order or set than the first sample. "
                "Aligning by position would silently mix genes; fix the inputs."
            )
        g = df["Name"].map(tx2g)
        tpm_cols[sample] = df.groupby(g)["TPM"].sum()
        cnt_cols[sample] = df.groupby(g)["NumReads"].sum()

        meta = q.parent / "aux_info/meta_info.json"
        m = json.loads(meta.read_text()) if meta.exists() else {}
        qc_rows.append({"sample": sample,
                        "percent_mapped": m.get("percent_mapped"),
                        "num_processed": m.get("num_processed"),
                        "library_types": ",".join(m.get("library_types", []) or []),
                        "total_tpm": float(df["TPM"].sum()),
                        "total_reads_assigned": float(df["NumReads"].sum())})

    tpm = pd.DataFrame(tpm_cols)
    cnt = pd.DataFrame(cnt_cols)
    qc = pd.DataFrame(qc_rows).set_index("sample")

    # TPM sums to 1e6 per sample by construction. If it does not, the file is truncated or the
    # aggregation dropped rows, and every downstream normalisation would inherit the error silently.
    off = (qc["total_tpm"] - 1e6).abs()
    if (off > 1.0).any():
        bad = qc.index[off > 1.0].tolist()
        raise SystemExit(f"TPM does not sum to 1e6 in {len(bad)} samples (e.g. {bad[:3]}); "
                         "the quantification or the aggregation is incomplete.")
    print(f"TPM sums to 1e6 in all {len(qc)} samples (max deviation {off.max():.4f})")

    args.outdir.mkdir(parents=True, exist_ok=True)
    tpm.to_parquet(args.outdir / "gene_tpm.parquet")
    cnt.to_parquet(args.outdir / "gene_counts.parquet")
    t2g.drop_duplicates("gene_id")[["gene_id", "gene_symbol"]].to_csv(
        args.outdir / "gene_id_to_symbol.csv", index=False)

    # GENE DETECTION IS THE QC DISCRIMINATOR, AND READ DEPTH IS WHAT DRIVES IT. Measured on the first
    # 72 samples: Spearman(genes_detected, num_processed) = +0.13, and Spearman with percent_mapped is
    # NEGATIVE at -0.28, because batch A maps better while detecting no more genes. So a mapping-rate
    # filter would be the wrong instrument and would pass a failed library: Sample_053 has a normal
    # 47.4 percent mapping rate and only 50,064 reads, 250x below its batch median, detecting 4,252
    # genes against a median of 27,770. Flag on DEPTH.
    nz = (tpm > 0).sum(0)
    qc["genes_detected"] = nz
    qc["depth_flag"] = qc["num_processed"].astype(float) < MIN_READS
    n_flag = int(qc["depth_flag"].sum())
    if n_flag:
        print(f"\nDEPTH-FLAGGED samples (< {MIN_READS:,} reads), excluded by NO arm here but recorded "
              f"so every arm can drop them explicitly: {n_flag}")
        for s, r in qc[qc["depth_flag"]].iterrows():
            print(f"    {s}: {int(float(r['num_processed'])):,} reads, {int(r['genes_detected'])} genes, "
                  f"{float(r['percent_mapped']):.1f}% mapped")

    # WRITTEN HERE, after `genes_detected` and `depth_flag` exist. Writing it earlier produced a
    # sample_qc.csv missing exactly the two columns an arm needs to exclude a failed library.
    qc.to_csv(args.outdir / "sample_qc.csv")

    print(f"\ngene x sample matrix: {tpm.shape[0]} genes x {tpm.shape[1]} samples")
    print(f"  genes with nonzero TPM per sample: median {int(nz.median())}, "
          f"range {int(nz.min())} to {int(nz.max())}")
    print(f"  mapping rate: median {qc['percent_mapped'].median():.2f}%, "
          f"range {qc['percent_mapped'].min():.2f} to {qc['percent_mapped'].max():.2f}")
    print(f"\nwrote {args.outdir}/gene_tpm.parquet, gene_counts.parquet, sample_qc.csv, "
          "gene_id_to_symbol.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
