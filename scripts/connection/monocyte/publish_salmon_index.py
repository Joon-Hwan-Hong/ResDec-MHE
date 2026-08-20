"""Publish the salmon k=31 decoy-aware index into the shared content-addressed store.

WHY THIS EXISTS. The index was built into `.scratchpad/monocyte/bench/idx/salmon_k31` while the
quantifier comparison was still deciding which tool to use. That was the right place for a candidate
and the wrong place for the thing every monocyte expression value is now derived from: it is a
DURABLE REFERENCE ARTIFACT, it took 10.3 hours of CPU to build, and nothing outside this project
could find it or verify it there.

WHAT MAKES IT ADDRESSABLE, AND WHAT HAD TO BE FIXED FIRST. The store addresses an artifact by a
Merkle fold over its INPUTS' content digests, not over its own bytes and never over a name. Those
digests come from each raw dataset's `PROVENANCE.yaml` `files:` records. `gencode.v44.transcripts.fa.gz`
was fetched on 2026-08-19 and never recorded there, so the fold could not be computed at all:
`dataset_identity` fails loud on a name it cannot find, which is precisely the "the dataset was
repointed at something I cannot see" case. That record was added 2026-08-20 with a verified sha256
before this script could run.

NARROWED LEAVES, DELIBERATELY. Both sources are declared with an explicit `files=[...]` narrowing to
the ONE file each that the index actually consumed. The alternative, a whole-dataset leaf, would
re-address this index whenever an unrelated sibling changed, for example if the HGNC symbol map were
refreshed. The narrowing is what makes the address mean "built from these bytes" rather than "built
while that directory happened to look like this".

THE GENTROME IS NOT PUBLISHED, ON PURPOSE. It is a plain byte concatenation of the two source files,
verified exact (82,601,810 + 844,691,642 = 927,293,452, matching the file on disk). Storing a second
copy of a GB that is fully determined by two already-addressed inputs plus one documented `cat` buys
nothing. `decoys.txt` IS published despite being regenerable, because it is 2 KB and it pins the
decoy SET, which is the one part of the recipe a reader would otherwise have to trust rather than
check.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO = Path("/host/milan/tank/Joon/proj_ml_snrna")
sys.path.insert(0, str(REPO))

from src.data import processed_store  # noqa: E402

CASTORE = Path("/host/milan/tank/Joon/__datasets/__lib/castore")
sys.path.insert(0, str(CASTORE))
from castore.source_identity import dataset_identity  # noqa: E402

REF = Path("/host/milan/tank/Joon/__datasets/reference")
GENCODE_PROV = REF / "GENCODE" / "PROVENANCE.yaml"
GRCH38_PROV = REF / "GRCh38" / "PROVENANCE.yaml"
TRANSCRIPTS = "gencode.v44.transcripts.fa.gz"
GENOME = "GRCh38.primary_assembly.genome.fa.gz"

IDX = REPO / ".scratchpad/monocyte/bench/idx/salmon_k31"
DECOYS = REPO / ".scratchpad/monocyte/bench/idx/decoys.txt"
SALMON = Path(
    "/host/milan/tank/Joon/__external_programs/rnaseq_quant/"
    "salmon-latest_linux_x86_64/bin/salmon"
)


def salmon_version() -> str:
    """The tool version, read from the binary rather than copied from a note.

    A version in a comment records what someone believed when they wrote it. Folding a version the
    binary itself reports means a swapped binary re-addresses instead of silently reusing the old
    address for a differently-built index.
    """
    out = subprocess.run([str(SALMON), "--version"], capture_output=True, text=True, check=True)
    return out.stdout.strip().split()[-1]


def main() -> int:
    if not IDX.is_dir():
        raise SystemExit(f"index not found at {IDX}")

    files = sorted(p for p in IDX.iterdir() if p.is_file())
    if not files:
        raise SystemExit(f"{IDX} holds no files")

    # The index's own recorded build parameters, read from the artifact rather than restated. If
    # salmon's info.json disagrees with what this script claims, the claim is the thing that is wrong.
    info = json.loads((IDX / "info.json").read_text())
    k_from_index = info.get("k")
    if k_from_index != 31:
        raise SystemExit(
            f"info.json reports k={k_from_index}, not 31. This script publishes the k=31 index; "
            "publishing a different one under this recipe name would make the name a lie."
        )
    if not info.get("DecoySeq", info.get("num_decoys", 0)):
        # Not fatal on its own: older salmon writes the decoy count under different keys. Fall back
        # to the decoy list, which is the input that determined it.
        n_decoys = sum(1 for _ in DECOYS.read_text().splitlines() if _.strip())
    else:
        n_decoys = info.get("DecoySeq") or info.get("num_decoys")
    if not n_decoys:
        raise SystemExit(
            "no decoy sequences resolvable from either info.json or decoys.txt. A decoy-aware "
            "index with zero decoys is not decoy-aware, and selective alignment would behave "
            "differently than every downstream statement assumes."
        )

    digests = {
        "gencode_v44": dataset_identity(GENCODE_PROV, files=[TRANSCRIPTS]),
        "grch38_primary": dataset_identity(GRCH38_PROV, files=[GENOME]),
    }
    print("source Merkle leaves (narrowed to the consumed file):")
    for k, v in digests.items():
        print(f"  {k:16s} {v}")

    config = {
        "producer": "scripts/connection/monocyte/publish_salmon_index.py",
        "tool": "salmon index",
        "k": 31,
        "decoy_aware": True,
        "n_decoy_sequences": int(n_decoys),
        "gencode_flag": True,
        "gentrome": f"cat {TRANSCRIPTS} {GENOME} (plain concatenation, byte-exact)",
        "transcript_records": 252835,
        "index_seq_hash": info.get("SeqHash"),
        "index_name_hash": info.get("NameHash"),
        "purpose": "quantification of ROSMAP ante-mortem CD14+ monocyte bulk RNA-seq",
    }

    art = processed_store.write(
        [*files, DECOYS],
        scope="_reference",
        recipe="salmon_index_gencode_v44_k31_decoy",
        config=config,
        source_datasets=digests,
        tool_versions={"salmon": salmon_version()},
        role="rnaseq_quantification_index",
    )
    print(f"\npublished -> {art.path if hasattr(art, 'path') else art}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
