"""Four analyses that produced reported numbers and had no Methods, and one missing accession.

Each fact below was read out of code or an artifact this turn, not inferred.

THE BULK BRAIN ARM. The Results compare brain and blood on future decline at r 0.3359 against
0.3071. Nothing in the Methods said what the brain assay is and the availability section listed no
accession for it. It is ROSMAP bulk dorsolateral prefrontal cortex RNA sequencing, distributed as
gene-level FPKM at Synapse syn3505720 (`__datasets/DATASETS.md:106`), a different assay from the
single nuclei this study models. `prognostic_one_outcome.json` gives its 22,985 features, and the
producer applies the same cross-validated ridge and the same training-donor-only detection and
variance filter as every circulating arm.

THE EIGHT ATTRIBUTION METHODS. The Results say a leading cell type was recovered "in seven of the
eight attribution methods here" and the Methods named one. `method_registry.py:128-131` spells all
eight: IG, GradientSHAP, SmoothGrad, AttnLRP, GMAR, GAF AF, GAF AGF and GAF GF. Wasserstein and
LOCO sit in the same tuple and are not attribution.

THE THIRTY REGION-METHOD CELLS. `transport_per_celltype_contribution.py:68-69` sets METHODS to the
three gradient scorers and REGIONS to the ten SEA-AD regions, so the thirty are 3 x 10 and not the
eight methods above. The artifact's own bounds string says the thirty are not independent and that
the positive count is a consistency measure rather than a test; the Methods now says so too.

SEA-AD FEATURE CONSTRUCTION. The Methods described the transfer outcome, the null, the
recalibration and the concordance floor, and never said how SEA-AD nuclei became features.
`reannotate_seaad.py` runs the same mapper against the same reference and configuration that
produced the ROSMAP labels, and `reannotation_preflight.json` records 0.99485 agreement with the
deployed labels over twenty thousand ROSMAP nuclei. `build_seaad_pseudobulk.py` reproduces the
ROSMAP recipe, and all ten regional manifests report the full 4,785-gene panel present with no
unjoined nucleus.

RUN: .venv/bin/python scripts/audit/apply_methods_gaps.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))

from docx_lib import Docx, _text  # noqa: E402

DOC = ROOT / "docs/manuscript/manuscript.docx"
RIS = ROOT / "docs/manuscript/references.ris"
SOURCES = ROOT / "docs/manuscript/number_sources.json"
LEDGER = ROOT / "docs/manuscript/number_ledger.json"

NEW_SOURCES = {
    "22985": {
        "artifact": "outputs/canonical/modalities_snapshot/prognostic_one_outcome.json",
        "key": ["bulk_brain", "n_feat"],
        "note": "bulk brain genes surviving the training-donor-only detection and variance filter",
    },
    "0.99485": {
        "artifact": "outputs/replication/provenance/reannotation_preflight.json",
        "key": ["overall_agreement"],
        "note": "share of sampled ROSMAP nuclei the re-run mapper returns the deployed label for",
    },
}

EDITS = [
    # ---- The bulk brain comparator ------------------------------------------------------------
    ("Four circulating assays and one cell-type-specific assay were matched",
     "No assay was pre-specified, so these analyses are exploratory apart from the one molecule "
     "the Results name as nominated in the literature beforehand.",
     "No assay was pre-specified, so these analyses are exploratory apart from the one molecule "
     "the Results name as nominated in the literature beforehand. The brain comparator in the "
     "decline analysis is ROSMAP bulk dorsolateral prefrontal cortex RNA sequencing, distributed "
     "as gene-level expression and a different assay from the single nuclei modelled here. It was "
     "fitted by the same ridge on the same folds, over the 22,985 genes passing the same "
     "training-donor-only detection and variance filter, and on the donors held out of the "
     "modelling cohort rather than inside it."),

    # ---- Its accession ------------------------------------------------------------------------
    ("Clinical, neuropathological and biospecimen tables come from Synapse",
     "Each of these requires a data-use certificate through the AD Knowledge Portal.",
     "Bulk dorsolateral prefrontal cortex RNA sequencing, the brain comparator in the decline "
     "analysis, is at syn3505720. Each of these requires a data-use certificate through the AD "
     "Knowledge Portal."),

    # ---- The eight attribution methods ---------------------------------------------------------
    ("The default reference is a vector of zeros",
     "A gene was counted as sex-linked when the GENCODE annotation used for the monocyte "
     "quantification placed it on the Y chromosome alone, and the X-inactivation pair was counted "
     "with it.",
     "A gene was counted as sex-linked when the GENCODE annotation used for the monocyte "
     "quantification placed it on the Y chromosome alone, and the X-inactivation pair was counted "
     "with it. Eight attribution methods were run and are reported where the Results count them: "
     "integrated gradients, GradientSHAP and SmoothGrad on the input, and five readouts of the "
     "model's own attention, being attention-aware layer-wise relevance propagation, a "
     "gradient-weighted attention rollout, and three gradient-weighted attention flows. "
     "Integrated gradients is the deployed scorer and every gene list reported comes from it."),

    # ---- The thirty region-method cells --------------------------------------------------------
    ("Attribution concordance between cohorts is reported as a margin over a floor",
     "The margin was recomputed under both attribution reference points, since the zero reference "
     "makes attribution magnitude a function of expression magnitude, and abundance is conserved "
     "across cortical regions well enough that such a ranking travels on its own.",
     "The margin was recomputed under both attribution reference points, since the zero reference "
     "makes attribution magnitude a function of expression magnitude, and abundance is conserved "
     "across cortical regions well enough that such a ranking travels on its own. That margin is "
     "then decomposed per cell type over the three gradient scorers and the ten regions, which is "
     "thirty cells. They are not independent, since the ten regions are ten tissues from one set "
     "of donors and the three scorers are variants of one gradient family, so how many of the "
     "thirty are positive is a consistency measure and not a test."),

    # ---- SEA-AD feature construction -----------------------------------------------------------
    ("External validation used the SEA-AD cohort",
     "The negative control trains the same architecture on shuffled ROSMAP scores and transports "
     "that, so control and arm differ only in the correspondence between expression and outcome.",
     "The negative control trains the same architecture on shuffled ROSMAP scores and transports "
     "that, so control and arm differ only in the correspondence between expression and outcome. "
     "SEA-AD nuclei reach the model the way ROSMAP's do. They were assigned to the same "
     "supercluster vocabulary by the same mapper against the same reference and the same "
     "configuration that produced the deployed ROSMAP labels, and re-running that configuration "
     "over twenty thousand ROSMAP nuclei returned the deployed label for 0.99485 of them. "
     "Pseudobulk then follows the recipe above: the fixed gene panel is applied before "
     "normalisation, so the per-nucleus denominator is the panel's own sum, and the mean is taken "
     "over a donor's nuclei of each type. The panel is the file the model was trained on, checked "
     "element by element for order, and every one of its genes is present in all ten regions."),
]


def find(doc: Docx, fragment: str) -> int:
    hits = [i for i, p in enumerate(doc.paras) if fragment in _text(p)]
    if len(hits) != 1:
        raise RuntimeError(f"{fragment!r} identifies {len(hits)} paragraphs, not one")
    return hits[0]


def main() -> None:
    was = {p: p.read_bytes() for p in (SOURCES, LEDGER, RIS)}
    src = json.loads(SOURCES.read_text())
    for tok, entry in NEW_SOURCES.items():
        if tok in src:
            raise RuntimeError(f"{tok} is already declared; the ledger is value-keyed")
        src[tok] = entry
    SOURCES.write_text(json.dumps(src, indent=1, ensure_ascii=False) + "\n")

    try:
        r = subprocess.run([sys.executable, str(ROOT / "scripts/manuscript/build_number_ledger.py"),
                            "--write"], capture_output=True, text=True, cwd=ROOT)
        if r.returncode != 0:
            raise RuntimeError(f"the ledger rebuild failed:\n{r.stdout}\n{r.stderr}")

        doc = Docx(DOC)
        for fragment, old, new in EDITS:
            i = find(doc, fragment)
            doc.edit(i, old, new)
            print(f"  [{i:3d}] {fragment[:52]}")
        doc.save()
    except Exception:
        for p, b in was.items():
            p.write_bytes(b)
        print("  refused; sources, ledger and references.ris restored")
        raise
    print(f"[SAVED] {DOC.relative_to(ROOT)}  ({len(EDITS)} edits)")


if __name__ == "__main__":
    main()
