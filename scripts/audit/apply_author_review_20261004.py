"""Build a guarded author-review candidate; never write the canonical manuscript.

Operations are paragraph-local on the author's native Word package. The body is
not rebuilt, so its bibliography SDT, fields, images and author formatting survive.
--text-only stages the scientific prose while figure contracts are being finalized.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import re
import sys
from collections import Counter
from pathlib import Path

from lxml import etree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))
from docx_lib import Docx, EditRefused, W, _style, _text
from edit_gate import preview
from review import callout_spans, review

MASTER = ROOT / "docs/manuscript/manuscript.docx"
BASELINE = "5d92a1eebeca1165e5f73fa852220255654b7bb24608a4543aa2c5883d3dd77a"
WORK = ROOT / ".scratchpad/author_review_apply_20261004"
MANIFEST = ROOT / "outputs/canonical/manuscript_figures/panel_caption_source_map.json"
M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"
R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
WP = "{http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing}"
TITLE = "Cell-type-resolved post-mortem brain gene expression and ante-mortem blood profiles predict cognition and cognitive resilience"
METHODS = [
    "Cohorts, gene expression and cognitive outcomes",
    "Tissue prediction and statistical evaluation",
    "External cohort and longitudinal tissue analyses",
    "Cell-population expression dependence and attribution",
    "Expression associations with pathology and cognition",
    "Molecular assays and cross-tissue comparisons",
    "Longitudinal and clinical assay comparisons",
    "Blood and brain-protein inputs to prediction models",
    "Data access, software and reproducibility",
]
GROUPS = {
    0: [86, 93, 97], 1: [105, 114, 117, 119, 122, 125],
    2: [127, 130, 132], 3: [135, 142, 145, 148, 153, 155],
    4: [159, 168, 172], 5: [176, 183], 6: [191],
    7: [199, 202], 8: [204],
}
ABSTRACT = (
    "Cognition varies among people carrying Alzheimer's disease pathology. We compared the brain cell populations "
    "used by a predictor of cognition with populations showing gene-expression associations involving pathology and "
    "cognition, and evaluated molecular measurements collected during life. Across 516 donors of the Religious Orders "
    "Study and Rush Memory and Aging Project (ROSMAP), the ResDec-MHE predictor combined cell-type gene expression, "
    "pathology and donor metadata to predict global cognition at nested pooled R2 0.4266. Expression zeroing placed "
    "a sparse population expressing SST, NPY and NOS1 among the leading three in five training seeds. A consensus "
    "of partial association, mediation and interaction analyses identified seven neuronal populations against a "
    "sampling-depth-preserving comparison. The combined predictor ranked donors in the independent Seattle "
    "Alzheimer's Disease Brain Cell Atlas (SEA-AD), and the tabular predictor ranked donors in PsychAD's Mount Sinai "
    "cohort. Blood measurements included serum metabolome, lipidome and oxylipin panels, plasma proteins and monocyte "
    "RNA. The serum metabolome predicted cognitive resilience, cognition after adjustment for measured neuropathologies, "
    "at r 0.3897 in 194 held-out donors. Its level-trained score had an unadjusted correlation of 0.2380 with "
    "endpoint-excluded cognitive change from the draw onward in 86 held-out donors. Separate analyses adjusting for "
    "cognition at draw and donor characteristics did not detect serum associations with subsequent slope or dementia "
    "conversion. Adding serum to cognition measured at the draw increased level-prediction correlation by 0.0002. "
    "Predictive dependence and expression associations involving pathology and cognition nominated different "
    "neuronal populations, and serum predicted pathology-adjusted cognitive level."
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def xml(node):
    return etree.tostring(node, method="c14n").decode()


def refresh(doc):
    doc.paras = list(doc.doc.iter(W + "p"))


def native(doc):
    citations = [p for p in doc.doc.iter(W + "sdt")
                 if p.find(W + "sdtPr/" + W + "citation") is not None]
    bibliography = [p for p in doc.doc.iter(W + "sdt")
                    if p.find(W + "sdtPr/" + W + "bibliography") is not None]
    fields = Counter((n.text or "").strip() for n in doc.doc.iter(W + "instrText"))
    return {
        "citations": Counter(xml(p) for p in citations),
        "bibliography": [xml(p) for p in bibliography],
        "noncitation_sdts": [xml(p) for p in doc.doc.iter(W + "sdt")
                             if p.find(W + "sdtPr/" + W + "citation") is None],
        "fields": fields,
        "math": [xml(p) for p in doc.doc.iter(M + "oMath")],
        "hyperlinks": [xml(p) for p in doc.doc.iter(W + "hyperlink")],
        "drawings": [xml(p) for p in doc.doc.iter(W + "drawing")],
        "drawing_layout": [drawing_layout(p) for p in doc.doc.iter(W + "drawing")],
        "sources": doc.payload["customXml/item1.xml"],
    }


def drawing_layout(node):
    clone = copy.deepcopy(node)
    for extent in list(clone.iter(WP + "extent")) + list(clone.iter(A + "ext")):
        if "cy" in extent.attrib:
            extent.set("cy", "HEIGHT")
    return xml(clone)


def index(doc, node):
    return doc.paras.index(node)


def edit(doc, node, old, new, changes, label):
    if old == new:
        return
    # Native fields and equations are asserted independently before/after all edits.
    doc.edit(index(doc, node), old, new, allow_restyle=True)
    changes.append({"job": label, "old": old, "new": new})


def rewrite_plain(node, text):
    if list(node.iter(W + "sdt")) or list(node.iter(M + "oMath")) or list(node.iter(W + "hyperlink")):
        raise ValueError("A whole-prose rewrite would discard protected native content")
    donor = next(node.iter(W + "r"), None)
    properties = copy.deepcopy(donor.find(W + "rPr")) if donor is not None and donor.find(W + "rPr") is not None else etree.Element(W + "rPr")
    for tag in ("b", "i", "vertAlign"):
        for child in properties.findall(W + tag):
            properties.remove(child)
    for child in list(node):
        if child.tag != W + "pPr":
            node.remove(child)
    cuts = {0, len(text)}
    spans = [(a, b, "bold") for a, b in callout_spans(text)]
    spans += [(m.start(), m.end(), "italic") for m in re.finditer(r"\b(?:SST|NPY|NOS1|CSF1R)\b", text)]
    spans += [(m.start(1), m.end(1), "superscript") for m in re.finditer(r"\bR(2)\b", text)]
    for a, b, _ in spans:
        cuts.update((a, b))
    points = sorted(cuts)
    for a, b in itertools.pairwise(points):
        run = etree.SubElement(node, W + "r")
        rp = copy.deepcopy(properties)
        for kind in {kind for start, end, kind in spans if start <= a and b <= end}:
            if kind == "superscript":
                etree.SubElement(rp, W + "vertAlign").set(W + "val", kind)
            else:
                etree.SubElement(rp, W + ("b" if kind == "bold" else "i"))
        if len(rp) or rp.attrib:
            run.append(rp)
        value = etree.SubElement(run, W + "t")
        value.text = text[a:b]
        value.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")


def add_after(doc, anchor, text):
    location = doc.add_paragraph("BodyText", text, after=index(doc, anchor))
    node = doc.paras[location]
    # The first BodyText donor is an author affiliation; use the local scientific
    # paragraph's properties, not front-matter spacing/indentation.
    pp = node.find(W + "pPr")
    node.remove(pp)
    node.insert(0, copy.deepcopy(anchor.find(W + "pPr")))
    donor = anchor.find(W + "r/" + W + "rPr")
    if donor is not None:
        node.find(W + "r").insert(0, copy.deepcopy(donor))
    rewrite_plain(node, text)
    return node


def heading(node, text, template):
    rewrite_plain(node, text)
    old = node.find(W + "pPr")
    if old is not None:
        node.remove(old)
    node.insert(0, copy.deepcopy(template.find(W + "pPr")))


def assemble(doc, *, text_only, manifest_path=MANIFEST):
    body = doc.doc.find(W + "body")
    source = body.findall(W + "p")
    if len(source) != 269 or _text(source[84]) != "Methods" or _text(source[211]) != "Supplementary results":
        raise ValueError("Author-baseline paragraph anchors do not match")
    before = native(doc)
    protected_front = [xml(p) for p in source[1:13]]
    changes = []
    edit(doc, source[0], _text(source[0]), TITLE, changes, "approved title")
    rewrite_plain(source[14], ABSTRACT)
    changes.append({"job": "neuronal comparison in Abstract", "new": ABSTRACT})
    edit(doc, source[17],
         "We asked which cell populations a model of cognition depends on, which populations show expression associations involving pathology and cognition, and whether serum collected during life predicts pathology-adjusted cognition.",
         "We compared the brain cell populations used in cognitive prediction with populations showing gene-expression associations involving pathology and cognition, and asked whether blood collected during life predicts pathology-adjusted cognition.",
         changes, "Introduction scientific question")
    edit(doc, source[20],
         "A population associated with an outcome and a population used by a predictor answer different questions. Prediction and explanation have distinct criteria",
         "Predictive dependence measures the contribution of cell-type expression to model accuracy; expression association analyses estimate relationships among genes, pathology and cognition",
         changes, "Introduction neuronal comparison")
    edit(doc, source[22],
         "We evaluated prediction, expression zeroing and a mixed-method association consensus, then assessed transport to the independent",
         "We compared cell-population expression dependence with a mixed-method gene-expression association consensus, then assessed prediction transport to the independent",
         changes, "Introduction overview")
    edit(doc, source[106], "Prediction runs in two parts, a tabular base and a deep residual encoder.",
         "The ResDec-MHE tissue predictor combines a tabular base with a deep residual encoder.",
         changes, "model identity")
    edit(doc, source[167],
         "Each returns one p for each of the 148,335 cell-type by gene pairs, and the four were combined using two published procedures implemented here and cross-checked against their reference R packages.",
         "The four method-result columns covered 148,335 cell-type by gene pairs. Available-method counts were recorded before missing method p-values were filled with 0.5. The stored values were combined using two published procedures implemented here and cross-checked against their reference R packages.",
         changes, "historical association coverage and fill")
    edit(doc, source[195],
         "Four recorded operating points targeted sensitivity or specificity; the reported point had the highest observed enrichment among them.",
         "Four recorded operating points targeted sensitivity or specificity at eighty or ninety percent; the reported point had the highest observed enrichment among them.",
         changes, "operating point target settings")

    old_headings = {_text(source[p]): METHODS[g] for g, ps in GROUPS.items() for p in ps}
    retained = {85: 0, 104: 1, 127: 2, 134: 3, 158: 4, 175: 5, 191: 6, 198: 7, 204: 8}
    heading_template = copy.deepcopy(source[85])
    for p, group in retained.items():
        heading(source[p], METHODS[group], heading_template)
    for ps in GROUPS.values():
        for p in ps:
            if p not in retained:
                source[p].getparent().remove(source[p])
    source[103].getparent().remove(source[103])
    source[133].addnext(source[103])
    refresh(doc)
    for p, node in enumerate(source):
        if node.getparent() is None or p in retained:
            continue
        for old, new in old_headings.items():
            token = "Methods, " + old
            if token in _text(node):
                destination = new
                if p in (67, 70, 72) and old == "Ante-mortem assays and clinical analyses":
                    destination = METHODS[6]
                if p == 221 and old == "Transfer to the SEA-AD cohort":
                    destination = METHODS[3]
                if p == 35 and old == "Outcome variables and the resilience target":
                    destination = METHODS[2]
                edit(doc, node, token, "Methods, " + destination, changes, f"Methods pointer P{p}")
        if "Supplementary results" in _text(node):
            edit(doc, node, "Supplementary results", "Supplementary Notes", changes, f"Notes pointer P{p}")

    add_after(doc, source[112],
              "The pooled nested estimate concatenated 1,032 out-of-fold prediction rows from the two technical initializations of the same 516 donors. Each donor contributed one prediction per initialization.")
    add_after(doc, source[196],
              "The two-stage serum comparison fitted 238 modelling-cohort donors and scored 186 donors outside that cohort. The targeted brain-protein comparison fitted 256 and scored 333 donors.")
    add_after(doc, source[224],
              "In the held-out two-stage level comparisons, the corresponding cognition-alone and two-stage correlations were 0.5048 and 0.5050 for serum, and 0.6789 and 0.6900 for SRM brain proteins. The serum and SRM scoring sets contained 186 and 333 donors respectively; their fitting counts were 238 and 256 (Fig. 6D).")

    # Reparent the procedure, keeping all result values in its original Note.
    pathway = ("Which metabolites carry the serum association with cognitive resilience was asked separately, by fitting each of the assay's own pathway groupings as its own predictor and comparing it against random sets of metabolites of the same size. ")
    edit(doc, source[227], pathway, "", changes, "pathway procedure to Methods")
    add_after(doc, source[189],
              "Each vendor-defined pathway grouping was also fitted as its own predictor of cognitive resilience and compared with random metabolite sets of the same size, drawn from the full panel after training-only preprocessing. The observed grouping's selected ridge penalty was held fixed in its random-set fits. Family-wise comparisons standardized each control draw against that grouping's other draws and used the across-group maxima or minima as the reference for the observed strongest or weakest grouping.")
    add_after(doc, source[188],
              "Brain-protein predictions were also stratified by diagnosis at death or by the longitudinal diagnosis at the visit nearest three years before death, accepting that visit if at least one year earlier. Diagnosis code one denoted cognitive normality, two or three mild cognitive impairment, and four or above dementia. Correlations were scored within each stratum; strata with fewer than twenty-five donors were not scored.")
    add_after(doc, source[203],
              "Multilayer score integration used cached tissue predictions and assay-specific out-of-fold ridge scores. On complete-case donors, a linear least-squares combiner was fitted on the other frozen folds' scores and applied to the scoring fold, with its correlation compared against the best single layer on those same donors. A separate one-factor latent model standardized observed layer scores on training donors and used expectation-maximization to fit loadings and noise over observed entries. Held-out latent scores were inferred from available layers, with factor orientation set by its correlation with the training target. Its best single layer was chosen by correlation on that layer's available donors, and the increment was evaluated where both scores were defined. Donor bootstrap samples supplied the stored increment intervals.")
    add_after(doc, source[193],
              "The draw-to-death analysis fitted a separate serum ridge over 441 eligible donors using five folds. A single pathology-adjusted target vector was first constructed by fitting the pathology regression on each fold's training donors and assigning its residuals to that fold's scoring donors. Ridge training and scoring reused the corresponding entries of this cross-fitted target vector on the same five folds. Feature preprocessing used each ridge fold's training donors. The ridge penalty was selected by inner cross-validation on the first fold's training donors and reused across folds. Draw-to-death dependence was assessed by ordinary least squares of the pathology-adjusted cognitive target on out-of-fold prediction, draw-to-death interval and their product. Prediction and interval were each standardized before forming the product. Covariate comparisons additionally included standardized age at death and global pathology, with each covariate's product with the standardized prediction. Interval thirds were descriptive displays. For repeated plasma draws, the same fitted score was applied at each donor's first and last visits and the two scores were correlated.")

    edit(doc, source[221], "Median-centred expression profiles agreed across ROSMAP and SEA-AD at Spearman 0.74 to 0.96, with the sparse population at 0.87.",
         "After gene-wise centering across the present populations, expression profiles agreed between ROSMAP and SEA-AD at median regional Spearman correlations of 0.74 to 0.96, with the sparse SST- and NPY-expressing population at 0.87.",
         changes, "profile summary precision")
    add_after(doc, source[45],
              "Cohort-average cell-type gene-expression profiles agreed between ROSMAP and SEA-AD at median regional Spearman correlations of 0.74 to 0.96, with the sparse SST- and NPY-expressing population at 0.87. Profiles were centered gene by gene across the cell-type roster (Methods, Cell-population expression dependence and attribution).")
    edit(doc, source[156],
         "The first is what each cell type's pseudobulk row contains, correlated between cohorts per cell type after centring each row on the roster mean, so that agreement about which cell types are abundant cannot count as agreement about content.",
         "The first compares each cell type's mean pseudobulk profile, averaged over donors carrying that type within ROSMAP and each SEA-AD region. Gene-wise means over the sixteen present populations were subtracted within each cohort. The centered profiles were correlated across genes by Spearman correlation, with the median over regions reported per cell type.",
         changes, "profile averaging and centering procedure")
    add_after(doc, source[58],
              "In a separate out-of-fold analysis of 441 donors with resolved timing, serum prediction of pathology-adjusted cognitive level weakened with longer draw-to-death intervals: the standardized prediction-by-interval coefficient was -0.1198, p 0.0104 (Fig. S3C; Methods, Longitudinal and clinical assay comparisons).")

    if not text_only:
        edit(doc, source[51], "(Fig. 4B)", "(Fig. 4B; Fig. S6B)", changes, "selected gene evidence destination")
        edit(doc, source[53], "; Fig. S6B", "", changes, "regional matrix now in main Figure 4D")
        add_after(doc, source[96],
                  "The native-annotation mixture display used the existing cell-class fractions from all nuclei in each RNA-input resource. Its unit was an assigned population within a source component. DLPFC classes were grouped as neuronal, glial plus immune, and vascular niche; multiregion classes combined excitatory and inhibitory neurons, astrocytes, oligodendrocytes, precursors and microglial/immune cells, and vascular cells into those three groups. Fractions were aggregated without renormalization (Fig. S2D).")
        add_after(doc, source[171],
                  "The gene-by-method display selected the two pairs with the lowest stored robust-rank-aggregation p in each of the seven supported neuronal populations, breaking ties by gene name, and two pairs from the sparse SST- and NPY-expressing population as comparators. The four stored method p-values were shown on a shared minus-log10 scale, with stored consensus Storey q displayed separately. The complete gene table was retained (Fig. S6B).")
        add_after(doc, source[268],
                  "Supplementary Table 9 | Complete gene–cell-type association results and method coverage. The source vocabulary covers 31 populations and 148,335 tested pairs. The four stored method p-values identify partial association, mediation, product-term interaction and inter-quantile regression. Robust rank aggregation (primary) and the Cauchy combination test (secondary) provide combination p-values and Storey q-values computed over the full pair family. Available-method counts precede the historical 0.5 fill for missing method p-values; support counts identify stored p below 0.10. Source labels and the full-precision CSV companion are retained.")

    # Caption/asset replacement waits for the final owner interface.
    if not text_only:
        manifest = json.loads(Path(manifest_path).read_text())
        if manifest.get("active_design_plan") != "docs/plans/2026-10-04-author-review-implementation.md":
            raise ValueError("Final author-review figure/source interface is not ready")
        relations = etree.fromstring(doc.payload["word/_rels/document.xml.rels"])
        rel = {n.get("Id"): n for n in relations}
        for record in manifest["main"] + manifest["supplementary"]:
            caption = record["caption"]
            if len(caption.split()) > 260:
                raise ValueError(f"Caption exceeds author cap: {record['label']}")
            label = ("Supplementary " if record["label"].startswith("S") else "") + f"Figure {record['number']} |"
            matches = [p for p in source if _text(p).startswith(label)]
            if len(matches) != 1:
                raise ValueError(f"Caption anchor not unique: {label}")
            node = matches[0]
            drawing = node.getprevious()
            while drawing is not None and not list(drawing.iter(W + "drawing")):
                drawing = drawing.getprevious()
            if drawing is None:
                raise ValueError(f"Missing existing image for {label}")
            embeds = list(drawing.iter(A + "blip"))
            if len(embeds) != 1:
                raise ValueError(f"Unexpected image count for {label}")
            target = rel[embeds[0].get(R + "embed")].get("Target")
            asset = ROOT / record["path"]
            if sha(asset) != record["sha256"]:
                raise ValueError(f"Stale figure hash for {label}")
            doc.replace_part("word/" + target, asset.read_bytes())
            width, height = record["pixels"]
            extent = next(drawing.iter(WP + "extent"))
            cy = str(round(int(extent.get("cx")) * height / width))
            extent.set("cy", cy)
            for transform in drawing.iter(A + "xfrm"):
                intrinsic = transform.find(A + "ext")
                if intrinsic is not None:
                    intrinsic.set("cy", str(round(int(intrinsic.get("cx")) * height / width)))
            rewrite_plain(node, caption)
            pp = node.find(W + "pPr")
            ind = pp.find(W + "ind")
            if ind is None:
                ind = etree.SubElement(pp, W + "ind")
            ind.set(W + "firstLine", "0")
            ind.attrib.pop(W + "firstLineChars", None)
            # Keep a complete caption together without coupling it to the image.
            keep = pp.find(W + "keepLines")
            if keep is None:
                keep = etree.Element(W + "keepLines")
                preceding = pp.find(W + "keepNext")
                if preceding is None:
                    preceding = pp.find(W + "pStyle")
                pp.insert(list(pp).index(preceding) + 1 if preceding is not None else 0, keep)
            keep.set(W + "val", "1")
        table_captions = [p for p in body.findall(W + "p")
                          if _text(p).startswith("Supplementary Table ")]
        if len(table_captions) != 9:
            raise ValueError("Expected all nine supplementary-table captions")
        for caption in table_captions:
            pp = caption.find(W + "pPr")
            keep = pp.find(W + "keepLines")
            if keep is None:
                keep = etree.Element(W + "keepLines")
                preceding = pp.find(W + "keepNext")
                if preceding is None:
                    preceding = pp.find(W + "pStyle")
                pp.insert(list(pp).index(preceding) + 1 if preceding is not None else 0, keep)
            keep.set(W + "val", "1")
    refresh(doc)
    for p in doc.paras:
        if p.getparent() is body:
            # Rebuilt captions already format exact spans. A running Figure 6
            # reference can be a prefix of Figure 6B elsewhere in that caption;
            # the library's deliberately unique text-target API must not guess.
            if _text(p).startswith(("Figure ", "Supplementary Figure ", "Supplementary Table ")):
                continue
            for start, end in callout_spans(_text(p)):
                doc.bold_span(index(doc, p), _text(p)[start:end])
    after = native(doc)
    if not text_only:
        # Only the approved aspect-ratio height updates differ in drawing XML.
        before.pop("drawings")
        after.pop("drawings")
    if after != before or [xml(p) for p in source[1:13]] != protected_front:
        raise ValueError("A native field/equation/link/drawing/source/front-matter object changed")
    # Repair only relationship destinations; visible link objects stay identical.
    relationships = etree.fromstring(doc.payload["word/_rels/document.xml.rels"])
    for relation in relationships:
        rid = relation.get("Id")
        labels = [_text(h) for h in doc.doc.iter(W + "hyperlink") if h.get(R + "id") == rid]
        if labels == ["syn53446136"]:
            relation.set("Target", "https://www.synapse.org/#!Synapse:syn53446136")
        elif labels == ["syn68554477"]:
            relation.set("Target", "https://www.synapse.org/#!Synapse:syn68554477")
    doc.replace_part("word/_rels/document.xml.rels", etree.tostring(relationships, xml_declaration=True, encoding="UTF-8", standalone=True))
    headings = [_text(p) for p in doc.paras if _style(p) == "Heading2" and p.getparent() is body]
    if headings[5:14] != METHODS:
        raise ValueError(f"Methods family ordering changed: {headings}")
    source_records = len(etree.fromstring(before["sources"]).xpath('//*[local-name()="Source"]'))
    bibliography_fields = sum(count for instruction, count in before["fields"].items() if instruction.startswith("BIBLIOGRAPHY"))
    return changes, {"citation_controls": sum(before["citations"].values()), "complex_fields": sum(before["fields"].values()), "math": len(before["math"]), "hyperlinks": len(before["hyperlinks"]), "drawings": len(before["drawing_layout"]), "source_records": source_records, "bibliography_fields": bibliography_fields}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="explicit candidate-only intent")
    parser.add_argument("--text-only", action="store_true", help="stage prose while retaining baseline captions/assets")
    parser.add_argument("--report", type=Path, default=WORK / "candidate_review.json")
    parser.add_argument("--manifest", type=Path, default=MANIFEST, help="final figure owner interface, including scratch paths")
    args = parser.parse_args()
    if sha(MASTER) != BASELINE:
        raise SystemExit("The author baseline changed; inspect it before building a new candidate")
    doc = Docx(MASTER)
    if not preview(doc, [], MASTER.parent / "number_ledger.json", ROOT):
        raise SystemExit("Baseline edit gate refused")
    changes, inventory = assemble(doc, text_only=args.text_only, manifest_path=args.manifest)
    destination = WORK / "candidate"
    destination.mkdir(parents=True, exist_ok=True)
    for name in ("number_ledger.json", "references.ris"):
        link = destination / name
        if link.is_symlink() and link.resolve() == (MASTER.parent / name).resolve():
            continue
        if link.exists() or link.is_symlink():
            raise ValueError(f"Unexpected candidate dependency {link}")
        link.symlink_to(MASTER.parent / name)
    candidate = destination / ("candidate_text_only.docx" if args.text_only else "candidate.docx")
    report = {"author_baseline_sha256": BASELINE, "candidate_only": True, "text_only": args.text_only,
              "native_inventory": inventory, "changes": changes, "methods": METHODS,
              "caption_assets_status": "PENDING final contracts" if args.text_only else "final manifest consumed",
              "primary_normative_rules": 103, "guarded_save_passed": False}
    try:
        doc.save(candidate)
    except EditRefused as exc:
        report["refusal"] = str(exc)
    else:
        report.update(guarded_save_passed=True, candidate_path=str(candidate), candidate_sha256=sha(candidate))
        report["reader_findings"] = [str(f) for f in review(candidate)]
    report["master_unchanged"] = sha(MASTER) == BASELINE
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    (WORK / "candidate_reader.txt").write_text(doc.text() + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not report["guarded_save_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
