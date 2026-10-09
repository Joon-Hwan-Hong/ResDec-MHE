"""Compose the approved review proposals and explicit main-agent source repairs."""
import copy
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))
from docx_lib import Docx, W, _text

WORK = ROOT / ".scratchpad/reviewer_revision_20261005/integration"
PROPOSAL = ROOT / ".scratchpad/reviewer_revision_20261005/prose/proposal.json"


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    proposal = json.loads(PROPOSAL.read_text())
    doc = Docx(ROOT / "docs/manuscript/manuscript.docx")

    def original(index):
        p = copy.deepcopy(doc.paras[index])
        return_text = _text(p)
        for j, control in enumerate(p.iter(W + "sdt")):
            if control.find(W + "sdtPr/" + W + "citation") is not None:
                shown = _text(control)
                return_text = return_text.replace(shown, "{{CIT:" + str(index) + ":" + str(j) + "}}", 1)
        return return_text

    revisions = {str(x["baseline_paragraph"]): x["text"] for x in proposal["replacements"]}
    for entry in proposal["methods_suggestions"]:
        if entry["kind"] == "whole_paragraph_candidate":
            index = int(entry["anchor"][1:])
            revisions[str(index)] = entry["text"]
    revisions["79"] = (
        "The mapped components were concatenated into a derived expression dataset. Genes were retained when "
        "detected in at least ten nuclei. The 4,000 most variable were selected across a one-million-nucleus "
        "subsample of the merged object, ranked by normalized variance against a fitted mean–variance trend, "
        "without cell-type blocking. Every ligand and receptor in CellChatDB {{CIT:79:0}} was added for the "
        "communication features. Their union formed a fixed 4,785-gene panel across donors, populations and "
        "analyses. Counts were normalized to 10,000 per nucleus and transformed as log(1 + x) after panel "
        "selection. Feature selection therefore used raw counts, and model expression used normalized log values.")
    revisions["85"] = (
        "Shared-label mixtures were characterized through native annotations. In SEA-AD, modal-subclass share "
        "was the fraction of a shared label's nuclei assigned to its most frequent curated subclass, summarized "
        "as the unweighted mean across regions. ROSMAP neuronal-class shares were calculated separately for "
        "the DLPFC-only and multiregion RNA-input resources and for their pooled nuclei (Table S3; Fig. S2). "
        "The sparse mapped group has the source label Splatter, which the reference taxonomy associates with "
        "its distribution in an embedding and characterizes without a broadly expressed specific gene module "
        "{{CIT:85:0}}. Its SST/NPY/NOS1-enriched DLPFC component and source-dependent native mixtures define "
        "the biological population investigated here.")
    revisions["100"] = original(100).replace(
        "with a minimum of three run", "with a minimum of three epochs").replace(
        " The five folds of a seed were trained in parallel across two graphics cards.", "")
    revisions["107"] = original(107).replace(
        "External validation used the SEA-AD cohort, whose sampling of ten cortical and hippocampal regions "
        "from one set of donors is described in a preprint {{CIT:107:0}}, so the ten are never pooled by a "
        "method assuming independence.",
        "External evaluation used ten cortical and hippocampal SEA-AD regions from overlapping donors "
        "{{CIT:107:0}}, with estimates reported separately by region. The DFC framework-scoring roster "
        "comprised 77 donors: median age at death 91 years, 46 female, and 41 without dementia versus 36 "
        "with dementia. AD neuropathologic change was high in 36, intermediate in 20, low in 12 and "
        "classified as not AD in nine.")
    revisions["109"] = original(109).replace(
        "The usable donors come from Mount Sinai and do not overlap ROSMAP.",
        "The evaluated Mount Sinai roster comprised 762 donors without ROSMAP overlap. Primary diagnoses "
        "included AD, other neurological and psychiatric disorders, and controls; primary diagnosis was "
        "unavailable for 124. Recorded ages above 89 years were censored as 90+.")
    revisions["115"] = original(115).replace(
        "so a cell type is important when this is positive.",
        "Positive costs indicate lower prediction accuracy after expression zeroing.")
    revisions["125"] = (
        "Cross-cohort comparisons evaluated population expression profiles and expression-dependence "
        "orderings. For each profile, mean pseudobulk expression was averaged over donors carrying "
        "that population within ROSMAP and each SEA-AD region. Gene-wise means across the sixteen "
        "median-present populations were subtracted within each cohort. The centered profiles were "
        "correlated across genes using Spearman correlation, with the regional median reported per "
        "population. Expression-zeroing orderings were compared across cohorts and across ROSMAP "
        "retrainings.")
    revisions["124"] = (
        "The default attribution reference was zero expression. A donor-mean reference used each ROSMAP "
        "fold's training-donor pseudobulk mean for its scoring donors and transported SEA-AD models. Signs "
        "and magnitudes were evaluated separately. For the abundance-adjusted gene-list readout, mean "
        "absolute attribution was divided by the population–gene mean expression across all 516 donors "
        "plus 1e−8, raised to 0.50. Figure S3A compares the raw-cognition neural-correction donor-mean "
        "integrated-gradients readout after that square-root adjustment with the zero-reference mean "
        "across raw cognition, the global-pathology-only residual and the global-pathology/amyloid/tangle "
        "residual targets. The donor-mean population contribution in Figure S3C uses unrescaled "
        "attribution magnitudes. The eight readouts comprised integrated gradients, GradientSHAP and "
        "SmoothGrad on the input, attention-aware layer-wise relevance propagation, gradient-weighted "
        "attention rollout and three gradient-weighted attention flows. Integrated gradients supplied "
        "the reported donor-mean population contribution.")
    revisions["138"] = (
        "All four methods were refitted on each of twenty donor-reassignment draws, including "
        "recomputing gene-test eligibility on the reassigned expression matrices.")
    revisions["136"] = original(136).replace(
        "averages the transformed p-values as Cauchy variates and refers the sum to a standard Cauchy "
        "{{CIT:136:1}}, which is robust to arbitrary dependence between methods.",
        "averages the transformed p-values as Cauchy variates and compares that average with a standard "
        "Cauchy reference {{CIT:136:1}}, allowing dependence between methods.")
    revisions["141"] = (
        "SEA-AD interaction fits used its harmonized last-visit cognitive composite after whole-cohort "
        "co-pathology adjustment. They regressed this outcome on mapped pseudobulk expression, the "
        "global-pathology-mirroring composite and their product, with HC3 covariance. Adjustment included "
        "overall AD neuropathologic change, cerebral amyloid angiopathy, Lewy body burden, gross and "
        "screening microinfarcts, atherosclerosis, arteriolosclerosis and limbic-predominant age-related "
        "TDP-43 encephalopathy, with the source ordinal encodings and missingness indicators. These signs "
        "were compared with fixed ROSMAP signs from the raw-composite gene models. Concordance was the "
        "fraction of evaluable signs agreeing, minus the median from permutations within pathology "
        "strata. P-values used the corresponding finite permutation controls. Region-specific estimates "
        "retained their overlapping donor rosters.")
    revisions["156"] = original(156).replace(
        " The reported 0.0448 uses the exact correction 9/201, before rounding.", "")
    revisions["168"] = original(168).replace(" Each control recorded its permutation digest.", "")
    revisions["169"] = original(169) + (
        " Figure S5 scores raw global cognition for every input contrast, using recomposed foundation-plus-encoder "
        "predictions for composite-trained neural arms. Alignment uses final-epoch checkpoints; other neural "
        "contrasts use scored-fold-selected checkpoints. The synthetic positive control fills each platform "
        "slot with the standardized co-pathology-adjusted cognition target while retaining coverage masks.")
    revisions["193"] = (
        "Supplementary Table 2 | Complete gene–cell-type association results, signed estimates and method coverage. "
        "The source vocabulary covers 31 populations and 148,335 tested pairs. The four stored method p-values "
        "identify partial association, mediation, product-term interaction and inter-quantile regression. "
        "Robust rank aggregation (primary) and Cauchy combination (secondary) provide combination p-values and "
        "Storey q-values over the full pair family. Available-method counts precede filling missing p-values "
        "with 0.5; support counts identify stored p below 0.10. Added fields retain original signed estimates, "
        "95% intervals, method-specific Storey q and fitted donor counts. Mediation intervals use bias-corrected "
        "and accelerated bootstrap; interaction intervals use HC3 covariance; inter-quantile intervals use the "
        "analytic iid covariance. Coefficients use observed expression, cognition and global-pathology scales. "
        "Source labels and the full-precision CSV companion are retained.")
    insertions = [{"key": x["id"], "after": x["baseline_paragraph"], "text": x["text"]}
                  for x in proposal["insertions"]]
    insertions.append({"key": "routing_run_patterns", "after": 54, "text": (
        "The two query operations used assay information differently across technical runs. The sparse "
        "SST/NPY/NOS1-group representation allocated less blood attention than its content-shuffled counterpart "
        "in the gene/communication-query operation in three of four runs, and more in the nucleus-query "
        "operation in all four. Deep-layer near-projecting queries allocated more in both operations across "
        "all runs (Fig. 5C). Oxylipin-key allocation was higher for real inputs in all four runs (Fig. 5D). "
        "These summaries describe separate model marginals over population-query positions and assay keys, "
        "including query positions for populations absent from a donor's nuclei input (Methods, Blood and "
        "brain-protein inputs to prediction models).")})
    metadata = ROOT / ".scratchpad/reviewer_revision_20261005/native/shisa6_registered_metadata.json"
    spec = {"baseline_sha256": proposal["baseline_sha256"], "revisions": revisions,
            "insertions": insertions, "moves": [{"paragraph": 66, "after": 58}],
            "new_citations": [{"key": "shisa6_2016",
                "metadata_path": str(metadata.relative_to(ROOT)),
                "metadata_sha256": hashlib.sha256(metadata.read_bytes()).hexdigest(),
                "shown": "[75]"}]}
    # Independent reader corrections are an explicit, small, anchored override.
    overrides = WORK / "review_overrides.json"
    if overrides.exists():
        changes = json.loads(overrides.read_text())
        spec["revisions"].update(changes.get("revisions", {}))
        for entry in spec["insertions"]:
            entry["text"] = changes.get("insertions", {}).get(entry["key"], entry["text"])
    (WORK / "spec.json").write_text(json.dumps(spec, indent=2) + "\n")
    manifest = []
    snapshot = json.loads((ROOT / ".scratchpad/manuscript_perspectives_20261005/figures_and_captions.json").read_text())
    captions = json.loads((WORK / "caption_overrides.json").read_text()) if (WORK / "caption_overrides.json").exists() else {}
    figure_paths = json.loads((WORK / "figure_paths.json").read_text()) if (WORK / "figure_paths.json").exists() else {}
    for entry in snapshot:
        key = "figure" + entry["figure"].lower()
        path = ROOT / figure_paths.get(entry["figure"], entry["image"])
        caption = captions.get(entry["figure"], entry["caption"])
        manifest.append({"key": key, "path": str(path.relative_to(ROOT)),
                         "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                         "caption": caption, "caption_paragraph": entry["caption_paragraph"],
                         "image_paragraph": entry["caption_paragraph"] - 1})
    (WORK / "manifest.json").write_text(json.dumps({"figures": manifest}, indent=2) + "\n")
    print(json.dumps({"revisions": len(revisions), "insertions": len(insertions), "figures": len(manifest)}))


if __name__ == "__main__":
    main()
