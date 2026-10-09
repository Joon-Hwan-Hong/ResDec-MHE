"""Bind the reviewed refinement's new numerical claims to actual saved sources."""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs/manuscript"
WORK = ROOT / ".scratchpad/figure1_refinement_20261007"
RUN = ROOT / ".scratchpad/psychad_repair_20261007/run_source_verified"


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, data):
    Path(path).write_text(json.dumps(data, indent=1, ensure_ascii=False, sort_keys=True) + "\n")


def main():
    prerequisites = read(RUN / "prerequisites.json")
    manifest = read(RUN / "full/manifest.json")
    if len(manifest["records"]) != 4:
        raise ValueError("Completed four-combination result set required")
    source = ROOT / "scripts/resdec_mhe/resilience_ops/run_psychad_fullstack.py"
    constants = next(ast.literal_eval(node.value) for node in ast.parse(source.read_text()).body
                     if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Tuple)
                     and [x.id for x in node.targets[0].elts] == ["ROSMAP_GPATH_MEAN", "ROSMAP_GPATH_SD"])
    counts = [len(row["IDs"]) for row in prerequisites["contexts"][:5]]
    values = {"fold_context_counts": counts,
              "gpath_proxy": {"location": constants[0], "scale": constants[1]},
              "liana": {"permutations": 100, "expression_proportion": .1}}
    common = ROOT / "scripts/resdec_mhe/resilience_ops/psychad_repair_20261007_common.py"
    braak = next(ast.literal_eval(node.value) for node in ast.parse(common.read_text()).body
                 if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                 and node.targets[0].id == "BRAAK")
    values["literal_braak_stage_VI"] = braak["Stage VI"]
    # These fixed reference parameters are also in every source-pinned actual graph record.
    graph_manifest = read(RUN / "graphs/manifest.json")
    recipe = graph_manifest["records"][0]["recipe"]
    if recipe["n_perms"] != 100 or recipe["expr_prop"] != .1:
        raise ValueError("Actual graph recipe differs from declared numerical parameters")
    values["source_sha256"] = {str(p.relative_to(ROOT)): sha(p) for p in
                               [source, RUN / "prerequisites.json", RUN / "full/manifest.json",
                                RUN / "graphs/manifest.json"]}
    artifact = DOCS / "reader_refinement_numeric_values_20261007.json"
    write(artifact, values)
    sources = read(DOCS / "number_sources.json")
    scoped = read(DOCS / "number_collisions_resolved.json")

    def record(path, keys, note, scale=None):
        row = {"artifact": str(Path(path).relative_to(ROOT)), "key": keys, "note": note}
        if scale is not None:
            row["scale"] = scale
        return row

    additions = {
        "4533": record(RUN / "prerequisites.json", ["coverage", "n_available"], "Source-verified measured PsychAD genes"),
        "758": record(RUN / "prerequisites.json", ["metadata", "APOE_observed"], "Observed PsychAD APOE genotypes"),
        "412": record(artifact, ["fold_context_counts", "0"], "Exact recorded fold0 ROSMAP foundation context"),
        "0.6319": record(artifact, ["gpath_proxy", "scale"], "Frozen staging-proxy reference scale"),
        "0.7613": record(artifact, ["gpath_proxy", "location"], "Frozen staging-proxy reference location"),
        "880": record(WORK / "rarity_reader_audit.json", ["source_censuses", "DLPFC", "deployed_focal_nuclei"], "DLPFC focal nuclei from actual modelling donors"),
        "437": record(WORK / "rarity_reader_audit.json", ["deployed_focal_carriers"], "Unique modelling donors carrying the focal mapped group"),
        "86.51": record(WORK / "rarity_reader_audit.json", ["native_composition", "DLPFC", "neuronal_share"], "Neuronal share of912 full-source DLPFC focal nuclei", 100),
        "69.25": record(WORK / "rarity_reader_audit.json", ["native_composition", "multiregion", "neuronal_share"], "Neuronal share of17715 multiregion focal nuclei", 100),
        "0": record(RUN / "prerequisites.json", ["contexts", "0", "fold"], "Predeclared frozen fold0 for the regional illustration"),
        "6": record(artifact, ["literal_braak_stage_VI"], "Numeric code of exact literal native BraakStageVI"),
        "75": record(WORK / "portfolio_prototypes/gene_mean_restoration/restored_mean_fits.json", ["predeclared_expression_quantiles", "2"], "Gene display expression third quartile, printed as percentile", 100),
    }
    for index in (0, 2):
        row = manifest["records"][index]
        for metric in ("spearman", "R2"):
            number = f"{row['metrics'][metric]:.4f}"
            additions[number] = record(RUN / "full/manifest.json", ["records", str(index), "metrics", metric],
                                       f"Full PsychAD {row['route']}/composite donor-wise five-model mean {metric}; all762")
    for key, value in additions.items():
        if key in sources and sources[key] != value:
            raise ValueError(f"New bare number overlaps an existing meaning: {key}")
        sources[key] = value
    contexts = {
        "252 @ unavailable genes": record(RUN / "prerequisites.json", ["coverage", "n_unavailable"], "Unavailable PsychAD fixed-panel genes, not oxylipin donors"),
        "71 @ sampled focal-population nucleus inputs": record(WORK / "rarity_reader_audit.json", ["nuclei_branch_scope", "eligible_donors"], "Donors reaching focal nucleus-branch minimum50"),
        "100 @ permutations and seed": record(artifact, ["liana", "permutations"], "Actual original LIANA permutation count"),
        "0.1 @ expression proportion": record(artifact, ["liana", "expression_proportion"], "Actual original LIANA expression-proportion threshold"),
        "25 @ percentiles of expression": record(WORK / "portfolio_prototypes/gene_mean_restoration/restored_mean_fits.json", ["predeclared_expression_quantiles", "0"], "Gene display first quartile", 100),
        "50 @ percentiles of expression": record(WORK / "portfolio_prototypes/gene_mean_restoration/restored_mean_fits.json", ["predeclared_expression_quantiles", "1"], "Gene display median percentile", 100),
    }
    scoped.update(contexts)
    write(DOCS / "number_sources.json", sources)
    write(DOCS / "number_collisions_resolved.json", scoped)
    print(json.dumps({"new_bare": len(additions), "new_contexts": len(contexts), "scientific_execution": False}))


if __name__ == "__main__":
    main()
