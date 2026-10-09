"""Register source-exact reporting numbers without executing scientific methods."""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs/manuscript"
SUPPORT = ROOT / ".scratchpad/reader_revision_20261007/clinical_f3/bundle/scoped_support.json"
ANATOMY = ROOT / ".scratchpad/reader_revision_20261007/anatomy/rosmap_primary_region_audit.json"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, data):
    Path(path).write_text(json.dumps(data, indent=1, ensure_ascii=False, sort_keys=True) + "\n")


def main():
    design = ROOT / "src/analysis/cohort_inference/_design.py"
    quantile = ROOT / "src/analysis/cohort_inference/quantile_regression.py"
    params = {node.target.id:ast.literal_eval(node.value)
              for node in ast.parse(design.read_text()).body if isinstance(node, ast.AnnAssign)
              and isinstance(node.target, ast.Name) and node.target.id in {"COND_THRESHOLD", "VAR_FLOOR"}}
    fit = next(n for n in ast.parse(quantile.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "_fit_delta")
    params["quantile_max_iter"] = ast.literal_eval(next(value for arg,value in zip(fit.args.kwonlyargs,fit.args.kw_defaults) if arg.arg == "max_iter"))
    if params != dict(COND_THRESHOLD=1000.0, VAR_FLOOR=1e-10, quantile_max_iter=5000):
        raise ValueError("Original fit parameters changed")
    support = json.loads(SUPPORT.read_text())
    values = dict(original_gene_fit_parameters=params,
                  blood_historical={name:row["saved_readout"] for name,row in support["blood_global_RADC"].items()},
                  SRM_conditional=support["SRM_conditional"]["saved_result"],
                  numerical_protocols=dict(blood_within_fold_permutations=2000, protein_target_only_permutations=200),
                  source_sha256={str(p.relative_to(ROOT)):sha(p) for p in [design,quantile,SUPPORT,ANATOMY]},
                  scientific_execution=False)
    # Primary excerpts contain both source area definitions; no algorithm is inferred.
    audit = json.loads(ANATOMY.read_text())
    serial = json.dumps(audit,ensure_ascii=False)
    if not all(term in serial for term in ["BA", "10", "9"]):
        raise ValueError("Primary anatomy audit lacks the tissue definitions")
    values["source_brodmann_areas"] = dict(DLPFC=9, multiregion_frontal_pole=10)
    artifact = DOCS / "reader_story_numeric_values_20261007.json"
    write(artifact,values)
    sources = json.loads((DOCS / "number_sources.json").read_text())
    contexts = json.loads((DOCS / "number_collisions_resolved.json").read_text())

    def row(keys,note):
        return dict(artifact=str(artifact.relative_to(ROOT)), key=keys, note=note)

    additions = {
        "1000 @ condition number":row(["original_gene_fit_parameters","COND_THRESHOLD"],"Original raw four-column design cutoff, not a new safeguard"),
        "1e-10 @ non-intercept":row(["original_gene_fit_parameters","VAR_FLOOR"],"Original non-intercept population-variance floor"),
        "5000 @ iterations":row(["original_gene_fit_parameters","quantile_max_iter"],"Original quantile IRLS iteration cap; limit warning means unavailable"),
        "9 @ Brodmann area":row(["source_brodmann_areas","DLPFC"],"Green2024 primary tissue Methods"),
        "10 @ Brodmann area":row(["source_brodmann_areas","multiregion_frontal_pole"],"Liu2025 primary tissue Methods"),
        "0.1438 @ tissue-expression score":row(["SRM_conditional","srm_given_model","partial_r"],"EXP423 correct protein-score partial association given actual copath_all prediction"),
        "0.005 @ tissue-expression score":row(["SRM_conditional","srm_given_model","p"],"EXP423 recorded one-sided200target-only-draw add-one p rounded0.005"),
        "0.2083 @ serum metabolome scores":row(["blood_historical","metabolome_253","fold_wise_rho"],"EXP393 safe BLOOD-only within-fold historical correspondence"),
        "0.1632 @ combined five-platform blood score":row(["blood_historical","stacked_346","fold_wise_rho"],"EXP393 safe combined BLOOD-only correspondence, not model prediction error"),
        "0.0015 @ permutation p":row(["blood_historical","metabolome_253","p_perm"],"EXP393 original within-fold serum historical outcome comparison"),
        "0.0045 @ permutation p":row(["blood_historical","stacked_346","p_perm"],"EXP393 original within-fold full-blood historical outcome comparison"),
        "248 @ serum metabolome scores":row(["blood_historical","metabolome_253","n"],"Complete paired historical decline/serum-score observations"),
        "321 @ combined five-platform blood score":row(["blood_historical","stacked_346","n"],"Complete paired historical decline/full-blood-score observations"),
        "248 @ Donors with both measures":row(["blood_historical","metabolome_253","n"],"Historical serum association evaluated donors"),
        "321 @ Donors with both measures":row(["blood_historical","stacked_346","n"],"Historical combined-blood association evaluated donors"),
        "248 @ independently constructed":row(["blood_historical","metabolome_253","n"],"S6A actual temporal serum correspondence scope"),
        "321 @ independently constructed":row(["blood_historical","stacked_346","n"],"S6A actual temporal full-blood correspondence scope"),
        "2000 @ within-fold outcome permutations":row(["numerical_protocols","blood_within_fold_permutations"],"Original EXP393 historical null draws; not rerun"),
        "200 @ target-only permutations":row(["numerical_protocols","protein_target_only_permutations"],"Original EXP423 fixed-score target-only null draws; not refitting"),
    }
    for key,value in additions.items():
        if key in contexts and contexts[key] != value:
            raise ValueError(f"Existing explicit numerical binding conflicts: {key}")
        contexts[key] = value
        number = key.split(" @ ")[0]
        if number not in sources:
            sources[number] = value
    write(DOCS / "number_sources.json",sources)
    write(DOCS / "number_collisions_resolved.json",contexts)
    print(json.dumps({"source_bound_contexts":len(additions), "scientific_execution":False}))


if __name__ == "__main__":
    main()
