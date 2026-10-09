"""Bind new cohort/display claims to the inspected, existing source records."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs/manuscript"
COHORT = "docs/manuscript/framework_cohort_demographics.json"
UMAP = "outputs/canonical/manuscript_figures/framework_display/figure1_assets/source_manifests/umap_manifest.json"


def main():
    sources = json.loads((DOCS / "number_sources.json").read_text())
    contexts = json.loads((DOCS / "number_collisions_resolved.json").read_text())

    def entry(path, note, artifact=COHORT):
        return {"artifact": artifact, "key": path, "note": note}

    bindings = {
        "0.80": entry(
            ["nested_tabpfn_p"],
            "Recorded matched nested comparison p, at its stored precision",
            "outputs/canonical/interpretability/baseline_panel_under_selection.json",
        ),
        "334": entry(
            ["ROSMAP", "fields", "categorical", "msex", "native_categories", "0"],
            "Women in the 516-donor modelling roster",
        ),
        "89.2": entry(
            ["ROSMAP", "fields", "numeric", "age_death", "median"],
            "Modelling-roster median age at death, rounded to one decimal",
        ),
        "84.7": entry(
            ["ROSMAP", "fields", "numeric", "age_death", "q1"],
            "Modelling-roster age first quartile",
        ),
        "93.2": entry(
            ["ROSMAP", "fields", "numeric", "age_death", "q3"],
            "Modelling-roster age third quartile",
        ),
        "3877624": entry(
            ["ROSMAP", "nuclei", "modelling_roster_nuclei"],
            "Nuclei from the actual 516 modelling donors",
        ),
        "1614229": entry(
            [
                "ROSMAP",
                "nuclei",
                "modelling_roster_input_component_nucleus_counts",
                "native_categories",
                "DLPFC",
            ],
            "DLPFC-source nuclei in the modelling roster",
        ),
        "84": entry(
            ["SEA_AD", "source_input_unique_donors"],
            "Unique molecular-input donors across ten SEA-AD regions",
        ),
        "90": entry(
            ["SEA_AD", "source_input", "fields", "numeric", "Age at Death", "median"],
            "SEA-AD molecular-input median age, not a recoding of PsychAD censored ages",
        ),
        "85": entry(
            [
                "PsychAD",
                "fields",
                "native_censored_age",
                "whole_roster_quantiles",
                "median",
                "display",
            ],
            "Exact whole-roster PsychAD median age; upper-censored ages retained",
        ),
        "51": entry(
            [
                "SEA_AD",
                "source_input",
                "fields",
                "categorical",
                "Sex",
                "native_categories",
                "Female",
            ],
            "SEA-AD input women",
        ),
        "33": entry(
            [
                "SEA_AD",
                "source_input",
                "fields",
                "categorical",
                "Sex",
                "native_categories",
                "Male",
            ],
            "SEA-AD input men",
        ),
        "49": entry(
            [
                "SEA_AD",
                "cognitively_scorable",
                "fields",
                "categorical",
                "Sex",
                "native_categories",
                "Female",
            ],
            "SEA-AD eligible-cognition women",
        ),
        "455": entry(
            ["PsychAD", "fields", "categorical", "sex", "native_categories", "female"],
            "PsychAD input women",
        ),
        "307": entry(
            ["PsychAD", "fields", "categorical", "sex", "native_categories", "male"],
            "PsychAD input men",
        ),
        "60000": entry(
            ["resources", "0", "display_nuclei"],
            "ROSMAP/PsychAD display subset count, existing provider coordinates",
            UMAP,
        ),
        "6000": entry(
            ["resources", "1", "source_files", "0", "display_nuclei"],
            "Existing provider-coordinate display subset per SEA-AD region",
            UMAP,
        ),
    }
    # Existing bare bindings retain their old meanings; new overlapping meanings
    # are explicit occurrences below. Missing bare values are registered here.
    for value, record in bindings.items():
        if value not in sources or sources[value].get("artifact") == COHORT:
            sources[value] = record
    scoped = {
        "81 @ including 81 with an eligible cognitive endpoint": entry(
            ["SEA_AD", "cognitively_scorable_unique_donors"],
            "Unique eligible-cognition union, separate from regional n",
        ),
        "81 @ Eighty-one donors carried": entry(
            ["SEA_AD", "cognitively_scorable_unique_donors"],
            "Unique eligible-cognition union",
        ),
        "32 @ 49 women and 32 men": entry(
            [
                "SEA_AD",
                "cognitively_scorable",
                "fields",
                "categorical",
                "Sex",
                "native_categories",
                "Male",
            ],
            "SEA-AD eligible-cognition men",
        ),
        "91 @ 32 men with median age 91": entry(
            [
                "SEA_AD",
                "cognitively_scorable",
                "fields",
                "numeric",
                "Age at Death",
                "median",
            ],
            "SEA-AD eligible-cognition age median",
        ),
        "90 @ censored 90+ category": entry(
            [
                "PsychAD",
                "fields",
                "native_censored_age",
                "whole_roster_quantiles",
                "q3",
                "known_lower_bound_years",
            ],
            "Lower bound of native right-censored category, not an assigned age",
        ),
        "90 @ censored at 90+": entry(
            [
                "PsychAD",
                "fields",
                "native_censored_age",
                "whole_roster_quantiles",
                "q3",
                "known_lower_bound_years",
            ],
            "Lower bound of native right-censored category",
        ),
        "16 @ median education of 16 years": entry(
            ["ROSMAP", "fields", "numeric", "educ", "median"], "ROSMAP education median"
        ),
        "16 @ education 16 years": entry(
            [
                "SEA_AD",
                "source_input",
                "fields",
                "numeric",
                "Years of education",
                "median",
            ],
            "SEA-AD input education median",
        ),
    }
    contexts.update(scoped)
    for name, data in [
        ("number_sources.json", sources),
        ("number_collisions_resolved.json", contexts),
    ]:
        (DOCS / name).write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "bindings": len(bindings),
                "context_bindings": len(scoped),
                "scientific_fit": False,
            }
        )
    )


if __name__ == "__main__":
    main()
