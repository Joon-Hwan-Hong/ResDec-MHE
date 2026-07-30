"""The single definition of where each interpretability method's summary lives.

The cross-method consensus reads one summary per method. Those locations were
restated in thirteen modules, and the copies diverged: one module resolved a
method to a different artifact class, another to a csv with no provenance stamps,
and two consumers read a file whose shape is shared by a different statistic
entirely. Nothing compared any two of the copies, which is why every divergence
survived.

This module owns the layout so there is one place to be right. It imports only the
standard library so a CPU-only driver can consume it: the reason the copies existed
at all is that the layout used to live in a module importing matplotlib at scope,
which no figure-free driver could import. That objection only ever blocked one
direction, and ``run_fidelity_anchor.py`` already imports across the boundary the
other way in production.

Cohort asymmetry is expressed in the TABLE rather than at call sites. Six of the
seven SEA-AD paths mirror the ROSMAP layout under a per-region interpretability
dir, because the attribution scripts write the same filenames on either cohort.
LOCO does not: its SEA-AD outputs sit in a sibling tree at a different depth, which
no shared subdirectory can express.
"""

from __future__ import annotations

from typing import NamedTuple


class MethodPaths(NamedTuple):
    """Where one method's summary sits under each cohort's ROOT.

    ``rosmap`` is relative to a ROSMAP root. ``seaad`` is a ``{region}``-templated
    path relative to the SEA-AD COHORT ROOT rather than to a per-region dir,
    because the two cohorts do not mirror each other for every method.
    """

    rosmap: str
    seaad: str


# Keys are the CLI/argparse method names the consumers already use. The ROSMAP root
# joined with the ``rosmap`` subpaths reproduces the deployed argparse defaults
# exactly, so a rosmap resolve is byte-identical to what the deployed scripts read.
METHOD_PATHS: dict[str, MethodPaths] = {
    "captum_ig": MethodPaths(
        "captum_ig/composite_attribution_summary.json",
        "interpretability/{region}/captum_ig/composite_attribution_summary.json",
    ),
    "gradientshap": MethodPaths(
        "captum_robustness/gradientshap_attribution_summary.json",
        "interpretability/{region}/captum_robustness/"
        "gradientshap_attribution_summary.json",
    ),
    "smoothgrad": MethodPaths(
        "captum_robustness/smoothgrad_attribution_summary.json",
        "interpretability/{region}/captum_robustness/"
        "smoothgrad_attribution_summary.json",
    ),
    "attention": MethodPaths(
        "attention_attribution/attention_attribution_summary.json",
        "interpretability/{region}/attention_attribution/"
        "attention_attribution_summary.json",
    ),
    "wasserstein": MethodPaths(
        "distributional_resilience/wasserstein_per_celltype_pseudobulk.json",
        "interpretability/{region}/distributional_resilience/"
        "wasserstein_per_celltype_pseudobulk.json",
    ),
    "cmi": MethodPaths(
        "conditional_mi_per_celltype_raw_max.json",
        "interpretability/{region}/conditional_mi_per_celltype_raw_max.json",
    ),
    "loco": MethodPaths(
        "loco_zero_out/loco_per_celltype.json",
        "whole_model/loco/{region}/loco_per_celltype.json",
    ),
}

# ROSMAP = the deployed canonical interpretability dir, the root all seven of its
# methods live under. SEA-AD = the replication COHORT ROOT, one level above its
# interpretability tree, because LOCO's SEA-AD artifacts are a sibling of that tree
# rather than inside it.
ROSMAP_INTERP_BASE = "outputs/canonical/interpretability"
SEAAD_COHORT_ROOT = "outputs/replication/seaad"
SEAAD_INTERP_BASE = f"{SEAAD_COHORT_ROOT}/interpretability"


def resolve_method_paths(
    cohort: str,
    region: str | None = None,
    rosmap_root: str | None = None,
    seaad_root: str | None = None,
) -> dict[str, str]:
    """Resolve every method's summary path for a cohort. Returns ``{name: path}``.

    ``cohort='rosmap'`` ignores ``region``. ``cohort='seaad'`` requires it.

    ``rosmap_root`` moves the ROSMAP root only, and ``seaad_root`` the SEA-AD root
    only, so an override on one cohort cannot silently move the other. The ROSMAP
    override exists because several drivers read a per-family ROSMAP arm that is
    deliberately NOT the deployed tree; declaring that root once here keeps the
    difference visible instead of spreading a private table per driver.

    Paths are returned as POSIX-style relative strings, matching what the deployed
    argparse defaults carry, so a caller comparing against those defaults compares
    like with like.
    """
    if cohort == "rosmap":
        root = rosmap_root if rosmap_root is not None else ROSMAP_INTERP_BASE
        return {
            name: f"{root}/{entry.rosmap}" for name, entry in METHOD_PATHS.items()
        }
    if cohort == "seaad":
        if not region:
            raise ValueError(
                "region is required when cohort='seaad' (the SEA-AD region whose "
                "per-method summaries are being resolved, e.g. DFC/MTG/MEC); got "
                f"region={region!r}."
            )
        root = seaad_root if seaad_root is not None else SEAAD_COHORT_ROOT
        return {
            name: f"{root}/{entry.seaad.format(region=region)}"
            for name, entry in METHOD_PATHS.items()
        }
    raise ValueError(f"unknown cohort {cohort!r} (expected 'rosmap' or 'seaad').")
