"""The eight cohort_inference helpers read their outcome and pathology columns
by NAME, not by hardcoded literal.

WHY THIS EXISTS. The moderation package asks which cell types moderate the
pathology-to-cognition relation, where cognition is `cogn_global`, measured once
at death. The same estimand against a donor's own RATE of cognitive decline is a
different column in the same frame, and it was unreachable while eight modules
read `cohort_df["cogn_global"]` and `cohort_df["gpath"]` as string literals.

Two guards, and they fail for different reasons:

1. `test_no_helper_reads_a_column_literal_off_cohort_df` is STATIC. It parses
   each module and fails if any expression subscripts `cohort_df` with a string
   constant, or tests a string constant against `cohort_df.columns`. That is the
   exact shape of the defect, so a module that regresses to the literal fails
   here even if every numerical test still passes (it would: the default column
   names are unchanged).

2. The rename-equivalence tests are BEHAVIOURAL. Renaming the two columns and
   naming them through the parameters must reproduce the default fit exactly.
   This is a pure-code-motion change (same arrays, same order, same dtype), so
   the bar is frame equality, not a tolerance.
"""
from __future__ import annotations

import ast
import inspect
import os
from pathlib import Path

# Force JAX onto the CPU backend BEFORE importing numpyro through the bayesian
# helper; the default device grab is expensive and pointless for a 1-chain fit.
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from src.analysis.cohort_inference.bayesian_hierarchical import (  # noqa: E402
    fit_bayesian_hierarchical,
)
from src.analysis.cohort_inference.causal_forest import fit_causal_forest  # noqa: E402
from src.analysis.cohort_inference.formal_mediation import (  # noqa: E402
    fit_formal_mediation,
)
from src.analysis.cohort_inference.gcm_independence import fit_gcm  # noqa: E402
from src.analysis.cohort_inference.interaction_term_de import (  # noqa: E402
    fit_interaction_term_de,
)
from src.analysis.cohort_inference.mmd_permutation import (  # noqa: E402
    fit_mmd_permutation,
)
from src.analysis.cohort_inference.per_gene_cmi import fit_per_gene_cmi  # noqa: E402
from src.analysis.cohort_inference.quantile_regression import (  # noqa: E402
    fit_quantile_regression,
)

_PKG = Path(
    inspect.getfile(fit_gcm)
).resolve().parent

# The eight Tier-A helpers the driver dispatches, and the module each lives in.
_HELPERS = {
    "bayesian_hierarchical": fit_bayesian_hierarchical,
    "causal_forest": fit_causal_forest,
    "formal_mediation": fit_formal_mediation,
    "gcm_independence": fit_gcm,
    "interaction_term_de": fit_interaction_term_de,
    "mmd_permutation": fit_mmd_permutation,
    "per_gene_cmi": fit_per_gene_cmi,
    "quantile_regression": fit_quantile_regression,
}

_LITERALS = {"cogn_global", "gpath"}


def _is_cohort_df(node: ast.AST) -> bool:
    """True for ``cohort_df`` and for anything hanging off it (``cohort_df.loc``,
    ``cohort_df.get``), so an indirect read is caught as well as a direct one."""
    while isinstance(node, ast.Attribute):
        node = node.value
    return isinstance(node, ast.Name) and node.id.endswith("cohort_df")


class _LiteralColumnFinder(ast.NodeVisitor):
    """Collect every place a module addresses ``cohort_df`` by a string literal.

    The guard has to cover the LAZIEST wrong version, not just the shape the
    defect happened to take, because the lazy version is the one a future edit
    reaches for:

      * ``cohort_df["cogn_global"]``, and ``cohort_df.loc[:, "cogn_global"]``
      * ``cohort_df.get("cogn_global")``, and any other call on ``cohort_df``
        passing one of the deployed column names as a literal argument
      * ``cohort_df.cogn_global`` (attribute access on a column name)
      * ``"gpath" not in cohort_df.columns``
    """

    def __init__(self) -> None:
        self.hits: list[tuple[int, str]] = []

    def _str_consts(self, node: ast.AST) -> list[str]:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return [node.value]
        if isinstance(node, (ast.Tuple, ast.List)):
            out: list[str] = []
            for e in node.elts:
                out.extend(self._str_consts(e))
            return out
        return []

    def visit_Subscript(self, node: ast.Subscript) -> None:
        if _is_cohort_df(node.value):
            for s in self._str_consts(node.slice):
                self.hits.append((node.lineno, f'cohort_df[..."{s}"...]'))
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr in _LITERALS and _is_cohort_df(node.value):
            self.hits.append((node.lineno, f"cohort_df.{node.attr}"))
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        if _is_cohort_df(node.func):
            args = list(node.args) + [k.value for k in node.keywords]
            for a in args:
                for s in self._str_consts(a):
                    if s in _LITERALS:
                        self.hits.append(
                            (node.lineno, f'cohort_df.<call>("{s}")')
                        )
        self.generic_visit(node)

    def visit_Compare(self, node: ast.Compare) -> None:
        left = node.left
        if isinstance(left, ast.Constant) and isinstance(left.value, str):
            for comp in node.comparators:
                if (
                    isinstance(comp, ast.Attribute)
                    and comp.attr == "columns"
                    and _is_cohort_df(comp.value)
                ):
                    self.hits.append(
                        (node.lineno, f'"{left.value}" in cohort_df.columns')
                    )
        self.generic_visit(node)


@pytest.mark.parametrize("module_name", sorted(_HELPERS))
def test_no_helper_reads_a_column_literal_off_cohort_df(module_name: str) -> None:
    """No module may address ``cohort_df`` by a hardcoded column name.

    Regressing one helper to the literal is silent under every numerical test,
    because the DEFAULT names are unchanged. It shows up only as a decline-arm
    run that quietly scores the level target instead.
    """
    src = (_PKG / f"{module_name}.py").read_text()
    finder = _LiteralColumnFinder()
    finder.visit(ast.parse(src))
    assert finder.hits == [], (
        f"{module_name}.py addresses cohort_df by literal at "
        + "; ".join(f"line {ln}: {what}" for ln, what in finder.hits)
        + ". Read the column through outcome_col / pathology_col instead."
    )


_REGRESSION_SHAPES = [
    ("direct subscript", 'cogn = cohort_df["cogn_global"].to_numpy()'),
    ("loc subscript", 'cogn = cohort_df.loc[:, "cogn_global"]'),
    ("get call", 'cogn = cohort_df.get("gpath")'),
    ("attribute", "cogn = cohort_df.cogn_global.to_numpy()"),
    ("membership guard", 'if "gpath" not in cohort_df.columns: raise ValueError("x")'),
]


@pytest.mark.parametrize(
    "shape,src", _REGRESSION_SHAPES, ids=[s[0] for s in _REGRESSION_SHAPES]
)
def test_the_guard_fires_on_each_way_of_reintroducing_the_literal(
    shape: str, src: str
) -> None:
    """A guard is unverified until it fails on its own defect, and the defect has
    more than one shape. Each of these is a way a future edit could quietly go
    back to the hardcoded column; every one of them must be caught."""
    finder = _LiteralColumnFinder()
    finder.visit(ast.parse(src))
    assert finder.hits, f"the guard did not catch: {src}"


def test_the_guard_does_not_fire_on_legitimate_column_use() -> None:
    """Reading a NAMED column, and testing membership of a named column, are the
    correct patterns and must not trip the guard, or it would be unusable."""
    finder = _LiteralColumnFinder()
    finder.visit(
        ast.parse(
            "if outcome_col not in cohort_df.columns:\n"
            "    raise ValueError(f'missing {outcome_col}')\n"
            "cogn = cohort_df[outcome_col].to_numpy()\n"
            "ids = cohort_df['ROSMAP_IndividualID']\n"
        )
    )
    # The last line is a literal read of a non-outcome column; it is caught too,
    # which is deliberate: the helpers have no business addressing cohort_df by any
    # literal at all, and a caught false positive is a five-second fix while a
    # missed regression is a mislabelled estimand.
    assert [w for _, w in finder.hits] == ['cohort_df[..."ROSMAP_IndividualID"...]']


@pytest.mark.parametrize("module_name", sorted(_HELPERS))
def test_helper_signature_exposes_named_columns(module_name: str) -> None:
    """Every helper declares ``outcome_col`` / ``pathology_col``, defaulting to
    the deployed ROSMAP names so the default path is unchanged."""
    sig = inspect.signature(_HELPERS[module_name])
    assert sig.parameters["outcome_col"].default == "cogn_global"
    assert sig.parameters["pathology_col"].default == "gpath"
    for name in ("outcome_col", "pathology_col"):
        assert sig.parameters[name].kind is inspect.Parameter.KEYWORD_ONLY


def _fixture(seed: int = 11, n_subj: int = 60, n_ct: int = 2, n_gene: int = 3):
    rng = np.random.default_rng(seed)
    gpath = rng.uniform(0.1, 4.0, n_subj)
    pseudobulk = rng.standard_normal((n_subj, n_ct, n_gene))
    cogn = (
        -0.3 * gpath
        + 0.5 * gpath * pseudobulk[:, 0, 0]
        + rng.standard_normal(n_subj) * 0.5
    )
    return pseudobulk, cogn, gpath


# (helper, extra kwargs kept small so the whole file stays a unit test)
_RENAME_CASES = [
    ("gcm_independence", fit_gcm, {"n_jobs": 1}),
    ("interaction_term_de", fit_interaction_term_de, {"n_jobs": 1}),
    (
        "formal_mediation",
        fit_formal_mediation,
        {"n_jobs": 1, "n_bootstrap": 20, "seed": 3},
    ),
    (
        "quantile_regression",
        fit_quantile_regression,
        {"n_jobs": 1, "se_method": "analytic", "seed": 3},
    ),
    ("per_gene_cmi", fit_per_gene_cmi, {"n_jobs": 1, "n_perm": 5, "seed": 3}),
    (
        "causal_forest",
        fit_causal_forest,
        {"n_jobs": 1, "n_estimators": 30, "seed": 3},
    ),
]


@pytest.mark.parametrize(
    "name,fn,kwargs", _RENAME_CASES, ids=[c[0] for c in _RENAME_CASES]
)
def test_renamed_columns_reproduce_the_default_fit(name, fn, kwargs) -> None:
    """Naming the columns through the parameters is pure code motion: same
    arrays, same order, same dtype, so the frames must be equal."""
    pseudobulk, cogn, gpath = _fixture()
    per_ct_only = name in {"causal_forest", "mmd_permutation"}
    common: dict[str, object] = {"cell_type_names": ["CT0", "CT1"]}
    if not per_ct_only:
        common["gene_names"] = ["G0", "G1", "G2"]
    elif name == "causal_forest":
        common["gene_names"] = ["G0", "G1", "G2"]

    default = fn(
        pseudobulk,
        pd.DataFrame({"cogn_global": cogn, "gpath": gpath}),
        **common,
        **kwargs,
    )
    renamed = fn(
        pseudobulk,
        pd.DataFrame({"slope_decline": cogn, "cps": gpath}),
        outcome_col="slope_decline",
        pathology_col="cps",
        **common,
        **kwargs,
    )
    pd.testing.assert_frame_equal(default, renamed)


def test_mmd_renamed_columns_reproduce_the_default_fit() -> None:
    """mmd_permutation is per-CT and takes no ``gene_names``; it splits on the
    OUTCOME column and validates the pathology column without reading it."""
    pseudobulk, cogn, gpath = _fixture()
    default = fit_mmd_permutation(
        pseudobulk,
        pd.DataFrame({"cogn_global": cogn, "gpath": gpath}),
        cell_type_names=["CT0", "CT1"],
        n_perm=20,
        seed=3,
        n_jobs=1,
    )
    renamed = fit_mmd_permutation(
        pseudobulk,
        pd.DataFrame({"slope_decline": cogn, "cps": gpath}),
        cell_type_names=["CT0", "CT1"],
        outcome_col="slope_decline",
        pathology_col="cps",
        n_perm=20,
        seed=3,
        n_jobs=1,
    )
    pd.testing.assert_frame_equal(default, renamed)


def test_bayesian_renamed_columns_reproduce_the_default_fit() -> None:
    """One short NUTS chain on a 2x2 grid; the seed is fixed so the two fits are
    the same draw sequence and the frames must match."""
    pseudobulk, cogn, gpath = _fixture(n_subj=40, n_ct=2, n_gene=2)
    kwargs = dict(
        cell_type_names=["CT0", "CT1"],
        gene_names=["G0", "G1"],
        n_chains=1,
        n_samples=40,
        n_warmup=40,
        seed=3,
    )
    default = fit_bayesian_hierarchical(
        pseudobulk,
        pd.DataFrame({"cogn_global": cogn, "gpath": gpath}),
        **kwargs,
    )
    renamed = fit_bayesian_hierarchical(
        pseudobulk,
        pd.DataFrame({"slope_decline": cogn, "cps": gpath}),
        outcome_col="slope_decline",
        pathology_col="cps",
        **kwargs,
    )
    pd.testing.assert_frame_equal(default, renamed)


@pytest.mark.parametrize("module_name", sorted(_HELPERS))
def test_missing_named_column_raises_naming_that_column(module_name: str) -> None:
    """The required-column guard reports the CONFIGURED name. A guard that still
    says 'cogn_global' when the caller asked for 'slope_decline' sends the reader
    to the wrong column."""
    fn = _HELPERS[module_name]
    n = 20
    pb = np.zeros((n, 1, 1))
    df = pd.DataFrame(
        {"cogn_global": np.arange(n) * 1.0, "gpath": np.arange(n) * 0.5}
    )
    with pytest.raises(ValueError, match="slope_decline"):
        fn(pb, df, outcome_col="slope_decline")
    with pytest.raises(ValueError, match="cps"):
        fn(pb, df, pathology_col="cps")
