"""Unit tests for the shared importance-vector helper.

``per_ct_importance`` + ``per_gene_importance`` are the single shared abs-mean
aggregators that the new model-agnostic methods and the existing attribution
methods use, so per-CT/per-gene fields are computed identically. Ground truth =
the ``global_importance`` and ``per_ct_importance`` variables of
``captum_composite_attribution.summarize``
(``global_importance = abs(attr).mean(axis=(0,1))`` [G];
``per_ct_importance = abs(attr).mean(axis=0)`` [C,G]).
"""
from __future__ import annotations

import numpy as np
import pytest

from src.analysis.whole_model.importance_vectors import (
    per_ct_importance,
    per_gene_importance,
)


def _fixture_attr() -> np.ndarray:
    # [N=3, C=4, G=5] with SIGNED values (the helper must take |.| before the mean).
    rng = np.random.default_rng(0)
    return rng.standard_normal((3, 4, 5)).astype(np.float64)


def test_per_ct_importance_is_abs_mean_over_subjects():
    attr = _fixture_attr()
    out = per_ct_importance(attr)
    assert out.shape == (4, 5)  # [C, G]
    np.testing.assert_allclose(out, np.abs(attr).mean(axis=0))


def test_per_gene_importance_is_abs_mean_over_subjects_and_cts():
    attr = _fixture_attr()
    out = per_gene_importance(attr)
    assert out.shape == (5,)  # [G]
    np.testing.assert_allclose(out, np.abs(attr).mean(axis=(0, 1)))


def test_takes_absolute_value_before_the_mean():
    # A gene whose signed attributions cancel across subjects must still carry its
    # magnitude (proves |.| is applied BEFORE the mean, not after).
    attr = np.zeros((2, 1, 3))
    attr[0, 0, :] = [1.0, -2.0, 3.0]
    attr[1, 0, :] = [-1.0, 2.0, -3.0]  # signed mean over subjects = 0
    np.testing.assert_allclose(per_ct_importance(attr)[0], [1.0, 2.0, 3.0])
    np.testing.assert_allclose(per_gene_importance(attr), [1.0, 2.0, 3.0])


def test_deterministic():
    attr = _fixture_attr()
    np.testing.assert_array_equal(per_ct_importance(attr), per_ct_importance(attr))
    np.testing.assert_array_equal(per_gene_importance(attr), per_gene_importance(attr))


def test_rejects_non_3d_input():
    with pytest.raises(ValueError):
        per_ct_importance(np.zeros((3, 4)))
    with pytest.raises(ValueError):
        per_gene_importance(np.zeros((3, 4, 5, 6)))


def test_reproduces_captum_p6_mean_abs_attribution():
    # The helper must reproduce the EXACT fields the P6 consensus consumes. Import
    # the real captum summarize() (the ground truth) and assert the helper's
    # per-(CT,gene) and global per-gene values equal the mean_abs_attribution it
    # emits in top_genes_per_cell_type / top_global_genes.
    from scripts.resdec_mhe.interpretability.captum_composite_attribution import (
        summarize,
    )

    attr = _fixture_attr()  # [3, 4, 5]
    ct_names = [f"CT{c}" for c in range(4)]
    gene_names = [f"G{g}" for g in range(5)]
    summ = summarize(
        attr_npz_path=None,
        ct_names=ct_names,
        gene_names=gene_names,
        top_k=5,
        attr=attr,
    )

    pcg = per_ct_importance(attr)   # [C, G]
    pg = per_gene_importance(attr)  # [G]
    for c, ct in enumerate(ct_names):
        for entry in summ["top_genes_per_cell_type"][ct]:
            g = gene_names.index(entry["gene"])
            assert entry["mean_abs_attribution"] == pytest.approx(float(pcg[c, g]))
    for entry in summ["top_global_genes"]:
        g = gene_names.index(entry["gene"])
        assert entry["mean_abs_attribution"] == pytest.approx(float(pg[g]))


def test_preserves_float32_dtype_no_upcast():
    # Production attributions are saved float32; the helper must NOT upcast to
    # float64 (a "numerical safeguard" cast would silently diverge from summarize(),
    # which means the same float32 array with a float32 accumulator). Lock the dtype
    # + bit-exact agreement with the ground truth on the identical float32 array.
    from scripts.resdec_mhe.interpretability.captum_composite_attribution import (
        summarize,
    )

    attr = _fixture_attr().astype(np.float32)
    pcg = per_ct_importance(attr)
    pg = per_gene_importance(attr)
    assert pcg.dtype == np.float32
    assert pg.dtype == np.float32

    ct_names = [f"CT{c}" for c in range(4)]
    gene_names = [f"G{g}" for g in range(5)]
    summ = summarize(
        attr_npz_path=None,
        ct_names=ct_names,
        gene_names=gene_names,
        top_k=5,
        attr=attr,
    )
    # summarize stores float(float32_value) (lossless widening), so casting the
    # helper's float32 back to Python float must match EXACTLY (not just approx).
    for c, ct in enumerate(ct_names):
        for entry in summ["top_genes_per_cell_type"][ct]:
            g = gene_names.index(entry["gene"])
            assert float(pcg[c, g]) == entry["mean_abs_attribution"]
    for entry in summ["top_global_genes"]:
        g = gene_names.index(entry["gene"])
        assert float(pg[g]) == entry["mean_abs_attribution"]
