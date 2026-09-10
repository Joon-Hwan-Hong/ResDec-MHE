"""The alignment objective must take NOTHING from a donor who has no blood, and must be a
statement about WHICH DONOR IS WHICH rather than about magnitudes.

WHY THIS FILE EXISTS AND WHAT IT GUARDS. EXP-359 asked a linear head to REGENERATE an 8-dim serum
signature from the 64-dim attended vector and it never learned it in four configurations.
Reconstruction is a far stronger demand than sharing structure, so this arm replaces it with a
symmetric InfoNCE: a donor's tissue projection should score highest against their OWN blood
projection among the batch's blood projections, and the reverse direction too.

`masked_signature_loss` states three masking properties a plausible implementation gets wrong, and
`test_blood_auxiliary.py` asserts them. All three carry over to the contrastive form and the
contrastive form adds a fourth, because a softmax over a single candidate is identically 1:

* uncovered donors are INDEXED OUT so their gradient is exactly zero, never merely down-weighted;
* the loss averages over COVERED donors, so the effective weight does not depend on how many
  covered donors a batch happened to draw;
* an all-missing batch returns a differentiable zero rather than a NaN;
* a batch with FEWER THAN TWO covered donors has no negatives and returns a differentiable zero.

346 of 516 donors carry at least one ante-mortem assay, so at batch size 24 about 16 donors per
batch participate and none of these cases is hypothetical.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.training.blood_auxiliary import (
    BloodAlignmentProjections,
    content_shuffle_block,
    masked_alignment_loss,
    retrieval_readout,
)

TEMP = 0.1


def _projections(n: int = 6, d_align: int = 4, covered=(0, 2, 3, 5), seed: int = 0):
    """Two batches of raw (un-normalised) projections plus the coverage mask."""
    g = torch.Generator().manual_seed(seed)
    t = torch.randn(n, d_align, generator=g, requires_grad=True)
    b = torch.randn(n, d_align, generator=g, requires_grad=True)
    mask = torch.zeros(n, dtype=torch.bool)
    mask[list(covered)] = True
    return t, b, mask


# --------------------------------------------------------------------------------------------- #
# The four masking properties                                                                    #
# --------------------------------------------------------------------------------------------- #

def test_a_donor_without_blood_contributes_exactly_zero_gradient():
    """THE DEFECT: down-weighting the uncovered rows instead of indexing them out.

    A weighted form (`(w * per_row_loss).sum() / w.sum()`) reads as masking and is not: the
    uncovered rows still enter the softmax as CANDIDATES, so a donor with no blood draw becomes a
    negative for everyone else and the mask is decorative. Exactly zero is the property, not
    approximately zero.
    """
    t, b, mask = _projections()
    loss = masked_alignment_loss(t, b, mask, temperature=TEMP)
    loss.backward()

    assert t.grad is not None and b.grad is not None
    assert torch.count_nonzero(t.grad[~mask]).item() == 0, (
        "a donor with no blood moved the tissue projection; the mask is not masking")
    assert torch.count_nonzero(b.grad[~mask]).item() == 0, (
        "a donor with no blood entered the candidate set; the mask is not masking")
    assert torch.count_nonzero(t.grad[mask]).item() > 0, (
        "covered donors contributed no gradient, so the objective trains on nothing")


def test_the_loss_does_not_depend_on_how_many_uncovered_donors_the_batch_drew():
    """THE DEFECT: reducing over the batch instead of over the covered donors.

    Dividing by `n` rather than by `mask.sum()` makes the effective auxiliary weight a function of
    how many donors in that batch happened to carry an assay, so the same configuration trains
    differently from batch to batch. The same four covered donors padded with a different number of
    uncovered ones must give the SAME loss.
    """
    g = torch.Generator().manual_seed(3)
    t_cov, b_cov = torch.randn(4, 5, generator=g), torch.randn(4, 5, generator=g)

    def pad(n_extra: int) -> torch.Tensor:
        gg = torch.Generator().manual_seed(11)
        t = torch.cat([t_cov, torch.randn(n_extra, 5, generator=gg)])
        b = torch.cat([b_cov, torch.randn(n_extra, 5, generator=gg)])
        mask = torch.zeros(4 + n_extra, dtype=torch.bool)
        mask[:4] = True
        return masked_alignment_loss(t, b, mask, temperature=TEMP)

    assert torch.allclose(pad(0), pad(20), atol=1e-6), (
        "adding uncovered donors changed the loss, so the reduction is over the batch")


def test_an_all_missing_batch_is_zero_and_still_backpropagates():
    """A batch where nobody carries an assay must not crash and must not produce NaN.

    `cross_entropy` over an empty selection is NaN, which poisons every parameter on the first such
    batch. With 346 of 516 donors covered at batch size 24 an all-missing batch is rare rather than
    impossible, and rare is exactly when a NaN is hardest to attribute.
    """
    t, b, mask = _projections(covered=())
    loss = masked_alignment_loss(t, b, mask, temperature=TEMP)
    assert torch.isfinite(loss), "an all-missing batch gave a non-finite loss"
    assert loss.item() == 0.0
    loss.backward()
    assert torch.count_nonzero(t.grad).item() == 0
    assert torch.count_nonzero(b.grad).item() == 0


def test_a_batch_with_one_covered_donor_is_zero_and_still_backpropagates():
    """THE FOURTH PROPERTY, and the one the reconstruction route never needed.

    THE DEFECT: an InfoNCE written with the denominator over NEGATIVES ONLY. With a single covered
    donor there are no negatives, so that denominator is zero and the loss is inf or NaN. Written
    with the positive in the denominator, a softmax over one candidate is identically 1 and the
    term is zero with zero gradient, which is what this asserts: no batch can be scored on a
    retrieval problem that has only one candidate.
    """
    t, b, mask = _projections(covered=(1,))
    loss = masked_alignment_loss(t, b, mask, temperature=TEMP)
    assert torch.isfinite(loss), "one covered donor gave a non-finite loss; check the denominator"
    assert loss.item() == 0.0
    loss.backward()
    assert torch.count_nonzero(t.grad).item() == 0
    assert torch.count_nonzero(b.grad).item() == 0


# --------------------------------------------------------------------------------------------- #
# The objective is about correspondence, and its temperature is a stated hyperparameter           #
# --------------------------------------------------------------------------------------------- #

def test_the_matched_donor_is_the_target_in_both_directions():
    """Perfect correspondence scores near zero; the same vectors mispaired score far above it.

    THE DEFECT this excludes: a one-directional loss. A tissue-to-blood-only objective is satisfied
    by a blood projection that collapses, because nothing scores the blood side's ability to find
    its donor back. Rolling the pairing by one leaves every vector and every norm unchanged and
    only destroys who matches whom, so a loss that does not move under it is not reading
    correspondence at all.
    """
    g = torch.Generator().manual_seed(7)
    z = torch.randn(8, 64, generator=g)
    mask = torch.ones(8, dtype=torch.bool)

    matched = masked_alignment_loss(z, z.clone(), mask, temperature=TEMP)
    mispaired = masked_alignment_loss(z, torch.roll(z.clone(), 1, dims=0), mask, temperature=TEMP)

    assert matched.item() < 0.05, f"an exactly matched pairing did not score near zero: {matched}"
    assert mispaired.item() > matched.item() + 1.0, (
        "rolling the pairing left the loss where it was; the objective is not reading which donor "
        "is which")


def test_the_temperature_is_the_callers_and_changes_the_loss():
    """THE DEFECT: a temperature baked into the function as a literal.

    It is a hyperparameter of the arm and belongs in the config, so a run records the value it
    trained under. A function that ignores the argument would pass every other test in this file.
    """
    t, b, mask = _projections()
    hot = masked_alignment_loss(t, b, mask, temperature=1.0)
    cold = masked_alignment_loss(t, b, mask, temperature=0.05)
    assert not torch.allclose(hot, cold), "the temperature argument did not reach the softmax"
    with pytest.raises(ValueError):
        masked_alignment_loss(t, b, mask, temperature=0.0)


def test_an_integer_mask_is_refused():
    """An integer mask would index ROWS BY POSITION rather than select them, silently."""
    t, b, mask = _projections()
    with pytest.raises(TypeError):
        masked_alignment_loss(t, b, mask.long(), temperature=TEMP)


def test_the_projections_map_both_sides_into_one_space():
    p = BloodAlignmentProjections(d_subject=64, d_blood=10, d_align=32)
    t, b = p(torch.randn(5, 64), torch.randn(5, 10))
    assert t.shape == (5, 32) and b.shape == (5, 32)


def test_the_projections_are_not_part_of_the_deployed_model():
    """They live in the training wrapper, so inference cannot reach them even by accident."""
    import src.models.full_model as fm

    with open(fm.__file__) as fh:
        text = fh.read()
    assert "BloodAlignmentProjections" not in text, (
        "the alignment projections are referenced from the deployed model file; they must live "
        "only in the training wrapper so inference cannot reach them")


# --------------------------------------------------------------------------------------------- #
# The retrieval readout, which GATES every other reading of this arm                             #
# --------------------------------------------------------------------------------------------- #

def test_a_no_information_pairing_retrieves_at_chance():
    """THE DEFECT a readout must not have: scoring above chance on unrelated projections.

    A statistic that cannot return chance for a pairing that carries nothing cannot certify that
    the objective trained, and 'the objective trained' is the gate every other number in this arm
    hangs off.
    """
    rng = np.random.default_rng(0)
    n = 120
    out = retrieval_readout(
        torch.as_tensor(rng.normal(size=(n, 16)), dtype=torch.float32),
        torch.as_tensor(rng.normal(size=(n, 16)), dtype=torch.float32),
        n_candidates=16, n_groups=200, n_perm=200, seed=1,
    )
    assert abs(out["top1_in_candidate_set"] - out["chance_in_candidate_set"]) < 0.04, (
        f"unrelated projections scored {out['top1_in_candidate_set']:.4f} against a chance of "
        f"{out['chance_in_candidate_set']:.4f}")
    assert out["p_vs_permuted_pairing"] > 0.05, (
        "unrelated projections cleared their own permutation null")
    assert abs(out["mean_percentile_rank"] - 0.5) < 0.06


def test_a_perfect_pairing_retrieves_every_donor():
    rng = np.random.default_rng(2)
    z = torch.as_tensor(rng.normal(size=(80, 16)), dtype=torch.float32)
    out = retrieval_readout(z, z.clone(), n_candidates=16, n_groups=100, n_perm=100, seed=1)
    assert out["top1_in_candidate_set"] == pytest.approx(1.0)
    assert out["top1_whole_fold"] == pytest.approx(1.0)
    assert out["p_vs_permuted_pairing"] <= 1.0 / 101


def test_the_readout_reports_the_denominator_it_computed_within():
    """346 of 516 donors carry an assay, so a retrieval accuracy without its n is unreadable."""
    rng = np.random.default_rng(3)
    z = torch.as_tensor(rng.normal(size=(37, 8)), dtype=torch.float32)
    out = retrieval_readout(z, z.clone(), n_candidates=16, n_groups=20, n_perm=20, seed=1)
    assert out["n_covered_donors"] == 37
    assert out["chance_whole_fold"] == pytest.approx(1.0 / 37)
    assert out["chance_in_candidate_set"] == pytest.approx(1.0 / 16)


def test_a_fold_with_fewer_donors_than_the_candidate_set_still_reports_its_own_chance():
    """Partial coverage is the sample. A fold with 9 covered donors is scored over 9 candidates and
    its chance is 1/9, not the 1/16 a batch would have given."""
    rng = np.random.default_rng(4)
    z = torch.as_tensor(rng.normal(size=(9, 8)), dtype=torch.float32)
    out = retrieval_readout(z, z.clone(), n_candidates=16, n_groups=20, n_perm=20, seed=1)
    assert out["n_candidates"] == 9
    assert out["chance_in_candidate_set"] == pytest.approx(1.0 / 9)


# --------------------------------------------------------------------------------------------- #
# The permuted-pairing control                                                                   #
# --------------------------------------------------------------------------------------------- #

def _block(patterns: dict[tuple[int, ...], int], n_plat: int = 3):
    """`{sid: [components..., bits...]}`, with a stated number of donors per coverage pattern.

    A bit of 1 means MISSING, matching what the loaders write, so a covered donor has at least one
    zero among the trailing bits.
    """
    rng = np.random.default_rng(0)
    block, k = {}, 0
    for bits, count in patterns.items():
        for _ in range(count):
            v = torch.zeros(2 * n_plat)
            present = torch.as_tensor([1.0 - b for b in bits])
            v[:n_plat] = torch.as_tensor(rng.normal(size=n_plat), dtype=torch.float32) * present
            v[n_plat:] = torch.as_tensor(bits, dtype=torch.float32)
            block[f"R{k}"] = v
            k += 1
    return block, list(range(n_plat, 2 * n_plat))


def test_the_shuffle_holds_every_donors_coverage_pattern_and_moves_only_content():
    """THE DEFECT: a uniform permutation over the union-covered set moves the PATTERN too.

    346 donors carry an assay across 12 distinct patterns of sizes
    [74, 58, 55, 54, 27, 20, 19, 14, 10, 9, 5, 1], so a uniform draw leaves a donor's own pattern
    with probability 0.1393. Coverage is outcome-selected (SomaScan carriers differ from
    non-carriers on the fold-0 residual at Cohen d -0.5695, p 2.22e-08), so a control whose bits
    are somebody else's lets the ARM win by encoding who was assayed.
    """
    block, bits = _block({(0, 1, 0): 5, (0, 0, 1): 4, (1, 1, 1): 3})
    out, meta = content_shuffle_block(block, bits, seed=42, fold=0)

    for sid, v in block.items():
        assert torch.equal(v[bits], out[sid][bits]), f"{sid}'s missingness bits moved"
    assert meta["n_covered"] == 9 and meta["n_uncovered"] == 3
    assert meta["n_pattern_groups"] == 2
    assert sorted(meta["pattern_group_sizes"], reverse=True) == [5, 4]


def test_the_shuffle_is_a_derangement_so_no_covered_donor_keeps_their_own_blood():
    """A plain shuffle leaves about one donor per group holding their own row.

    That is the treatment happening inside the control, which is the one thing a control may not do.
    """
    block, bits = _block({(0, 1, 0): 6, (0, 0, 1): 5})
    out, meta = content_shuffle_block(block, bits, seed=42, fold=0)
    comps = list(range(3))
    for sid, v in block.items():
        assert not torch.equal(v[comps], out[sid][comps]), f"{sid} kept their own blood"
    assert meta["n_fixed_points"] == 0


def test_a_donor_whose_pattern_is_unique_keeps_their_row_and_is_counted():
    """One of the 346 donors at fold 0 is the only carrier of their pattern and cannot be moved.

    Reporting it is the point: a control with unreported treated rows is worse than one with
    reported ones.
    """
    block, bits = _block({(0, 1, 1): 1, (0, 0, 1): 4})
    out, meta = content_shuffle_block(block, bits, seed=42, fold=0)
    assert torch.equal(block["R0"], out["R0"]), "a singleton pattern was somehow moved"
    assert meta["n_fixed_points"] == 1


def test_an_uncovered_donor_is_untouched_by_the_shuffle():
    block, bits = _block({(1, 1, 1): 4, (0, 0, 1): 3})
    out, _ = content_shuffle_block(block, bits, seed=42, fold=0)
    for sid, v in block.items():
        if float(v[bits].min()) != 0.0:
            assert torch.equal(v, out[sid])


def test_the_shuffle_is_seeded_and_its_digest_records_which_one_ran():
    block, bits = _block({(0, 1, 0): 8, (0, 0, 1): 7})
    a, ma = content_shuffle_block(block, bits, seed=42, fold=0)
    b, mb = content_shuffle_block(block, bits, seed=42, fold=0)
    c, mc = content_shuffle_block(block, bits, seed=21, fold=0)
    d, md = content_shuffle_block(block, bits, seed=42, fold=1)
    assert ma["sha256"] == mb["sha256"]
    assert all(torch.equal(a[s], b[s]) for s in block)
    assert mc["sha256"] != ma["sha256"], "the run seed did not reach the shuffle"
    assert md["sha256"] != ma["sha256"], "the fold did not reach the shuffle"


# --------------------------------------------------------------------------------------------- #
# Wiring into the training wrapper                                                                #
# --------------------------------------------------------------------------------------------- #

@pytest.fixture
def cfg(default_config_path):
    """The deployed module config with the deterministic head, mirroring the sibling test file."""
    from omegaconf import OmegaConf

    base = OmegaConf.load(default_config_path)
    OmegaConf.set_struct(base, False)
    OmegaConf.set_struct(base.model, False)
    base.model.n_genes = 4785
    base.model.n_cell_types = 31
    base.model.head = OmegaConf.create({"type": "deterministic", "d_hidden": 32})
    base.model.resdec_head = OmegaConf.create({"d_metadata": 8, "n_heads": 4})
    base.training.lr = 0.0015
    base.training.weight_decay = 5.6e-6
    return base


N_DONORS, N_PLATFORMS = 12, 3
BLOCK_WIDTH = N_PLATFORMS * 1 + N_PLATFORMS      # one component plus one bit per platform


# THE PLATFORMS OVERLAP AND THE LAST ONE IS THE SMALLEST, deliberately. Donors 0-5 carry platform
# 0, donors 4-9 carry platform 1 and donors 0-2 carry platform 2, so the UNION is 10 of 12 while
# the last platform alone is 3. A coverage rule that reads only the trailing bit therefore reports
# 3 where the answer is 10, which is the shape of the defect that once logged a five-platform arm's
# coverage as 136 donors when the union was 346.
COVERAGE = {0: range(0, 6), 1: range(4, 10), 2: range(0, 3)}
N_COVERED = 10


def _stacked_key_npz(path, n_folds: int = 2):
    """A file with the multi-assay schema: one component and one missingness bit per platform."""
    rng = np.random.default_rng(0)
    has = np.zeros((n_folds, N_DONORS, N_PLATFORMS), dtype=bool)
    for p_idx, donors in COVERAGE.items():
        has[:, list(donors), p_idx] = True
    sig = np.zeros((n_folds, N_DONORS, BLOCK_WIDTH), dtype=np.float32)
    sig[:, :, :N_PLATFORMS] = rng.normal(size=(n_folds, N_DONORS, N_PLATFORMS)) * has
    sig[:, :, N_PLATFORMS:] = (~has).astype(np.float32)
    np.savez(path, signature=sig, has_platform=has,
             platforms=np.array([f"p{i}" for i in range(N_PLATFORMS)], dtype=object),
             k_per_platform=np.ones(N_PLATFORMS, dtype=int),
             subject_ids=np.array([f"R{i}" for i in range(N_DONORS)], dtype=object))
    return path


def _align_cfg(cfg, tmp_path, *, permute: bool = False, weight: float = 1.0):
    from omegaconf import OmegaConf

    npz = _stacked_key_npz(tmp_path / "stacked_key.npz")
    cfg.model.resdec_head.d_metadata = 8 + BLOCK_WIDTH
    cfg.data.fold = 0
    cfg.data.serum_film = OmegaConf.create({"path": str(npz)})
    cfg.data.blood_align_weight = weight
    cfg.data.blood_align_temperature = 0.1
    cfg.data.blood_align_dim = 8
    cfg.data.blood_align_permute = permute
    cfg.experiment.seed = 42
    return cfg


def _module(cfg):
    from src.training.resdec_lightning_module import ResDecLightningModule

    return ResDecLightningModule(cfg)


def test_an_alignment_checkpoint_loads_into_a_module_that_has_no_projections(cfg, tmp_path):
    """THE DEFECT: Lightning saves the WHOLE module, so g_t and g_b ARE in the checkpoint.

    Every transport and interpretability driver rebuilds the deployed module from the deployed
    config, which sets no alignment and therefore builds no projections, and loads with
    strict=True. This is the same failure the auxiliary head produced on the first SEA-AD transport,
    and it is fixed at `on_load_checkpoint` rather than by loosening a consumer to strict=False,
    which would stop catching every other unexpected key.
    """
    trained = _module(_align_cfg(cfg, tmp_path))
    assert trained.blood_align is not None, "the producer built no projections; the test is vacuous"
    ckpt = {"state_dict": trained.state_dict()}
    assert any(k.startswith("blood_align.") for k in ckpt["state_dict"]), (
        "the projections are absent from the state dict, so this test is vacuous")

    cfg.data.blood_align_weight = 0.0
    deployed = _module(cfg)
    assert deployed.blood_align is None
    deployed.on_load_checkpoint(ckpt)
    assert not [k for k in ckpt["state_dict"] if "blood_align" in k], (
        "the hook left the alignment keys behind; its prefix no longer matches what the producer "
        "registers")
    deployed.load_state_dict(ckpt["state_dict"], strict=True)


def test_resuming_an_alignment_run_keeps_its_projections(cfg, tmp_path):
    """The strip is conditional on what the module IS, so a resumed run does not reinitialise."""
    trained = _module(_align_cfg(cfg, tmp_path))
    ckpt = {"state_dict": trained.state_dict()}
    resumed = _module(_align_cfg(cfg, tmp_path))
    resumed.on_load_checkpoint(ckpt)
    assert any(k.startswith("blood_align.") for k in ckpt["state_dict"]), (
        "the keys were stripped from a module that HAS the projections; a resume would lose them")
    resumed.load_state_dict(ckpt["state_dict"], strict=True)
    assert torch.equal(resumed.blood_align.g_t.weight, trained.blood_align.g_t.weight)


def _batch(mod, n: int = 6, first: int = 0):
    """A minimal batch carrying only what the alignment term reads."""
    sids = [f"R{i}" for i in range(first, first + n)]
    block = torch.stack([mod._align_blood[s] for s in sids])
    md = torch.cat([torch.zeros(n, 8), block], dim=1)
    return {"subject_ids": sids, "metadata": md}


def test_the_block_the_term_reads_is_the_one_the_batch_carries(cfg, tmp_path):
    """THE DEFECT: the alignment term and the FiLM path silently conditioned on different numbers.

    They arrive by two routes. The datamodule appends the fold's block to the metadata vector; this
    module reads the same file itself, because the permuted control has to pair a donor with
    ANOTHER donor's row at a fixed cohort-wide mapping, which a batch-local shuffle cannot express.
    Two routes to one quantity is where a divergence hides, so the equality is asserted per batch.
    """
    mod = _module(_align_cfg(cfg, tmp_path))
    good = _batch(mod)
    attended = torch.randn(len(good["subject_ids"]), int(cfg.model.d_fused))
    mod._align_projections(attended, good)          # must not raise

    bad = dict(good)
    bad["metadata"] = good["metadata"].clone()
    bad["metadata"][0, 8] += 1.0
    with pytest.raises(RuntimeError, match="does not match the one in the batch"):
        mod._align_projections(attended, bad)


def test_the_control_gives_a_donor_another_donors_row_and_leaves_coverage_alone(cfg, tmp_path):
    """Arm and control differ in ONE variable: whose blood a donor is given."""
    arm = _module(_align_cfg(cfg, tmp_path))
    ctrl = _module(_align_cfg(cfg, tmp_path, permute=True))
    batch = _batch(arm, n=N_DONORS)
    attended = torch.randn(N_DONORS, int(cfg.model.d_fused))

    _, b_arm, cov_arm = arm._align_projections(attended, batch)
    _, b_ctrl, cov_ctrl = ctrl._align_projections(attended, batch)

    assert torch.equal(cov_arm, cov_ctrl), "the control moved coverage as well as content"
    assert not torch.allclose(b_arm, b_ctrl), "the control gave every donor their own blood back"
    assert ctrl._align_perm["permuted"] and ctrl._align_perm["sha256"]
    assert arm._align_perm["permuted"] is False


def test_the_covered_count_reads_every_platform_bit_not_the_last_one(cfg, tmp_path):
    """THE DEFECT: reading the LAST missingness bit counts only the last platform's donors.

    On the five-platform block that is monocyte at 136 donors where the union is 346, and it was
    logged as the arm's coverage once already.
    """
    mod = _module(_align_cfg(cfg, tmp_path))
    assert sum(mod._align_covered.values()) == N_COVERED, (
        "the covered count is not the union over platforms; reading only the trailing bit "
        "would give {} here".format(len(COVERAGE[N_PLATFORMS - 1])))


def test_a_block_width_that_disagrees_with_d_metadata_is_refused(cfg, tmp_path):
    """The term slices the block out of the metadata vector, so a mismatch must fail, not shift."""
    bad = _align_cfg(cfg, tmp_path)
    bad.model.resdec_head.d_metadata = 8 + BLOCK_WIDTH + 1
    with pytest.raises(ValueError, match="d_metadata"):
        _module(bad)


def test_an_alignment_arm_without_the_block_is_refused(cfg, tmp_path):
    cfg.data.blood_align_weight = 1.0
    cfg.data.blood_align_temperature = 0.1
    cfg.data.fold = 0
    with pytest.raises(ValueError, match="serum_film"):
        _module(cfg)


def test_a_temperature_that_was_never_set_is_refused(cfg, tmp_path):
    bad = _align_cfg(cfg, tmp_path)
    bad.data.blood_align_temperature = 0.0
    with pytest.raises(ValueError, match="temperature"):
        _module(bad)


def test_an_untrained_arm_sits_on_its_own_initialisation(cfg, tmp_path):
    """The drift figure is what separates 'never trained' from 'trained and cannot retrieve'.

    EXP-359's auxiliary head sat at 0.980 of a fresh initialisation and its null was read as being
    about blood. A freshly built module must report zero drift, or the diagnostic cannot detect it.
    """
    mod = _module(_align_cfg(cfg, tmp_path))
    drift = mod._alignment_drift()
    assert drift["drift_g_t"] == pytest.approx(0.0)
    assert drift["drift_g_b"] == pytest.approx(0.0)
    with torch.no_grad():
        mod.blood_align.g_t.weight.add_(torch.ones_like(mod.blood_align.g_t.weight))
    assert mod._alignment_drift()["drift_g_t"] > 0.0


# --------------------------------------------------------------------------------------------- #
# The control must differ from the arm in CONTENT ONLY, which means the exact coverage pattern     #
# --------------------------------------------------------------------------------------------- #

def test_the_control_leaves_every_donors_coverage_pattern_exactly_as_it_was(cfg, tmp_path):
    """THE DEFECT: permuting over the UNION-covered set scrambles WHICH platforms a donor has.

    346 donors carry at least one assay and they hold 12 distinct coverage patterns, sizes
    [74, 58, 55, 54, 27, 20, 19, 14, 10, 9, 5, 1]. A uniform permutation over that set preserves a
    donor's pattern with probability 0.1393, so 86 percent of donors receive a row whose
    missingness bits are somebody else's.

    THAT IS NOT A CONTENT CONTROL, because coverage is outcome-selected: within these same 346
    donors, SomaScan carriers differ from non-carriers on the fold-0 residual at Cohen d -0.5695,
    Mann-Whitney p 2.22e-08. The arm's `g_b` would see each donor's true pattern and the control's a
    scrambled one, so the arm could beat the control, and clear the pre-registered retrieval gate,
    by encoding WHO WAS ASSAYED rather than what their blood says. That route needs no blood
    measurement at all.

    Dropping the bits from the projection's input does not fix it either: the loader fills absent
    components with 0.0, so the pattern is encoded twice in the row.
    """
    arm = _module(_align_cfg(cfg, tmp_path))
    ctrl = _module(_align_cfg(cfg, tmp_path, permute=True))
    bits = slice(-N_PLATFORMS, None)

    for sid in arm._align_blood:
        own = arm._align_blood[sid][bits]
        got = ctrl._align_paired[sid][bits]
        assert torch.equal(own, got), (
            f"{sid} received another donor's missingness bits; the control moved coverage as well "
            f"as content and the contrast would answer neither")


def test_the_control_is_a_derangement_inside_every_movable_pattern_group(cfg, tmp_path):
    """A plain shuffle leaves about one donor per group holding their own blood.

    That is treatment inside a control whose entire purpose is that the treatment did not happen.
    Donors whose pattern is unique to them cannot be moved and keep their own row; they are counted
    in the digest rather than hidden, which is what the fixed-point figure is for.
    """
    arm = _module(_align_cfg(cfg, tmp_path))
    ctrl = _module(_align_cfg(cfg, tmp_path, permute=True))
    comps = slice(0, N_PLATFORMS)
    bits = slice(-N_PLATFORMS, None)

    groups: dict[tuple, list[str]] = {}
    for sid, v in arm._align_blood.items():
        if float(v[bits].min()) == 0.0:               # covered on at least one platform
            groups.setdefault(tuple(v[bits].tolist()), []).append(sid)

    movable = [s for g in groups.values() if len(g) > 1 for s in g]
    singletons = [s for g in groups.values() if len(g) == 1 for s in g]
    assert movable and singletons, (
        "the fixture has no movable group or no singleton group, so this test is vacuous")

    for sid in movable:
        assert not torch.equal(arm._align_blood[sid][comps], ctrl._align_paired[sid][comps]), (
            f"{sid} kept their own blood inside a group that could have moved it")
    for sid in singletons:
        assert torch.equal(arm._align_blood[sid][comps], ctrl._align_paired[sid][comps]), (
            f"{sid} is the only donor with their pattern, so their row cannot move")
    assert ctrl._align_perm["n_fixed_points"] == len(singletons)
    assert ctrl._align_perm["n_pattern_groups"] == len(groups)


def test_an_uncovered_donor_is_left_alone_by_the_control(cfg, tmp_path):
    ctrl = _module(_align_cfg(cfg, tmp_path, permute=True))
    arm = _module(_align_cfg(cfg, tmp_path))
    for sid, v in arm._align_blood.items():
        if float(v[-N_PLATFORMS:].min()) != 0.0:      # no platform at all
            assert torch.equal(v, ctrl._align_paired[sid])


def test_the_training_loss_reported_beside_an_epoch_is_that_epochs_own(cfg, tmp_path):
    """THE DEFECT: Lightning runs validation BEFORE `on_train_epoch_end`.

    Taking the epoch mean in that hook writes epoch N-1's loss beside epoch N's retrieval, so every
    row but the last describes the wrong epoch. The mean is therefore taken in the readout, and the
    hook only clears.
    """
    mod = _module(_align_cfg(cfg, tmp_path))
    mod._align_train_loss.extend([1.0, 2.0, 3.0])
    mod._align_train_epoch = float("nan")
    # what the readout does, in isolation from the Lightning loop
    import numpy as np_
    mod._align_train_epoch = (float(np_.mean(mod._align_train_loss))
                              if mod._align_train_loss else float("nan"))
    assert mod._align_train_epoch == pytest.approx(2.0)
    mod.on_train_epoch_end()
    assert mod._align_train_loss == [], "the hook must clear, so the next epoch starts empty"
    assert mod._align_train_epoch == pytest.approx(2.0), "the hook must not overwrite the mean"
