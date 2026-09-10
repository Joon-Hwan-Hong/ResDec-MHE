"""PyTorch Lightning wrapper composing the existing CognitiveResilienceModel
encoder with the ResDec-MHE head (N-stage composer, N ∈ {1, 2, 3},
default 1, with aug-U uncertainty-weighted auxiliary losses).

Scope
-----
- Encoder: existing ``CognitiveResilienceModel`` (unchanged), built via
  :func:`build_model_from_config`. Forward returns a dict with ``attended``
  ``[B, d_fused]`` — this is the subject embedding consumed by the head.
- Head: :class:`ResDecMHEHead` (FiLM + N × [NPTStage wrapped in TabM with
  cross-stage attention for stages k > 1] + per-stage scalar readouts).
- Loss: composite residual MSE + N detached-residual aux losses
  (``L_main + Σ_k λ_k·L_aux_k``). For N >= 2, ``L_aux_{k>=2}`` uses the
  aug-U weighting ``w(σ) = 1/(σ² + sigma_eps)`` with a **weighted-mean**
  reduction (``(w·diff²).sum() / w.sum()``) so a single confident subject
  cannot dominate the loss. TabPFN predictions / σ are loaded from per-fold
  caches (see ``_load_tabpfn_caches``).
- Optimizer: AdamW with cosine annealing + linear warmup.

Metadata wiring
---------------
ResDecMHEHead consumes an 8-dim metadata vector (APOE/sex/age FiLM conditioning)
populated by the datamodule via ``src.data.tabpfn_input.load_metadata_vector``.
Age is z-scored with fold-train-only ``age_mean``/``age_std`` to avoid val
leakage. A zero-tensor fallback remains for tests / legacy callers that
construct minimal batches without metadata (FiLM initialises near-identity,
so zeros → no-op at init).
"""
from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

import lightning.pytorch as pl
import numpy as np
import torch
from omegaconf import DictConfig

from src.data.tabpfn_input import METADATA_FIELDS
from src.models.full_model import build_model_from_config
from src.models.resdec_head.resdec_mhe_head import (
    DEFAULT_K_TABM,
    DEFAULT_N_STAGES,
    ResDecMHEHead,
)
from src.training.blood_auxiliary import (
    BloodAlignmentProjections,
    BloodAuxiliaryHead,
    content_shuffle_block,
    masked_alignment_loss,
    masked_signature_loss,
    retrieval_readout,
)
from src.training.losses import mse_loss
from src.training.trajectory_loss import (
    VALID_REDUCTIONS,
    trajectory_predictions,
    trajectory_visit_loss,
    within_donor_r2,
)
from src.training.utils import build_cosine_warmup_scheduler

logger = logging.getLogger(__name__)

# Numerical floor for the aug-U per-subject weighting w(σ) = 1 / (σ² + eps).
# 1e-6 is small enough not to distort well-calibrated σ (median σ≈0.3 in the
# TabPFN-2.6 cache → σ² + 1e-6 ≈ σ²) but large enough to keep w bounded when
# σ → 0 from a pathologically confident subject (w ≤ 1e6).
DEFAULT_SIGMA_EPS = 1e-6

# Keys required by the encoder's forward (mirrors
# CognitiveResilienceLightningModule._batch_to_model_kwargs).
# Public constant: shared with interpretability modules
# (src/analysis/resdec_ccc_importance.py, scripts/resdec_mhe/interpretability/
# ccc_composite_attribution.py). Do not duplicate — import from here.
ENCODER_KWARG_KEYS = (
    "region_pseudobulk",
    "region_mask",
    "pseudobulk",
    "ccc_edge_index",
    "ccc_edge_type",
    "ccc_edge_attr",
    "cell_type_mask",
    "pathology",
    "cognition",
    "cell_data",
    "cell_offsets",
)


class ResDecLightningModule(pl.LightningModule):
    """Lightning wrapper: encoder (unchanged) → ResDec-MHE head.

    Args:
        config: OmegaConf DictConfig with ``model`` and ``training`` sections.
            ``config.model.resdec_head.d_metadata`` controls the FiLM input
            dimension. ``d_subject`` for the head is inferred from
            ``config.model.d_fused`` (the encoder's attended-vector dim).
    """

    def __init__(self, config: DictConfig):
        super().__init__()
        # ResDec-MHE runs with the deterministic head; no guide/config to
        # persist via Lightning's hparams machinery.
        self.save_hyperparameters(ignore=["config"])
        self.config = config

        # Build encoder — existing model, no modifications. The deterministic
        # prediction head is still built (it lives at self.encoder.prediction_head),
        # but we ignore its scalar output; the ResDec-MHE head reads `attended`
        # directly.
        model_cfg = config.model
        # ---- ante-mortem blood as TOKENS inside the encoder's cross-attention ---------------- #
        # The block reaches the batch exactly as the FiLM arms' does, appended to the 8 deployed
        # metadata fields by the datamodule, so a token arm and a FiLM arm can be fed element-wise
        # identical blood. What differs is where it is read: the tokens sit on the key-value side of
        # both pairwise attentions, so a cell type's representation is built partly out of the
        # donor's blood rather than scaled by it afterwards.
        _bt_cfg = (model_cfg.get("blood_tokens", {}) or {})
        self._blood_tokens_enabled = bool(_bt_cfg.get("enabled", False))
        if self._blood_tokens_enabled:
            _sf = (config.get("data", {}) or {}).get("serum_film")
            if _sf is None:
                raise ValueError(
                    "model.blood_tokens.enabled is set with no data.serum_film block, so nothing "
                    "would put the ante-mortem columns in the batch and the tokens would be built "
                    "from a block that never arrives.")
            if str(_sf.get("path")) != str(_bt_cfg.get("path")):
                raise ValueError(
                    f"model.blood_tokens.path ({_bt_cfg.get('path')}) and data.serum_film.path "
                    f"({_sf.get('path')}) name different files. The first decides how the block is "
                    f"sliced into platforms and the second decides what the block CONTAINS; a "
                    f"disagreement builds tokens out of the wrong columns.")
        self.encoder = build_model_from_config(model_cfg)

        # Encoder's own prediction_head is bypassed under ResDec-MHE: we consume the
        # 'attended' subject embedding directly and feed it to self.head. Freeze the
        # prediction_head so it gets no gradient; configure_optimizers also filters
        # requires_grad=False params out of AdamW, so no optimizer state is allocated.
        if hasattr(self.encoder, "prediction_head"):
            for p in self.encoder.prediction_head.parameters():
                p.requires_grad_(False)

        # d_subject == d_fused: the encoder's PathologyStratifiedAttention
        # returns `attended` of shape [B, d_fused]. (Not d_embed * 2 — verified
        # against src/models/fusion/pathology_attention.py.)
        d_subject = int(model_cfg.d_fused)
        resdec_cfg = model_cfg.get("resdec_head", {}) or {}
        d_metadata = int(resdec_cfg.get("d_metadata", len(METADATA_FIELDS)))
        n_heads = int(resdec_cfg.get("n_heads", 4))
        n_hc_streams = int(resdec_cfg.get("n_hc_streams", 4))
        lambda_init = float(resdec_cfg.get("lambda_init", 0.8))
        # N-stage composer knobs; defaults match the canonical configuration.
        k_tabm = int(resdec_cfg.get("k_tabm", DEFAULT_K_TABM))
        n_stages = int(resdec_cfg.get("n_stages", DEFAULT_N_STAGES))
        # Ablation flags. use_film / use_hyper_conn default True (canonical keeps
        # FiLM + HyperConnection). use_diff_attn defaults FALSE: canonical is
        # vanilla MHA and DifferentialAttention is ablation-only, so a config that
        # omits the flag gets vanilla MHA. (The prior True default silently built
        # DiffAttn in the flag-omitting ablation configs, confounding those runs;
        # the affected ablation numbers, e.g. no-TabPFN R2=0.266, get re-run and
        # corrected at the Stage-3a TabPFN-3 migration.)
        # ---- trajectory arm switch, resolved BEFORE the head is built ----------------- #
        # `model.resdec_head.trajectory` builds the second readout; `data.trajectory` supplies the
        # per-visit cache the loss needs. They are consumed by different objects, so both exist,
        # and a run that sets one without the other is refused rather than half-configured: a head
        # with a rate output and no visit target trains that output on nothing, and a visit cache
        # with no rate output silently falls back to the deployed arm while the config says
        # otherwise.
        _data_cfg_probe = config.get("data", {}) or {}
        self._trajectory = bool(resdec_cfg.get("trajectory", False))
        _has_visit_cache = _data_cfg_probe.get("trajectory") is not None
        if self._trajectory != _has_visit_cache:
            raise ValueError(
                "model.resdec_head.trajectory and data.trajectory must be set together: got "
                f"head={self._trajectory}, data cache={_has_visit_cache}. The first builds the "
                "rate readout and the second supplies the per-visit target it is trained on, so "
                "either alone runs an arm nobody specified."
            )
        traj_cfg = _data_cfg_probe.get("trajectory") or {}
        self._visit_reduction = str(traj_cfg.get("visit_loss_reduction", "donor"))
        if self._trajectory and self._visit_reduction not in VALID_REDUCTIONS:
            raise ValueError(
                f"data.trajectory.visit_loss_reduction must be one of {VALID_REDUCTIONS}; got "
                f"{self._visit_reduction!r}. The two weight the cohort differently."
            )
        # Weight on the extra plain-MSE term against the level at death. 0 by default, so the arm's
        # loss is the per-visit term alone: the near-death visit is already IN that term for the
        # 365 of 516 donors whose last visit is within a year, and a non-zero default would
        # double-count it.
        self._level_anchor_weight = float(traj_cfg.get("level_anchor_weight", 0.0) or 0.0)
        # WHERE the level output is defined, in years before death. 0.0 is death, which is the
        # deployed level target's anchor and the only value at which this arm's level is comparable
        # with that arm's numbers.
        self._anchor_lag_years = float(traj_cfg.get("anchor_lag_years", 0.0) or 0.0)
        # Degree of the trajectory in time. Only a straight line is built. A quadratic has about 7
        # points of visit variance available to it, measured on the donors with five or more
        # visits (0.9167 against a linear 0.8480), and it needs one more readout and one more term;
        # it is refused explicitly rather than silently ignored so a config asking for it fails
        # instead of training a line and reporting a curve.
        _degree = int(traj_cfg.get("degree", 1) or 1)
        if self._trajectory and _degree != 1:
            raise NotImplementedError(
                f"data.trajectory.degree={_degree} is not built. Only degree 1, a straight line in "
                "time, exists today. A quadratic is a real extension with about 7 points of visit "
                "variance available to it, and it needs a curvature readout and a term in the "
                "prediction; see section 9 of the trajectory head design."
            )

        use_film = bool(resdec_cfg.get("use_film", True))
        use_diff_attn = bool(resdec_cfg.get("use_diff_attn", False))
        use_hyper_conn = bool(resdec_cfg.get("use_hyper_conn", True))
        aux_lambdas = list(resdec_cfg.get("aux_lambdas", [1.0] * n_stages))
        if len(aux_lambdas) != n_stages:
            raise ValueError(
                f"resdec_head.aux_lambdas must have exactly n_stages={n_stages} "
                f"entries; got {len(aux_lambdas)}: {aux_lambdas}"
            )
        self._n_stages = n_stages
        self._aux_lambdas: tuple[float, ...] = tuple(float(x) for x in aux_lambdas)
        if n_stages == 1 and self._aux_lambdas[0] != 0.0:
            # For n_stages=1 the residual MSE on stage 1's output IS the same
            # tensor as L_main (a single composer stage has no sibling
            # residual). The aux_lambdas[0] knob therefore acts as a
            # re-weighting factor on the same MSE term, intentionally —
            # the canonical config sets it to 1.0 so the effective MSE
            # weight is (1 + λ_1) = 2.0, not 1.0. This is documented
            # behaviour, not a bug; the warning exists to flag the
            # re-weighting to anyone tuning the loss without realising
            # L_aux_1 isn't a separate residual term at n_stages=1.
            logger.warning(
                "n_stages=1 with aux_lambdas[0]=%.3f: L_aux_1 is identical to "
                "L_main (the same MSE term). Effective MSE weight is "
                "(1 + λ_1) = %.3f. This is intentional re-weighting at "
                "n_stages=1 and is the canonical config; set "
                "aux_lambdas=[0.0] to disable.",
                self._aux_lambdas[0], 1.0 + self._aux_lambdas[0],
            )
        self._use_sigma_weighting = bool(resdec_cfg.get("use_sigma_weighting", True))
        # Numerical floor for aug-U: w(σ) = 1 / (σ² + eps). See module-level
        # DEFAULT_SIGMA_EPS for rationale.
        self._sigma_eps = float(resdec_cfg.get("sigma_eps", DEFAULT_SIGMA_EPS))

        # ------------------------------------------------------------------ #
        # Attention regularization                                            #
        # ------------------------------------------------------------------ #
        # Reads training.attention_regularization.{enabled, scheme, weight}
        # from the config. When enabled, the encoder must have
        # `model.return_attention_in_training=True` so attention is in the
        # autograd graph; otherwise the regularizer would be a no-op (its
        # gradient wouldn't flow back to the encoder).
        train_cfg = config.get("training", {}) or {}
        reg_cfg = train_cfg.get("attention_regularization", {}) or {}
        self._reg_enabled = bool(reg_cfg.get("enabled", False))
        self._reg_scheme = str(reg_cfg.get("scheme", "entropy_bonus"))
        self._reg_weight = float(reg_cfg.get("weight", 0.0))
        if self._reg_enabled:
            if not bool(model_cfg.get("return_attention_in_training", False)):
                raise ValueError(
                    "training.attention_regularization.enabled=True requires "
                    "model.return_attention_in_training=True so the encoder "
                    "returns differentiable attention weights during training."
                )
            if self._reg_scheme != "entropy_bonus":
                raise NotImplementedError(
                    f"attention_regularization.scheme={self._reg_scheme!r} is "
                    "not supported; only 'entropy_bonus' (Scheme A) is "
                    "currently implemented. To add another scheme (e.g., "
                    "kl_to_uniform, coverage_penalty, top1_cap), implement it "
                    "in src/training/regularization.py with tests, per the "
                    "design doc at "
                    "docs/plans/2026-04-28-encoder-attention-regularization-design.md."
                )
        else:
            # Reg disabled — restore the canonical SDPA fast path even if the
            # encoder was constructed with `return_attention_in_training=True`
            # (the einsum-grad path is ~2× slower and unnecessary when no loss
            # term backprops through attention).
            if hasattr(self.encoder, "pathology_attention"):
                self.encoder.pathology_attention.compute_attention_with_grad = False

        self.head = ResDecMHEHead(
            d_subject=d_subject,
            d_metadata=d_metadata,
            n_heads=n_heads,
            n_hc_streams=n_hc_streams,
            lambda_init=lambda_init,
            k_tabm=k_tabm,
            n_stages=n_stages,
            use_film=use_film,
            use_diff_attn=use_diff_attn,
            use_hyper_conn=use_hyper_conn,
            trajectory=self._trajectory,
        )
        self._d_metadata = d_metadata

        # Validation accumulators for epoch-level R² / MSE / full metric suite.
        self._val_preds: list[torch.Tensor] = []
        self._val_targets: list[torch.Tensor] = []
        self._val_subject_ids: list[str] = []
        # Trajectory accumulators, appended only on the trajectory path and therefore empty, and
        # inert, for every other arm.
        self._val_visit: list[tuple[torch.Tensor, ...]] = []
        self._val_rate: list[torch.Tensor] = []

        # ------------------------------------------------------------------ #
        # TabPFN residual base                                                #
        # ------------------------------------------------------------------ #
        # If cfg.data.tabpfn_oof_dir / tabpfn_outer_dir are provided, load the
        # fold-specific cached TabPFN predictions and build subject_id -> (y, σ)
        # lookup dicts. The head then trains on residuals y - y_tabpfn_oof and
        # validates on composite prediction ŷ = y_tabpfn_outer + f̂_1.
        # When the paths are absent we fall back to plain MSE against cognition.
        self.tabpfn_train_map: dict[str, tuple[float, float]] = {}
        self.tabpfn_val_map: dict[str, tuple[float, float]] = {}
        self._tabpfn_enabled = False
        data_cfg = config.get("data", {}) or {}
        oof_dir = data_cfg.get("tabpfn_oof_dir", None)
        outer_dir = data_cfg.get("tabpfn_outer_dir", None)
        fold = data_cfg.get("fold", None)
        if oof_dir is not None and outer_dir is not None:
            if fold is None:
                raise ValueError(
                    "TabPFN residual base requires cfg.data.fold to be set "
                    "so the correct fold's .npz files can be loaded."
                )
            self._load_tabpfn_caches(
                oof_dir=Path(str(oof_dir)),
                outer_dir=Path(str(outer_dir)),
                fold=int(fold),
            )
            self._tabpfn_enabled = True
            logger.info(
                "TabPFN residual base enabled (fold=%d): %d train-OOF subjects, "
                "%d outer-val subjects",
                int(fold), len(self.tabpfn_train_map), len(self.tabpfn_val_map),
            )

        # ------------------------------------------------------------------ #
        # Rate base for the trajectory arm                                    #
        # ------------------------------------------------------------------ #
        # The rate output is a residual over its own cached tabular base, exactly as the level
        # output is over the level base. Same schema, same per-fold files, a different target: the
        # deployed decline arm's residual rate. Absent, the rate output would be the whole rate and
        # the arm's rate half would be a weaker estimator than the decline arm it must be read
        # against.
        self.rate_base_train_map: dict[str, float] = {}
        self.rate_base_val_map: dict[str, float] = {}
        self._rate_target_map: dict[str, float] = {}
        if self._trajectory:
            rate_dir = traj_cfg.get("rate_base_dir")
            if rate_dir is None:
                raise ValueError(
                    "data.trajectory.rate_base_dir is required. The rate output is a residual over "
                    "a cached base the same way the level output is; running without one trains a "
                    "different estimator than the decline arm this is compared against."
                )
            if fold is None:
                raise ValueError(
                    "the trajectory rate base requires cfg.data.fold so the correct fold's cache "
                    "is loaded; a neighbouring fold's base is fitted on donors held out here."
                )
            self._load_rate_base_caches(Path(str(rate_dir)), int(fold))
            # The donor's OWN residual rate, which is the deployed decline arm's target, read for
            # logging only. NaN for the donors whose slope does not exist, and those donors are
            # excluded from that one metric while still training the arm through their visits.
            _traj = np.load(
                Path(str(traj_cfg["cache_dir"])) / f"trajectory_target_fold{int(fold)}.npz",
                allow_pickle=True,
            )
            self._rate_target_map = {
                str(sid): float(_traj["rate_target"][i])
                for i, sid in enumerate(_traj["subject_ids"])
            }
            logger.info(
                "Trajectory rate base loaded (fold=%d): %d train, %d val donors",
                int(fold), len(self.rate_base_train_map), len(self.rate_base_val_map),
            )

        # ------------------------------------------------------------------ #
        # Ante-mortem blood, as an AUXILIARY target only                      #
        # ------------------------------------------------------------------ #
        # Optional. When cfg.data.blood_signature_npz is set, a small head reads the same
        # `attended` representation and is supervised on the donor's serum signature. It exists to
        # shape the representation and is NEVER used to predict anything: it is owned here rather
        # than by the encoder, so no inference path can reach it. Lightning still writes it into the
        # checkpoint, which `on_load_checkpoint` below drops for a module that has no head.
        # SEA-AD and PsychAD have no blood and are scored by exactly the model that exists today.
        #
        # 253 of 516 donors carry a serum metabolome, so the loss SELECTS on a mask rather than
        # weighting by it; a donor without a draw contributes exactly zero gradient. See
        # src/training/blood_auxiliary.py and its test.
        self.blood_head = None
        self._blood_sig: dict[str, "torch.Tensor"] = {}
        self._blood_weight = float(data_cfg.get("blood_aux_weight", 0.0) or 0.0)
        self._blood_permuted = bool(data_cfg.get("blood_aux_permute", False))
        blood_npz = data_cfg.get("blood_signature_npz", None)
        if blood_npz is not None and self._blood_weight > 0.0:
            if fold is None:
                raise ValueError(
                    "the blood auxiliary head requires cfg.data.fold to be set so the correct "
                    "fold's signature is used; the components are fitted per fold on training "
                    "donors only and using another fold's would leak."
                )
            self._load_blood_signature(Path(str(blood_npz)), int(fold))
            logger.info(
                "blood auxiliary head enabled (fold=%d, weight=%.4g, permuted=%s): "
                "%d of %d donors carry a signature",
                int(fold), self._blood_weight, self._blood_permuted,
                len(self._blood_sig), len(self._blood_all_ids),
            )

        # ------------------------------------------------------------------ #
        # Ante-mortem blood, as an ALIGNMENT objective                         #
        # ------------------------------------------------------------------ #
        # A different question from the auxiliary head above. That head asks the 64-dim vector to
        # REGENERATE a signature, which is a strictly stronger demand than sharing structure with
        # it, and it never learned that in four configurations. This term asks only that the two
        # representations agree about WHICH DONOR IS WHICH: two projections into a common 32-dim
        # space and a symmetric InfoNCE over the covered donors of each batch.
        #
        # THE BLOOD IT READS IS THE FiLM ARM'S OWN BLOCK. `data.serum_film.path` is the same file
        # the datamodule appends to the metadata vector, read at the same fold through the same
        # loader, so `batch["metadata"][len(METADATA_FIELDS):]` and this table are the same numbers.
        # That is asserted on every training batch rather than assumed, because an arm whose block
        # differs from the FiLM arm's is not the comparison anybody asked for.
        #
        # Both projections are owned here rather than by the encoder, so no inference path can
        # construct or reach them, and `on_load_checkpoint` drops their keys for a module that has
        # none.
        self.blood_align = None
        self._align_weight = float(data_cfg.get("blood_align_weight", 0.0) or 0.0)
        self._align_permuted = bool(data_cfg.get("blood_align_permute", False))
        self._align_temperature = float(data_cfg.get("blood_align_temperature", 0.0) or 0.0)
        self._align_dim = int(data_cfg.get("blood_align_dim", 32))
        self._align_blood: dict[str, torch.Tensor] = {}
        self._align_paired: dict[str, torch.Tensor] = {}
        self._align_covered: dict[str, bool] = {}
        self._align_perm: dict = {"permuted": False}
        self._align_init_state: dict[str, torch.Tensor] = {}
        self._align_history: list[dict] = []
        self._align_train_loss: list[float] = []
        self._align_train_epoch: float = float("nan")
        self._val_align: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        if self._align_weight > 0.0:
            film_cfg = data_cfg.get("serum_film")
            if film_cfg is None:
                raise ValueError(
                    "data.blood_align_weight is set without data.serum_film. The alignment term "
                    "reads the same ante-mortem block the FiLM path appends to the metadata "
                    "vector, so an arm without that block would align the tissue against nothing "
                    "and would not be comparable with the FiLM arm it is read against."
                )
            if fold is None:
                raise ValueError(
                    "the alignment objective requires cfg.data.fold so the correct fold's block is "
                    "used; the block is fitted per fold on training donors only and another "
                    "fold's would leak."
                )
            if not self._align_temperature > 0.0:
                raise ValueError(
                    "data.blood_align_temperature must be a positive number. It is a "
                    "hyperparameter of this arm, so the config states it and the run records what "
                    "it trained under rather than inheriting a literal from the loss."
                )
            self._load_alignment_blood(Path(str(film_cfg.path)), int(fold),
                                       int(config.experiment.seed))

    def _load_alignment_blood(self, npz_path: Path, fold: int, seed: int) -> None:
        """The fold's ante-mortem block per donor, the coverage it implies, and the control's map.

        The loader is chosen from the FILE's own schema, exactly as `datamodule._serum_film_block`
        chooses it, so the two cannot diverge. Coverage is read from the trailing missingness bits
        the loaders name `*_missing`: a donor is covered when ANY platform is present. Reading only
        the last bit would count the donors carrying the LAST platform, which on the five-platform
        block is 136 where the union is 346.
        """
        from src.data.serum_film import load_multiassay_film_block, load_serum_film_block

        with np.load(npz_path, allow_pickle=True) as z:
            multi = "has_platform" in z.files
            ids = [str(s) for s in z["subject_ids"]]
        loader = load_multiassay_film_block if multi else load_serum_film_block
        block, names = loader(npz_path, fold, ids)
        n_bits = sum(1 for n in names if n.endswith("_missing"))
        width = len(names)
        expected = len(METADATA_FIELDS) + width
        if self._d_metadata != expected:
            raise ValueError(
                f"model.resdec_head.d_metadata is {self._d_metadata} but {npz_path.name} at fold "
                f"{fold} contributes {width} columns on top of {len(METADATA_FIELDS)} deployed "
                f"fields, which is {expected}. The alignment term slices the block out of the "
                f"metadata vector at that offset, so a mismatch would align against the wrong "
                f"columns rather than fail.")
        self._align_blood = block
        self._align_covered = {s: float(v[-n_bits:].min()) == 0.0 for s, v in block.items()}
        absent = torch.zeros(width, dtype=torch.float32)
        absent[-n_bits:] = 1.0
        self._align_absent = absent
        # WHAT THE CONTROL PERMUTES, and it is not the union-covered set. Coverage is
        # outcome-selected here (SomaScan carriers differ from non-carriers on the fold-0 residual
        # at Cohen d -0.5695, Mann-Whitney p 2.22e-08 over these 346 donors), so a permutation that
        # moved a donor's missingness bits would let the ARM beat the control by encoding who was
        # assayed rather than what their blood says. The shuffle therefore runs inside each exact
        # bit pattern and copies only the component columns.
        if self._align_permuted:
            self._align_paired, meta = content_shuffle_block(
                block, list(range(width - n_bits, width)), seed=seed, fold=fold)
            self._align_perm = meta
        else:
            self._align_paired = block
            self._align_perm = {"permuted": False,
                                "n_covered": sum(self._align_covered.values())}
        self.blood_align = BloodAlignmentProjections(
            d_subject=int(self.config.model.d_fused), d_blood=width, d_align=self._align_dim)
        self._align_init_state = {
            k: v.detach().clone() for k, v in self.blood_align.state_dict().items()}
        logger.info(
            "blood alignment enabled (fold=%d, weight=%.4g, temperature=%.4g, d_align=%d, "
            "permuted=%s): %d of %d donors carry at least one of the block's %d platform(s); "
            "permutation %s",
            fold, self._align_weight, self._align_temperature, self._align_dim,
            self._align_permuted, sum(self._align_covered.values()), len(block), n_bits,
            self._align_perm.get("sha256", "identity"),
        )
        if self._align_permuted:
            logger.info(
                "content shuffle: %d covered donors in %d exact coverage patterns %s, %d donor(s) "
                "whose pattern is unique to them and therefore keep their own row",
                self._align_perm["n_covered"], self._align_perm["n_pattern_groups"],
                self._align_perm["pattern_group_sizes"], self._align_perm["n_fixed_points"],
            )

    def _align_projections(
        self, attended: torch.Tensor, batch: dict,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """`(g_t(attended), g_b(blood), covered)` for this batch, with the block checked.

        THE CHECK IS THE POINT OF THIS FUNCTION EXISTING. The arm claims its blood is element-wise
        the FiLM arm's, and the two arrive by different routes: the datamodule appends the block to
        the metadata vector, and this module reads the same file itself so the permuted control can
        pair a donor with ANOTHER donor's row, which a batch-local shuffle could not do at a fixed
        cohort-wide mapping. Two routes to one quantity is where a silent divergence lives, so the
        equality is asserted on every batch rather than at construction.
        """
        sids = [str(s) for s in batch["subject_ids"]]
        md = batch.get("metadata")
        if md is None:
            raise ValueError(
                "the alignment objective needs batch['metadata'], which carries the ante-mortem "
                "block from column {} onward. A batch without it would leave the FiLM path on a "
                "zero vector while this term read the real block, so the two would not be the same "
                "arm.".format(len(METADATA_FIELDS)))
        seen = md[:, len(METADATA_FIELDS):]
        want = torch.stack([self._align_blood.get(s, self._align_absent) for s in sids]).to(
            seen.device, seen.dtype)
        if seen.shape != want.shape or not torch.equal(seen, want):
            raise RuntimeError(
                f"the ante-mortem block this term read does not match the one in the batch "
                f"(batch {tuple(seen.shape)}, table {tuple(want.shape)}). The FiLM path and the "
                f"alignment term would then be conditioned on different numbers, and the arm would "
                f"not be the FiLM arm plus one loss.")
        rows = [self._align_paired.get(s, self._align_absent) for s in sids]
        # float32 rather than `attended.dtype`: under bf16-mixed the attended vector is bf16, and a
        # round trip through it would round the standardised block to about three decimal digits
        # before `g_b` (whose own weights stay fp32) ever sees it. The projection casts to its own
        # weight dtype, so this only avoids a lossy detour.
        blood = torch.stack(rows).to(device=attended.device, dtype=torch.float32)
        covered = torch.tensor([self._align_covered.get(s, False) for s in sids],
                               dtype=torch.bool, device=attended.device)
        t_proj, b_proj = self.blood_align(attended, blood)
        return t_proj, b_proj, covered

    def _align_true_blood_projection(
        self, subject_ids, device: torch.device,
    ) -> torch.Tensor:
        """`g_b` of the donors' OWN blood, whatever pairing the run was trained under.

        WHY THE CONTROL NEEDS TWO READOUTS AND THE ARM ONLY ONE. Under the permuted pairing the
        model is trained to match a donor's tissue to ANOTHER donor's blood, so "did the objective
        train" and "does this representation find a donor's own blood" are different questions and
        only the second is the one the arm claims. For the arm the two projections are the same
        tensor, which is asserted rather than assumed.
        """
        rows = [self._align_blood.get(str(s), self._align_absent) for s in subject_ids]
        blood = torch.stack(rows).to(device=device, dtype=torch.float32)
        return self.blood_align.g_b(blood.to(self.blood_align.g_b.weight.dtype))

    def _blood_alignment_loss(self, attended: torch.Tensor, batch: dict) -> torch.Tensor:
        """The masked symmetric InfoNCE for this batch, or a differentiable zero when disabled."""
        if self.blood_align is None:
            return attended.sum() * 0.0
        t_proj, b_proj, covered = self._align_projections(attended, batch)
        return masked_alignment_loss(t_proj, b_proj, covered, self._align_temperature)

    def _alignment_drift(self) -> dict[str, float]:
        """How far each projection moved from its own initialisation, relative to that init's norm.

        A retrieval accuracy at chance has two very different explanations and this separates them:
        a projection still sitting on its initialisation means the objective never trained, which
        is a statement about the configuration, while one that moved and still cannot retrieve is a
        statement about the representation. EXP-359's auxiliary head sat at 0.980 of a fresh init
        and its null was read as being about blood.
        """
        out: dict[str, float] = {}
        if self.blood_align is None or not self._align_init_state:
            return out
        now = self.blood_align.state_dict()
        for name in ("g_t.weight", "g_b.weight"):
            w0 = self._align_init_state[name].to(now[name].device, torch.float32)
            w1 = now[name].detach().float()
            denom = float(w0.norm())
            out[f"drift_{name.split('.')[0]}"] = (
                float((w1 - w0).norm() / denom) if denom > 0 else float("nan"))
        return out

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        """Drop the auxiliary blood head's weights when this module does not have one.

        `state_dict()` walks every registered submodule of the LightningModule, so a checkpoint from
        a blood-supervised run carries `blood_head.*`. Every transport and interpretability driver
        rebuilds the deployed module from the deployed config, which sets no signature and therefore
        builds no head, and loads with strict=True; the extra keys raise there.

        The drop is conditional on what THIS module is, so resuming a blood run keeps its auxiliary
        weights, and strict loading still catches every other unexpected key.
        """
        state = checkpoint.get("state_dict")
        if not state:
            return
        if self.blood_head is None:
            for key in [k for k in state if k.startswith("blood_head.")]:
                del state[key]
        # Same shape, same reason, for the alignment projections. They are training-only in exactly
        # the sense the auxiliary head is: owned here, never constructed by an inference path, and
        # still walked into the checkpoint by `state_dict()`. The drop is conditional on what THIS
        # module is, so resuming an alignment run keeps `g_t` and `g_b`.
        if self.blood_align is None:
            for key in [k for k in state if k.startswith("blood_align.")]:
                del state[key]
        # Same shape, same reason, for the trajectory arm's rate readout. A trajectory checkpoint
        # carries `head.rate_readout.*`; a module built from a config with no trajectory key has no
        # such submodule and strict loading raises on it. The drop happens HERE and never by
        # loosening a consumer to strict=False, which would also stop catching every other
        # unexpected key. Which arm produced a given set of predictions is recoverable from the
        # `model_arm` stamp the trajectory arm writes, not from a log line.
        if not self._trajectory:
            for key in [k for k in state if k.startswith("head.rate_readout.")]:
                del state[key]

    def _load_blood_signature(self, npz_path: Path, fold: int) -> None:
        """Per-fold serum signature, keyed by subject id, with the missing donors simply absent.

        `blood_aux_permute` shuffles WHICH donor carries WHICH signature and is the control arm.
        It leaves the head's capacity, the gradient traffic and the number of supervised donors
        identical while destroying the correspondence, which is what separates "blood helped" from
        "a second head regularised the encoder".
        """
        import numpy as np

        z = np.load(npz_path, allow_pickle=True)
        ids = [str(v) for v in z["subject_ids"]]
        sig, has = z["signature"][fold], z["has_serum"][fold]
        self._blood_all_ids = ids
        rows = [i for i, ok in enumerate(has) if ok]
        order = list(rows)
        if self._blood_permuted:
            order = list(np.random.default_rng(20260904 + fold).permutation(rows))
        for target_row, source_row in zip(rows, order):
            self._blood_sig[ids[target_row]] = torch.as_tensor(
                sig[source_row], dtype=torch.float32)
        self.blood_head = BloodAuxiliaryHead(
            d_subject=int(self.config.model.d_fused),
            d_signature=int(sig.shape[1]),
        )

    def _blood_auxiliary_loss(self, attended: "torch.Tensor", subject_ids) -> "torch.Tensor":
        """The masked auxiliary term for this batch, or a differentiable zero when disabled."""
        if self.blood_head is None:
            return attended.sum() * 0.0
        rows, mask = [], []
        width = self.blood_head.net[-1].out_features if isinstance(
            self.blood_head.net, torch.nn.Sequential) else self.blood_head.net.out_features
        for sid in subject_ids:
            v = self._blood_sig.get(str(sid))
            mask.append(v is not None)
            rows.append(v if v is not None else torch.zeros(width))
        target = torch.stack(rows).to(attended.device, attended.dtype)
        m = torch.tensor(mask, dtype=torch.bool, device=attended.device)
        return masked_signature_loss(self.blood_head(attended), target, m)

    # ------------------------------------------------------------------ #
    # TabPFN cache loading                                                #
    # ------------------------------------------------------------------ #
    def _load_tabpfn_caches(
        self, oof_dir: Path, outer_dir: Path, fold: int,
    ) -> None:
        """Load cached TabPFN OOF + outer-fold predictions for this fold.

        OOF (training) file keys: subject_ids, y_true, y_tabpfn_oof, sigma_tabpfn_oof.
        Outer (validation) file keys: val_subject_ids, y_true, y_tabpfn, sigma_tabpfn.
        """
        oof_path = oof_dir / f"tabpfn_oof_fold{fold}.npz"
        outer_path = outer_dir / f"tabpfn_outer_fold{fold}.npz"
        if not oof_path.exists():
            raise FileNotFoundError(f"TabPFN OOF cache not found: {oof_path}")
        if not outer_path.exists():
            raise FileNotFoundError(f"TabPFN outer cache not found: {outer_path}")

        oof = np.load(oof_path, allow_pickle=True)
        outer = np.load(outer_path, allow_pickle=True)

        oof_sids = [str(s) for s in oof["subject_ids"]]
        self.tabpfn_train_map = {
            sid: (float(oof["y_tabpfn_oof"][i]), float(oof["sigma_tabpfn_oof"][i]))
            for i, sid in enumerate(oof_sids)
        }

        outer_sids = [str(s) for s in outer["val_subject_ids"]]
        self.tabpfn_val_map = {
            sid: (float(outer["y_tabpfn"][i]), float(outer["sigma_tabpfn"][i]))
            for i, sid in enumerate(outer_sids)
        }

    def _tabpfn_train_batch(
        self, subject_ids: list[str], device: torch.device, dtype: torch.dtype,
        need_sigma: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Gather TabPFN OOF ``(y, σ)`` for training subjects in batch order.

        Returns ``(y_tabpfn [B], sigma_tabpfn [B] or None)``. σ feeds the aug-U
        weighting ``w(σ) = 1 / (σ² + eps)`` on aux_2/aux_3 losses only, so it is
        built only when ``need_sigma`` is set (canonical n_stages=1 never
        weights, so it skips the σ gather and tensor).
        """
        try:
            y_vals = [self.tabpfn_train_map[sid][0] for sid in subject_ids]
            sigma_vals = (
                [self.tabpfn_train_map[sid][1] for sid in subject_ids]
                if need_sigma else None
            )
        except KeyError as exc:
            raise KeyError(
                f"Subject {exc.args[0]!r} is missing from the TabPFN OOF cache "
                f"(fold cache has {len(self.tabpfn_train_map)} subjects). "
                f"Check cfg.data.fold matches the DataModule fold_idx."
            ) from exc
        y = torch.tensor(y_vals, device=device, dtype=dtype)
        sigma = (
            torch.tensor(sigma_vals, device=device, dtype=dtype)
            if need_sigma else None
        )
        return y, sigma

    def _tabpfn_val_batch(
        self, subject_ids: list[str], device: torch.device, dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather TabPFN outer ``(y, σ)`` for val subjects in batch order."""
        try:
            y_vals = [self.tabpfn_val_map[sid][0] for sid in subject_ids]
            sigma_vals = [self.tabpfn_val_map[sid][1] for sid in subject_ids]
        except KeyError as exc:
            raise KeyError(
                f"Val subject {exc.args[0]!r} is missing from the TabPFN outer "
                f"cache (fold cache has {len(self.tabpfn_val_map)} subjects). "
                f"Check cfg.data.fold matches the DataModule fold_idx."
            ) from exc
        y = torch.tensor(y_vals, device=device, dtype=dtype)
        sigma = torch.tensor(sigma_vals, device=device, dtype=dtype)
        return y, sigma

    def _load_rate_base_caches(self, base_dir: Path, fold: int) -> None:
        """Load the fold's cached tabular base for the RATE output.

        Same file names and same key schema as the level base, because it is produced by the same
        chain against a different target. Only the point prediction is read: the aug-U sigma
        weighting applies to stages 2 and up of the level composer and has no counterpart here.
        """
        oof_path = base_dir / f"tabpfn_oof_fold{fold}.npz"
        outer_path = base_dir / f"tabpfn_outer_fold{fold}.npz"
        if not oof_path.exists():
            raise FileNotFoundError(f"rate base OOF cache not found: {oof_path}")
        if not outer_path.exists():
            raise FileNotFoundError(f"rate base outer cache not found: {outer_path}")
        oof = np.load(oof_path, allow_pickle=True)
        outer = np.load(outer_path, allow_pickle=True)
        self.rate_base_train_map = {
            str(sid): float(oof["y_tabpfn_oof"][i])
            for i, sid in enumerate(oof["subject_ids"])
        }
        self.rate_base_val_map = {
            str(sid): float(outer["y_tabpfn"][i])
            for i, sid in enumerate(outer["val_subject_ids"])
        }

    def _rate_base_batch(
        self, subject_ids: list[str], which: str,
        device: torch.device, dtype: torch.dtype,
    ) -> torch.Tensor:
        """Gather the cached rate base for this batch, in batch order.

        A donor missing from the cache RAISES. The 48 donors with fewer than three dated visits
        have no slope of their own, but they do have the pathology columns the base predicts from,
        so a base that omits them is a base built over the wrong cohort rather than a fact about
        those donors. Silently substituting zero would give them a rate composed differently from
        every other donor's, along the same axis this arm exists to fix.
        """
        table = self.rate_base_train_map if which == "train" else self.rate_base_val_map
        try:
            vals = [table[str(sid)] for sid in subject_ids]
        except KeyError as exc:
            raise KeyError(
                f"subject {exc.args[0]!r} is missing from the {which} rate-base cache, which holds "
                f"{len(table)} donors. Rebuild that cache over this run's splits: the base is a "
                f"prediction from pathology and every donor in the cohort has the columns it needs."
            ) from exc
        return torch.tensor(vals, device=device, dtype=dtype)

    # ------------------------------------------------------------------ #
    # Forward                                                            #
    # ------------------------------------------------------------------ #
    def _batch_to_encoder_kwargs(self, batch: dict) -> dict:
        """Select encoder-relevant keys from the batch dict, plus the blood block when armed.

        ``batch["metadata"]`` is the 8 deployed fields with the fold's ante-mortem block
        concatenated on (``_build_metadata_vectors``), so columns ``len(METADATA_FIELDS)`` onward
        ARE the block. The width is read from that constant rather than written as 8, because a
        change to the deployed field list would otherwise silently re-slice the block.
        """
        kwargs = {k: batch.get(k) for k in ENCODER_KWARG_KEYS}
        if self._blood_tokens_enabled:
            md = batch.get("metadata")
            if md is None:
                raise ValueError(
                    "the blood-token arm found no batch['metadata'], so there is no ante-mortem "
                    "block to build tokens from. The datamodule populates it whenever "
                    "data.serum_film is configured.")
            if md.dim() == 1:
                md = md.unsqueeze(0)
            kwargs["blood_block"] = md[:, len(METADATA_FIELDS):]
        return kwargs

    def _get_metadata(self, batch: dict, batch_size: int) -> torch.Tensor:
        """Return [B, d_metadata] FiLM conditioning vector.

        Reads ``batch["metadata"]`` populated by the datamodule via
        ``src.data.tabpfn_input.load_metadata_vector`` (APOE + sex + age +
        missingness bits, in METADATA_FIELDS order). Falls back to a zero
        tensor when the key is absent. That zero vector is a near-identity
        no-op only (FiLM inits gamma=1, beta=0, so zeros leave z unchanged);
        it is NOT the true all-missing encoding, which sets the missingness
        bits. The fallback is for tests and legacy callers that build minimal
        batches; the production datamodule always populates metadata.

        THE BLOOD-TOKEN ARM ZEROES THE APPENDED BLOCK HERE, AND THAT IS THE POINT. The block has to
        stay in the batch for the encoder to read, which means ``d_metadata`` stays at 8 plus the
        block width and the head's FiLM keeps the same input dimension and parameter count as the
        FiLM arm's. But if FiLM also SAW the block, the arm would be tokens plus FiLM and its
        contrast against a FiLM arm would answer nothing. Zeroed columns are constant across every
        donor, so they carry no information and their FiLM weights take no gradient, in the arm and
        in its content-shuffled control alike.
        """
        md = batch.get("metadata")
        if md is None:
            device = batch["cognition"].device if batch.get("cognition") is not None else self.device
            return torch.zeros(batch_size, self._d_metadata, device=device)
        if md.dim() == 1:
            md = md.unsqueeze(0)
        if md.shape[-1] != self._d_metadata:
            raise ValueError(
                f"Metadata last-dim mismatch: expected {self._d_metadata}, got {md.shape[-1]}"
            )
        if self._blood_tokens_enabled and md.shape[-1] > len(METADATA_FIELDS):
            md = md.clone()
            md[:, len(METADATA_FIELDS):] = 0.0
        return md

    def forward(self, batch: dict) -> dict:
        """Run encoder → extract `attended` → run ResDec-MHE head.

        Returns dict with:
            prediction: [B] composer output = sum of present stage scalars
                        (residual sum, not yet composite with ŷ_tabpfn — that
                        happens in validation_step for the final composite)
            stage_k:    [B] per-stage scalars for aux-loss construction
                        (k ∈ [1, n_stages]; absent stages are NOT in the dict)
            latent_k:   [B, d_subject] per-stage pre-readout latents
            attended:   [B, d_subject] encoder output, for downstream debugging/logging
            attention_weights: [B, n_heads, n_cell_types] pathology attention (from encoder)
        """
        enc_out = self.encoder(**self._batch_to_encoder_kwargs(batch))
        z = enc_out["attended"]  # [B, d_subject]
        B = z.shape[0]
        metadata = self._get_metadata(batch, B)
        head_out = self.head(z, metadata)

        # Pass through all head outputs (prediction + stage_k + latent_k for
        # k <= n_stages). Absent stages don't appear in head_out and shouldn't
        # appear in our output either — caller uses .get() to guard.
        out: dict[str, Any] = dict(head_out)
        out["attended"] = z
        if enc_out.get("attention_weights") is not None:
            out["attention_weights"] = enc_out["attention_weights"]
        return out

    # ------------------------------------------------------------------ #
    # Train / Val steps                                                  #
    # ------------------------------------------------------------------ #
    @staticmethod
    def _mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """MSE between [B] prediction and [B, 1] or [B] target.

        Centralised here so training_step and validation_step agree on shapes.
        """
        if target.dim() == 2 and target.shape[-1] == 1:
            target = target.squeeze(-1)
        # Delegate the actual reduction to the shared loss implementation —
        # mse_loss handles [B] ↔ [B] MSE just fine.
        return mse_loss(pred, target)

    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        out = self.forward(batch)
        pred = out["prediction"]  # [B] — sum of present stage scalars
        # Stage scalars: stage_1 always present; stage_2/3 only when n_stages >= 2/3.
        stages: list[torch.Tensor] = [out[f"stage_{k}"] for k in range(1, self._n_stages + 1)]
        cognition = batch["cognition"]
        if cognition.dim() == 2 and cognition.shape[-1] == 1:
            cognition = cognition.squeeze(-1)
        bs = cognition.shape[0]

        if self._tabpfn_enabled:
            # ============================================================= #
            # H3 boosting with aug-U uncertainty-weighted aux losses.        #
            # n_stages ∈ {1, 2, 3} controls how many aux terms are computed. #
            # ============================================================= #
            #
            # L = L_main + Σ_k λ_k · MSE(f̂_k, y − ŷ_tabpfn − Σ_{j<k} f̂_j.detach()) · w_k(σ)
            #     where w_1 = 1 (no aug-U on stage 1), w_{k>1} = 1/(σ²+eps).
            #
            # L_main = MSE(Σ_k f̂_k, y − ŷ_tabpfn) — composite residual target.
            # All loss terms share a single backward pass.

            subject_ids = batch["subject_ids"]  # list[str] from collate_for_hgt
            # sigma feeds aug-U weighting only (stages 2+); skip building it otherwise.
            need_sigma = self._use_sigma_weighting and self._n_stages >= 2
            y_tabpfn, sigma_tabpfn = self._tabpfn_train_batch(
                subject_ids, device=cognition.device, dtype=cognition.dtype,
                need_sigma=need_sigma,
            )
            residual_target = cognition - y_tabpfn  # [B]

            # Main loss: composite residual MSE (no per-sample weighting).
            L_main = torch.nn.functional.mse_loss(pred, residual_target)

            # aug-U per-subject weights for stages 2+. Only build/log if there
            # are aux losses past stage 1 to weight.
            w = None
            if self._use_sigma_weighting and self._n_stages >= 2:
                w = 1.0 / (sigma_tabpfn * sigma_tabpfn + self._sigma_eps)  # [B]
                # Weighted mean (NOT plain .mean()!) — normalize by sum of weights so a
                # single confident subject (σ→0, w→1e6) cannot dominate the batch loss.
                # Reduces to a plain mean when all w are equal (see
                # test_sigma_weight_constant_sigma_reduces_to_uniform).
                w_sum = w.sum().clamp_min(self._sigma_eps)
                # Diagnostic: log w statistics once per epoch so scale blow-up / single-
                # subject domination is visible in train logs (min=worst-conf, max=most-conf).
                self.log("train/sigma_weight_mean", w.mean(), on_step=False, on_epoch=True,
                         batch_size=bs, sync_dist=True)
                self.log("train/sigma_weight_max", w.max(), on_step=False, on_epoch=True,
                         batch_size=bs, sync_dist=True)
                self.log("train/sigma_weight_min", w.min(), on_step=False, on_epoch=True,
                         batch_size=bs, sync_dist=True)

            # Per-stage aux losses: stage k's target is residual − sum of detached
            # prior-stage scalars. Stage 1 uses unweighted MSE; stages 2+ use
            # aug-U weighting (per the plan formula).
            running_detached = torch.zeros_like(residual_target)
            aux_losses: list[torch.Tensor] = []
            for k_idx, stage_k in enumerate(stages, start=1):
                target_k = residual_target - running_detached
                if k_idx == 1 or w is None:
                    L_aux_k = torch.nn.functional.mse_loss(stage_k, target_k)
                else:
                    L_aux_k = (w * (stage_k - target_k).pow(2)).sum() / w_sum
                aux_losses.append(L_aux_k)
                self.log(f"train/L_aux{k_idx}", L_aux_k, prog_bar=False,
                         batch_size=bs, sync_dist=True)
                running_detached = running_detached + stage_k.detach()

            loss = L_main + sum(lam * Lk for lam, Lk in zip(self._aux_lambdas, aux_losses))

            # Attention regularization (entropy bonus, scheme A).
            # Only fires when (a) the user enabled it via config, AND (b) the
            # encoder produced differentiable attention_weights (which it does
            # when `model.return_attention_in_training=True`, validated in
            # __init__). Adds `-λ · mean H(attention)` to the loss so the
            # optimizer is rewarded for higher-entropy attention.
            if self._reg_enabled and out.get("attention_weights") is not None:
                from src.training.regularization import attention_entropy_bonus
                reg_term = attention_entropy_bonus(
                    out["attention_weights"], weight=self._reg_weight,
                )
                loss = loss + reg_term
                self.log(
                    "train/L_reg", reg_term, on_step=False, on_epoch=True,
                    batch_size=bs, sync_dist=True,
                )

            # Composite MSE (detached, for monitoring).
            # detach: composite MSE is log-only, no gradient contribution — the
            # gradient path for pred is through L_main/L_aux* above. Do NOT
            # "simplify" by removing .detach(); doing so would add a redundant
            # gradient path that double-counts pred.
            composite = pred.detach() + y_tabpfn
            comp_mse = torch.nn.functional.mse_loss(composite, cognition)

            self.log("train/loss", loss, prog_bar=True, batch_size=bs, sync_dist=True)
            self.log("train/L_main", L_main, prog_bar=False, batch_size=bs, sync_dist=True)
            self.log("train/residual_mse", L_main, prog_bar=False, batch_size=bs, sync_dist=True)
            self.log("train/composite_mse", comp_mse, prog_bar=False, batch_size=bs, sync_dist=True)
        else:
            # Fallback path: plain MSE against cognition (no TabPFN cache).
            loss = torch.nn.functional.mse_loss(pred, cognition)
            self.log("train/mse", loss, prog_bar=True, batch_size=bs, sync_dist=True)

        # ---- the trajectory arm's per-visit term ---------------------------------------- #
        # Placed after the deployed loss is fully assembled and gated on the config key, so an arm
        # that does not ask for it computes and adds nothing.
        if self._trajectory:
            level, rate = self._trajectory_outputs(out, batch, which="train")
            L_visit = trajectory_visit_loss(
                level, rate,
                batch["visit_lag"], batch["visit_target"], batch["visit_mask"],
                reduction=self._visit_reduction,
                anchor_lag_years=self._anchor_lag_years,
            )
            # The per-visit term REPLACES the deployed scalar objective rather than being added to
            # it: the composite at death is one point on the curve the visit term already scores,
            # and carrying both would fit that point twice. `level_anchor_weight` puts the scalar
            # term back, weighted, for the ablation that asks whether anchoring changes anything.
            loss = L_visit + self._level_anchor_weight * loss
            self.log("train/L_visit", L_visit, prog_bar=True, batch_size=bs, sync_dist=True)

        # The auxiliary blood term, added last so it cannot change anything above it. When the head
        # is absent this is a differentiable zero and the arm is bit-for-bit the deployed one.
        if self.blood_head is not None:
            L_blood = self._blood_auxiliary_loss(out["attended"], batch["subject_ids"])
            loss = loss + self._blood_weight * L_blood
            self.log("train/L_blood", L_blood, prog_bar=False, batch_size=bs, sync_dist=True)

        # The alignment term, added on the same contract as the auxiliary one: last, gated on the
        # config, and a differentiable zero when the arm does not ask for it.
        if self.blood_align is not None:
            L_align = self._blood_alignment_loss(out["attended"], batch)
            loss = loss + self._align_weight * L_align
            self.log("train/L_align", L_align, prog_bar=True, batch_size=bs, sync_dist=True)
            # KEPT ON THE MODULE, not only logged. The drift figures say the projections MOVED;
            # this says whether the objective is being FIT, and the two answer different halves of
            # "did the treatment take". A held-out retrieval at chance beside a training loss stuck
            # at ln(candidates) is an optimiser routing around the term; the same retrieval beside
            # a training loss that fell is an objective that fits the donors it saw and does not
            # generalise, which is a statement about the representation rather than the run.
            self._align_train_loss.append(float(L_align.detach()))

        return loss

    def _trajectory_outputs(
        self, out: dict, batch: dict, *, which: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compose the level and the rate with their cached bases, on the target's own scale.

        Both outputs are residuals over a base, which is the deployed contract:
        ``level = base_level + f_level(z)`` and ``rate = base_rate + f_rate(z)``. The level base is
        the same TabPFN cache the deployed arm uses, so the level half of this arm is composed
        exactly the way the deployed arm composes its prediction.
        """
        pred = out["prediction"]
        sids = batch["subject_ids"]
        device, dtype = pred.device, pred.dtype
        if self._tabpfn_enabled:
            if which == "train":
                base_level, _ = self._tabpfn_train_batch(
                    sids, device=device, dtype=dtype, need_sigma=False,
                )
            else:
                base_level, _ = self._tabpfn_val_batch(sids, device=device, dtype=dtype)
        else:
            base_level = torch.zeros_like(pred)
        base_rate = self._rate_base_batch(sids, which, device=device, dtype=dtype)
        return pred + base_level, out["rate"] + base_rate

    def validation_step(self, batch: dict, batch_idx: int) -> None:
        out = self.forward(batch)
        # pred["prediction"] is the sum Σ_k f̂_k over present stages
        # (N ∈ {1, 2, 3}, default 1). Composite prediction at val time is
        # ŷ_tabpfn + Σ_k f̂_k.
        pred = out["prediction"].detach()
        target = batch["cognition"].detach()
        if target.dim() == 2 and target.shape[-1] == 1:
            target = target.squeeze(-1)

        if self._tabpfn_enabled:
            # Composite construction: pred (residual head output) + y_tabpfn.
            # NOTE: keep this in sync with the consumer-side guard at
            # src/analysis/composite_y.py (load_composite_y_with_sanity_check),
            # which catches the 2026-04-28 double-add bug class. If the
            # arithmetic here changes, update the guard too.
            subject_ids = batch["subject_ids"]
            y_tabpfn, _sigma = self._tabpfn_val_batch(
                subject_ids, device=target.device, dtype=target.dtype,
            )
            pred = pred + y_tabpfn  # composite

        loss = torch.nn.functional.mse_loss(pred, target)
        bs = target.shape[0]
        self.log("val/mse_batch", loss, prog_bar=False, batch_size=bs, sync_dist=True)

        self._val_preds.append(pred.cpu())
        self._val_targets.append(target.cpu())
        if "subject_ids" in batch:
            self._val_subject_ids.extend(list(batch["subject_ids"]))

        # The alignment arm's gating readout is computed on HELD-OUT donors, so the projections are
        # collected here and scored once the whole val set is in hand. Scoring per batch instead
        # would fix the candidate set at the batch size and throw away the fold-wide retrieval,
        # which is the harder and more informative of the two.
        if self.blood_align is not None:
            attended = out["attended"].detach()
            t_proj, b_proj, covered = self._align_projections(attended, batch)
            b_true = self._align_true_blood_projection(batch["subject_ids"], attended.device)
            self._val_align.append((t_proj.detach().float().cpu(),
                                    b_proj.detach().float().cpu(), covered.cpu(),
                                    b_true.detach().float().cpu()))

        if self._trajectory:
            level, rate = self._trajectory_outputs(out, batch, which="val")
            self._val_visit.append((
                level.detach().cpu(), rate.detach().cpu(),
                batch["visit_lag"].detach().cpu(),
                batch["visit_target"].detach().cpu(),
                batch["visit_mask"].detach().cpu(),
            ))
            self._val_rate.append(rate.detach().cpu())

    def on_validation_epoch_end(self) -> None:
        if not self._val_preds:
            return
        preds = torch.cat(self._val_preds, dim=0)
        targets = torch.cat(self._val_targets, dim=0)

        # Epoch MSE over full val set (not batch-mean, which is sample-size biased).
        mse = torch.mean((preds - targets) ** 2).item()
        mae = torch.mean(torch.abs(preds - targets)).item()
        rmse = math.sqrt(mse)

        # R² = 1 - SS_res / SS_tot. If SS_tot == 0 (constant targets), R² is
        # undefined — log NaN so it's visible rather than silently 0.
        ss_res = torch.sum((targets - preds) ** 2)
        ss_tot = torch.sum((targets - targets.mean()) ** 2)
        if ss_tot > 0:
            r2 = (1.0 - (ss_res / ss_tot)).item()
        else:
            r2 = float("nan")

        # Pearson r (linear correlation) + Spearman ρ (rank correlation)
        # via numpy-on-CPU — simpler than torch-corrcoef broadcasting.
        # .float() cast: numpy doesn't support bf16; under bf16-mixed precision
        # the no-TabPFN fallback path (plain MSE) leaves preds as bf16 because
        # there's no float-promotion via TabPFN-residual addition.
        import numpy as _np
        p_np = preds.detach().float().numpy()
        t_np = targets.detach().float().numpy()
        if p_np.std() > 0 and t_np.std() > 0:
            pearson_r = float(_np.corrcoef(p_np, t_np)[0, 1])
            # Spearman via rank-corr on np.argsort orderings
            from scipy.stats import spearmanr as _spearmanr
            spearman_rho = float(_spearmanr(p_np, t_np).correlation)
        else:
            pearson_r = float("nan")
            spearman_rho = float("nan")

        traj_metrics = self._trajectory_val_metrics() if self._trajectory else {}

        self.log("val/mse", mse, prog_bar=True, sync_dist=True)
        self.log("val/mae", mae, prog_bar=False, sync_dist=True)
        self.log("val/rmse", rmse, prog_bar=False, sync_dist=True)
        # Always log val/r2 (the monitored metric). On a degenerate val shard
        # (constant target gives r2=NaN) log -inf so a max-mode checkpoint /
        # early-stop never selects that epoch and the strict monitor does not
        # raise on a missing key.
        self.log(
            "val/r2",
            r2 if not math.isnan(r2) else float("-inf"),
            prog_bar=True, sync_dist=True,
        )
        if not math.isnan(pearson_r):
            self.log("val/pearson_r", pearson_r, prog_bar=False, sync_dist=True)
        if not math.isnan(spearman_rho):
            self.log("val/spearman_rho", spearman_rho, prog_bar=False, sync_dist=True)

        # Trajectory metrics. `val/r2_within_donor` is what the trajectory arm's checkpointing and
        # early stopping monitor, because it is a function of the RATE output alone; the level R2
        # and the plain per-visit R2 are logged beside it and are NOT what is stopped on. A
        # degenerate value logs -inf for the same reason val/r2 does: a max-mode monitor must never
        # select an epoch it could not score.
        for name, value in traj_metrics.items():
            if name == "val/r2_within_donor":
                self.log(name, value if not math.isnan(value) else float("-inf"),
                         prog_bar=True, sync_dist=True)
            elif not math.isnan(value):
                self.log(name, value, prog_bar=False, sync_dist=True)

        # Persist per-subject predictions for downstream full-metric recomputation
        # and interpretability. Overwritten each val epoch; the final .npz reflects
        # the final epoch. Best-epoch predictions can be recovered via ModelCheckpoint.
        if self._val_subject_ids and len(self._val_subject_ids) == len(p_np):
            log_dir: Path | None = None
            try:
                log_dir = Path(self.trainer.log_dir) if self.trainer.log_dir else None
            except RuntimeError:
                # Lightning raises RuntimeError when self.trainer is not attached.
                log_dir = None
            if log_dir is None:
                # No hardcoded fallback path: raise instead of silently writing
                # to a literal directory (per feedback_no_hardcoded_paths.md).
                raise RuntimeError(
                    "Cannot persist val predictions: trainer.log_dir is not "
                    "available. Run inside a Lightning Trainer (which sets "
                    "log_dir from logger config) so this writer has an "
                    "explicit destination."
                )
            # WHICH ARM WROTE THIS. Stamped only for the trajectory arm, so absent means the
            # default arm and no existing artifact's key set changes. A consumer that loads a
            # trajectory checkpoint into a level-only module gets a level model trained under a
            # different loss and, without this key, nothing it writes says so. Same discipline as
            # stamp_model_arm in the attribution producer: additive, non-default arms only,
            # because widening a stamp schema that unrelated consumers assert on for equality has
            # already broken tests in files nobody had opened.
            extra: dict = {}
            if self._trajectory:
                extra["model_arm"] = "trajectory"
                extra["visit_loss_reduction"] = self._visit_reduction
                if self._val_rate:
                    extra["rate"] = torch.cat(self._val_rate).float().numpy()
                for k, v in traj_metrics.items():
                    extra[k.replace("val/", "")] = float(v)
            try:
                log_dir.mkdir(parents=True, exist_ok=True)
                _np.savez(
                    log_dir / "val_predictions_final.npz",
                    subject_ids=_np.array(self._val_subject_ids, dtype=object),
                    predictions=p_np.astype(_np.float32),
                    targets=t_np.astype(_np.float32),
                    epoch=int(self.current_epoch),
                    mse=mse, mae=mae, rmse=rmse,
                    r2=r2, pearson_r=pearson_r, spearman_rho=spearman_rho,
                    **extra,
                )
            except (OSError, RuntimeError):  # do not let IO crash training
                # Use logger.exception to preserve traceback rather than just
                # the message string.
                import logging as _logging
                _logging.getLogger(__name__).exception(
                    "Failed to persist val predictions",
                )

        if self.blood_align is not None and self._val_align:
            self._write_alignment_readout()

        self._val_preds.clear()
        self._val_targets.clear()
        self._val_subject_ids.clear()
        self._val_visit.clear()
        self._val_rate.clear()
        self._val_align.clear()

    def on_train_epoch_end(self) -> None:
        """Clear the epoch's alignment losses once the validation readout has consumed them.

        LIGHTNING RUNS VALIDATION BEFORE THIS HOOK, which is why the mean is taken in the readout
        and only the clearing happens here. Computing it here instead made the value written beside
        epoch N the mean over epoch N-1: harmless for the final row, which is what gets quoted, and
        wrong for every row above it. The artifacts from the 2026-09-09 seed-42 pair were written
        under that version and carry the lag in their per-epoch column.
        """
        self._align_train_loss.clear()

    def _write_alignment_readout(self) -> None:
        """Score held-out retrieval for this epoch, log it, and persist it beside the predictions.

        THIS IS THE GATE ON EVERY OTHER READING OF THIS ARM. If a donor's tissue projection cannot
        find their own blood among the candidates, the objective did not train and no statement
        about the representation follows from the run, whatever the accuracy delta says.

        It is written as an ARTIFACT rather than only logged because a number that lives in a log
        line has no producer: it cannot be re-read, differenced against the control, or checked
        against the permutation null that was in force when it was computed. The file is rewritten
        at every validation epoch, so it holds the final epoch exactly as `val_predictions_final`
        does, and it carries the per-epoch history beside it so a run that peaked early is visible.
        """
        try:
            if bool(self.trainer.sanity_checking):
                return
            log_dir: Path | None = Path(self.trainer.log_dir) if self.trainer.log_dir else None
        except RuntimeError:
            log_dir = None
        t = torch.cat([x[0] for x in self._val_align])
        b = torch.cat([x[1] for x in self._val_align])
        cov = torch.cat([x[2] for x in self._val_align])
        b_true = torch.cat([x[3] for x in self._val_align])
        if not self._align_permuted and not torch.equal(b, b_true):
            raise RuntimeError(
                "the arm's trained pairing and its true pairing gave different blood projections, "
                "which can only mean the identity map is not the identity map")
        # THE CANDIDATE SET IS THE ONE THE OBJECTIVE TRAINED UNDER, which is not the batch size:
        # a batch of 24 at a union coverage of 346 of 516 puts about 16 covered donors in the
        # softmax, so chance is about 1/16 and not 1/24. It is computed from this fold's own
        # covered fraction rather than a literal, because partial coverage is the sample and each
        # fold has its own denominator.
        n_batch = int((self.config.data.get("dataloader", {}) or {}).get("batch_size", 24))
        frac = float(cov.float().mean()) if len(cov) else 0.0
        k = max(2, int(round(n_batch * frac)))
        seed = int(self.config.experiment.get("seed", 42))
        stats = retrieval_readout(t[cov], b[cov], n_candidates=k, seed=seed)
        # The SECOND readout, and it is the arm's actual claim: does a donor's tissue find THEIR
        # OWN blood. Under the identity pairing it is the same numbers; under the permuted control
        # it is the one that has to sit at chance, while the first says only whether the control
        # learned the false mapping it was given.
        stats_true = (stats if not self._align_permuted
                      else retrieval_readout(t[cov], b_true[cov], n_candidates=k, seed=seed))
        # The CURRENT epoch's mean, taken before `on_train_epoch_end` clears the list.
        self._align_train_epoch = (float(np.mean(self._align_train_loss))
                                   if self._align_train_loss else float("nan"))
        drift = self._alignment_drift()
        # ln(candidates) is where a symmetric InfoNCE starts when it knows nothing, so the training
        # loss is reported beside its own uninformed value rather than as a bare number.
        self._align_history.append({"epoch": int(self.current_epoch), **stats, **drift,
                                    "true_pairing_top1": stats_true["top1_in_candidate_set"],
                                    "true_pairing_p": stats_true["p_vs_permuted_pairing"],
                                    "train_L_align": round(self._align_train_epoch, 4),
                                    "train_L_align_at_no_information": round(
                                        float(np.log(max(k, 2))), 4)})

        if not math.isnan(stats["top1_in_candidate_set"]):
            self.log("val/align_top1", stats["top1_in_candidate_set"], prog_bar=True,
                     sync_dist=True)
            self.log("val/align_percentile_rank", stats["mean_percentile_rank"], prog_bar=False,
                     sync_dist=True)
        logger.info(
            "alignment retrieval, epoch %d: top-1 %.4f over %d candidates against a chance of "
            "%.4f and a permuted-pairing null of %.4f +/- %.4f, p %.5f, on %d covered held-out "
            "donors; whole-fold top-1 %.4f against %.4f; mean percentile rank %.4f; drift g_t "
            "%.4f g_b %.4f",
            int(self.current_epoch), stats["top1_in_candidate_set"], stats["n_candidates"],
            stats["chance_in_candidate_set"], stats["null_mean_in_candidate_set"],
            stats["null_sd_in_candidate_set"], stats["p_vs_permuted_pairing"],
            stats["n_covered_donors"], stats["top1_whole_fold"], stats["chance_whole_fold"],
            stats["mean_percentile_rank"], drift.get("drift_g_t", float("nan")),
            drift.get("drift_g_b", float("nan")),
        )

        if log_dir is None:
            return
        payload = {
            "what": "out-of-fold retrieval of a donor's own ante-mortem blood by their tissue "
                    "projection, the positive control that gates every other reading of this arm",
            "arm": "alignment_permuted_pairing" if self._align_permuted else "alignment",
            "epoch": int(self.current_epoch),
            "objective": {
                "form": "symmetric InfoNCE between g_t(attended) and g_b(the ante-mortem block), "
                        f"both {self._align_dim}-dimensional",
                "weight": self._align_weight,
                "temperature": self._align_temperature,
                "restricted_to": "the covered donors in each batch; uncovered donors are indexed "
                                 "out so their gradient is exactly zero",
            },
            "permutation": self._align_perm,
            "retrieval_trained_pairing": stats,
            "retrieval_true_pairing": stats_true,
            "what_each_readout_is": (
                "trained pairing: the blood this run was trained to match, which for the arm is "
                "the donor's own and for the control is another donor's. True pairing: the "
                "donor's own blood in both. The arm's claim is the second one, and for the arm the "
                "two are the same numbers by construction"),
            "final_epoch": self._align_history[-1],
            "per_epoch": self._align_history,
            "how_to_read_it": "at chance, the objective did not train and nothing about blood "
                              "follows from this run. The drift figures separate an objective that "
                              "never moved from one that moved and still cannot retrieve.",
        }
        try:
            log_dir.mkdir(parents=True, exist_ok=True)
            (log_dir / "align_retrieval_final.json").write_text(
                json.dumps(payload, indent=1) + "\n")
        except OSError:
            logger.exception("Failed to persist the alignment retrieval readout")

    def _trajectory_val_metrics(self) -> dict[str, float]:
        """Every trajectory reading for this val epoch, over the whole val set at once.

        Batches carry different visit widths, so they are padded to the deepest donor in the epoch
        before being concatenated. The mask travels with them, so widening a batch's padding cannot
        change any of these numbers, which is asserted directly in the tests.
        """
        if not self._val_visit:
            return {}
        v_max = max(int(t[2].shape[1]) for t in self._val_visit)

        def _pad(x: torch.Tensor) -> torch.Tensor:
            if x.shape[1] == v_max:
                return x
            pad = torch.zeros(x.shape[0], v_max - x.shape[1], dtype=x.dtype)
            return torch.cat([x, pad], dim=1)

        level = torch.cat([t[0] for t in self._val_visit]).float()
        rate = torch.cat([t[1] for t in self._val_visit]).float()
        lag = torch.cat([_pad(t[2]) for t in self._val_visit]).float()
        target = torch.cat([_pad(t[3]) for t in self._val_visit]).float()
        mask = torch.cat([_pad(t[4]) for t in self._val_visit])

        out: dict[str, float] = {
            "val/r2_within_donor": within_donor_r2(level, rate, lag, target, mask),
        }

        # HOW CORRELATED THE TWO OUTPUTS ARE, which is the diagnostic the death anchor buys its
        # comparability with. Anchoring at death leaves the level and the rate correlated across
        # donors, and per-donor centring would have decorrelated them at the cost of making the
        # level a different estimand for every donor. So the correlation is REPORTED rather than
        # removed, and it has a reference: the two deployed TARGETS themselves agree at Pearson
        # +0.6732 and Spearman +0.7259 over the 468 donors carrying both. A value near that is the
        # arm reproducing a property of the phenotype; one far above it is the two outputs
        # collapsing toward a single degree of freedom, which is a real failure mode and has to be
        # visible rather than inferred.
        lv, rt = level.numpy().astype(float), rate.numpy().astype(float)
        if len(lv) >= 3 and lv.std() > 0 and rt.std() > 0:
            out["val/corr_level_rate"] = float(np.corrcoef(lv, rt)[0, 1])

        # The plain per-visit R2, logged as context. Section 1 of the design measured that a
        # per-donor constant already reaches 0.6989 of this quantity, so it is dominated by the
        # level and is reported rather than optimised.
        m = mask.float()
        pred = trajectory_predictions(
            level, rate, lag, anchor_lag_years=self._anchor_lag_years)
        ss_res = float(((pred - target).pow(2) * m).sum())
        mean_t = float((target * m).sum() / m.sum())
        ss_tot = float(((target - mean_t).pow(2) * m).sum())
        out["val/r2_visit"] = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

        # The rate output against the deployed decline arm's own target, on the donors that target
        # is defined for. Their count is logged beside it, because a metric on a sub-cohort read
        # against the full-cohort denominator is a reading error this project has paid for.
        if self._rate_target_map and self._val_subject_ids:
            y = np.array([self._rate_target_map.get(str(s), float("nan"))
                          for s in self._val_subject_ids], dtype=float)
            r = rate.numpy().astype(float)
            ok = np.isfinite(y) & np.isfinite(r)
            out["val/n_donors_with_a_rate_target"] = float(int(ok.sum()))
            if int(ok.sum()) >= 5 and float(y[ok].std()) > 0:
                out["val/r2_rate"] = float(
                    1.0 - ((y[ok] - r[ok]) ** 2).sum() / ((y[ok] - y[ok].mean()) ** 2).sum()
                )
                if float(r[ok].std()) > 0:
                    out["val/pearson_rate"] = float(np.corrcoef(r[ok], y[ok])[0, 1])
        return out

    # ------------------------------------------------------------------ #
    # Optimizer                                                          #
    # ------------------------------------------------------------------ #
    def configure_optimizers(self) -> dict[str, Any]:
        train_cfg = self.config.training

        # lr and weight_decay: some configs set them at the top-level of
        # `training`, while the project default lives under `training.optimizer`.
        # Honor both so this module works against either shape. Top-level
        # wins when both are present; warn so the user notices the override.
        top_lr = train_cfg.get("lr")
        opt_lr = train_cfg.optimizer.lr if "lr" in train_cfg.optimizer else None
        if top_lr is not None and opt_lr is not None and top_lr != opt_lr:
            logger.warning(
                "Both training.lr=%s and training.optimizer.lr=%s are set; "
                "using top-level training.lr (%s).", top_lr, opt_lr, top_lr,
            )
        lr = top_lr if top_lr is not None else opt_lr
        if lr is None:
            lr = train_cfg.optimizer.lr  # KeyError if neither is set

        top_wd = train_cfg.get("weight_decay")
        opt_wd = train_cfg.optimizer.get("weight_decay")
        if top_wd is not None and opt_wd is not None and top_wd != opt_wd:
            logger.warning(
                "Both training.weight_decay=%s and "
                "training.optimizer.weight_decay=%s are set; using "
                "top-level training.weight_decay (%s).",
                top_wd, opt_wd, top_wd,
            )
        weight_decay = top_wd if top_wd is not None else opt_wd
        if weight_decay is None:
            weight_decay = 0.0

        # betas: same top-level-then-optimizer precedence as lr / weight_decay,
        # so training.optimizer.betas is honored instead of being silently dropped.
        top_betas = train_cfg.get("betas")
        opt_betas = train_cfg.optimizer.get("betas")
        if (
            top_betas is not None
            and opt_betas is not None
            and tuple(top_betas) != tuple(opt_betas)
        ):
            logger.warning(
                "Both training.betas=%s and training.optimizer.betas=%s are "
                "set; using top-level training.betas (%s).",
                top_betas, opt_betas, top_betas,
            )
        resolved_betas = top_betas if top_betas is not None else opt_betas
        if resolved_betas is None:
            resolved_betas = (0.9, 0.999)
        betas = tuple(resolved_betas)

        optimizer = torch.optim.AdamW(
            (p for p in self.parameters() if p.requires_grad),
            lr=float(lr),
            weight_decay=float(weight_decay),
            betas=betas,
        )

        # Cosine annealing with linear warmup — matches the pattern in
        # CognitiveResilienceLightningModule.configure_optimizers for the
        # deterministic head. Both call sites delegate to
        # ``build_cosine_warmup_scheduler`` for a single source of truth.
        sched_cfg = train_cfg.get("scheduler", {}) or {}
        warmup_epochs = int(sched_cfg.get("warmup_epochs", 5))
        eta_min = float(sched_cfg.get("eta_min", 1e-6))
        max_epochs = int(train_cfg.get("max_epochs", 60))
        # Match prior behaviour: clamp t_max to >= 1 even when
        # warmup_epochs >= max_epochs (resdec configs allow short
        # smoke-runs where this could happen).
        t_max_override = max(1, max_epochs - warmup_epochs)

        scheduler = build_cosine_warmup_scheduler(
            optimizer,
            max_epochs=max_epochs,
            warmup_epochs=warmup_epochs,
            eta_min=eta_min,
            t_max_override=t_max_override,
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
                "frequency": 1,
            },
        }
