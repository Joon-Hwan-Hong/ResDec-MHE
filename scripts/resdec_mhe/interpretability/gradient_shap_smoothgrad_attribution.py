"""GradientSHAP + SmoothGrad attribution-method robustness companion to
``captum_composite_attribution.py``.

For each fold, loads the same max-R² ``best-*.ckpt`` and reuses the
``_ResDecCompositeWrapper`` (encoder + ResDec-MHE head as pseudobulk → scalar
``f̂_1``). Runs **two** Captum methods on the val pseudobulk:

  * **GradientSHAP** (``captum.attr.GradientShap``) — n_samples gaussian-noise
    samples, baselines = stack of [zeros, 5 random gaussian baselines drawn from
    a stdev-matched per-fold distribution]. SmoothGrad-flavored sampling around
    the input combined with a baseline-distribution expectation.
  * **SmoothGrad** (``captum.attr.NoiseTunnel(IntegratedGradients)`` with
    ``nt_type="smoothgrad"``, ``nt_samples=10``, ``stdevs=0.1``) — averages IG
    over noisy copies of the input. Tests whether the IG ranking is stable to
    input-space noise.

Goal: confirm that the Splatter-dominant + LAMP5-LHX6 / Chandelier secondary
findings from IG are **robust to attribution-method choice**.

Cohort seam (``--cohort`` / ``--region``): on ``--cohort rosmap`` (default; the source
path and the artifact schema are unchanged) the 5 folds PARTITION the ROSMAP cohort, so
concatenating them gives each npz one out-of-fold row per subject. On ``--cohort seaad``
every fold model attributes
the FULL SEA-AD region roster (one single-donor batch per donor, matching this script's
``batch_size=1`` single-subject baseline contract), so the per-fold rows are collapsed
to one per-donor MEAN row by ``fold_ensemble.collapse_or_concat``, ordered by sorted
donor id rather than by fold.

Reproducibility (``--baseline-seed``): both methods draw noise from PROCESS-WIDE
generators inside Captum. ``attribute_one_fold`` gives each method its own sub-seed on
each batch, derived from ``(--baseline-seed, fold, batch index, method)`` and held off
the dedicated baseline generator's own seed, so a rerun at identical settings draws the
identical noise SEQUENCE and a change to one method's sampling cannot move the other's
output. Left ungoverned the streams disagree between identical invocations: measured on
ROSMAP, per-cell-type Spearman 0.997 between two 5-fold runs at identical settings,
against 1.000 for SmoothGrad. See ``_method_noise_seed`` for the derivation and
``_seed_noise_streams`` for which streams and why the seeding is scoped.

A seeded RNG stream is NOT bit-exact GPU arithmetic, and the residual gap is measured
rather than assumed. ``torch.use_deterministic_algorithms`` is deliberately not enabled
here and must not be, so non-deterministic CUDA kernels in the model still move the
numbers between runs. The encoder's ``scatter_add_`` is one, by atomic adds in undefined
order (``src/models/components/hgt_conv_tensor.py:244-246``, which names set_transformer
attention as another), and attribution differentiates through all of it.

MEASURED, two identical seeded runs of ROSMAP fold 0 on one GPU (104 donors x 31 cell
types x 4785 genes, on the batched GradientSHAP path). Neither method is bitwise equal:
88.6 percent of GradientSHAP elements and 70.8 percent of SmoothGrad elements differ.
The differences are tiny and rank-inert. Per-element max|diff| 9.31e-10 for both,
against a mean |attribution| of 1.43e-05 (GradientSHAP) and 1.51e-05 (SmoothGrad), so
6.5e-05 and 6.2e-05 of scale.
Per-cell-type Spearman is 1.0 EXACTLY for both, with identical rank order across all 31
cell types; over the finer 148335-element (cell type, gene) vector it is 0.999999999999,
where 1192 ranks move for GradientSHAP (0.80 percent, by at most 2 positions) and 708 for
SmoothGrad (0.48 percent, by at most 1). Read against G1's tolerance of >= 0.99 that is a
wide margin, and against the 0.997 the unseeded runs gave it is the property the seeding
buys: rank-stability at the reporting granularity, not bitwise equality.

Why every Captum expansion runs one replica at a time. Two independent reasons, and the
BINDING one is architectural rather than a defect. ``_ResDecCompositeWrapper.forward``
makes ONE head call over the whole expanded ``B0*K`` batch, and ``NPTStage.forward``
reshapes that batch into the attention SEQUENCE (``z_cond.unsqueeze(0)``,
``src/models/resdec_head/npt_stage.py:122-123``, whose own docstring states the
batch-composition dependence), so a row's output depends on the other rows it is co-batched
with. The K replicas of an expansion carry DIFFERENT pseudobulk, one per interpolation step
or per noise draw, so they are not copies of one donor: under any ``tile_factor > 1`` the
function attributed at one replica is a function of the other replicas too, which is not
the single-donor ``f̂_1`` the estimand names. Repairing the CCC edge tiling described next
would therefore NOT make a batched expansion safe. The only variant that preserves the
estimand is a PER-REPLICA head call, which is a different attributed function from the
deployed one and is not implemented here. That is what makes the batched arms
irreproducible as estimates rather than merely cheaper: the wall-time saving a stacked
forward offers is unavailable at this estimand.

CCC edges under a Captum-expanded batch (``--gs-batched-samples``):
``_BatchTilingWrapper._tile_fixed`` passes the CCC edge tensors through untiled, and
those tensors ARE batch-indexed (``src/data/collate.py:207`` offsets edge node indices
per sample, ``HGTConvTensor`` indexes the flattened ``B*N`` space), so under one
``n_samples=K`` call every edge addresses replica 0 and replicas 1..K-1 receive zero
contribution from every HGT convolution. SmoothGrad reaches ``NoiseTunnel``'s
``nt_samples_batch_size`` directly and defaults it to 1, so no two of its noisy copies
share an expanded batch; ``GradientShap.attribute`` builds its own ``NoiseTunnel`` and
omits that argument (``captum/attr/_core/gradient_shap.py:264-283``), so the GradientSHAP
path reaches it from outside instead, running K calls at ``n_samples=1`` and averaging.
That is the DEFAULT, because it is the arm on which every replica sees the CCC graph the
method claims to attribute through. It trades wall time for peak VRAM, the K-replica
GradientSHAP expansion being the memory driver of the run. ``--gs-batched-samples``
restores the batched call. The two are the same estimator over the same draw
distribution (see ``_gradient_shap_attribute``), differing only in RNG consumption
order, so they do not agree element by element on a given seed; both stay runnable so
either can be reproduced.

SmoothGrad expands TWICE, and either expansion alone reaches the same untiled edges, so
reaching ``_BatchTilingWrapper.forward``'s bypass is a JOINT condition on both.
``--sg-nt-batch-size`` chunks the noisy copies and defaults to 1, so no two copies share
a batch. Captum then runs ``min(max(1, --internal-batch-size // n_examples), n_steps)``
interpolation steps per forward (``captum/attr/_utils/batching.py:58,78``) and the noise
chunk IS that example count, so chunking the noise alone would let the IG steps stack
into the forward in its place; ``--internal-batch-size`` therefore defaults to 1 as
well. Together the two defaults MEET the joint condition, and a bare invocation reaches
the bypass.

That second default is not a wash against sampling noise, which is what separates it
from the GradientSHAP arm above. MEASURED on ROSMAP over the five val folds, one compute
process each, on the per-cell-type mean-|attribution| vector the consensus reads:
switching the interpolation tiling off with the noise draw held FIXED moves SmoothGrad
to rho 0.99556 with 2 cell types moving at least 3 rank positions, against a floor of
EXACTLY 1.00000 for a rerun of the same path at the same seed AND 1.00000 for a full
re-draw at a different seed. So the tiling moved the ranking further than the method's
own noise realization does. GradientSHAP is bitwise identical across the same two arms,
which is the control confirming ``--internal-batch-size`` reaches SmoothGrad alone. The
cost is 2.47x wall (2850 to 7031 s) and peak VRAM FALLS from 6669 to 4109 MiB.

Structural floor (``--input-shuffle``): the same two attributions recomputed on an
input whose biological structure has been destroyed but whose stated marginal is
preserved, so a downstream concordance can be read as ``observed - floor``. ``none``
(default) is the observed arm and leaves the ROSMAP source path untouched;
``gene_axis`` / ``marginal_matched`` each write to a SIBLING output directory suffixed
``_shuffle_<kind>``. Because one run of this script writes BOTH methods, GradientSHAP
and SmoothGrad necessarily share the identical shuffled input draw on a given arm, so
their floor family members are strongly dependent. That is disclosed downstream, not
fixed here.

Output (default ``outputs/canonical/interpretability/captum_robustness/``):
  - gradientshap_attributions.npz       — keys: subject_ids [N], attributions
                                          [N, C, G] (float32),
                                          predictions_residual [N], fold [N]. On the
                                          fold-ensembled seaad path ``fold`` is the
                                          sentinel -1 (no single fold owns a collapsed
                                          row) and both ``n_folds_ensembled`` (0-d)
                                          and ``folds_ensembled`` [n_folds] are added:
                                          the count alone cannot say WHICH folds ran.
  - smoothgrad_attributions.npz         — same schema
  - {gradientshap,smoothgrad}_attribution_summary_absfirst.json
                                        — seaad only. The SENSITIVITY estimand,
                                          mean_f |attr|, beside the PRIMARY
                                          |mean_f attr| summaries. The two agree only
                                          where folds agree in sign; each file stamps
                                          its own ``estimand``.
  - {gradientshap,smoothgrad}_attribution_summary.json
                                        — per-method top-K lists, each carrying a
                                          ``timing`` block (checkpoint-and-datamodule
                                          load versus attribute, summed over folds) so
                                          the run's load share is readable from the
                                          artifact.
  - per_fold_attributions.npz           — seaad only. The SIGNED per-(fold, donor) rows
                                          of BOTH methods, which the collapse consumes
                                          and discards, one array per fold under
                                          ``<name>_fold<id>`` plus a
                                          ``provenance_json`` stamp block. A ROSMAP
                                          fold set partitions the cohort, so no
                                          cross-fold stack exists there and none is
                                          written. Keeping it is what lets a further
                                          collapse estimand be computed from disk
                                          instead of from a re-run of the grid.
  - attribution_methods_comparison.json — per-method top-K lists +
                                          Spearman ρ matrix between IG /
                                          GradientSHAP / SmoothGrad rankings
                                          (over the C × G mean-|attribution|
                                          vector). Includes a provenance block
                                          (git_sha, args, captum version).
  - _partial_folds/fold<N>.npz          — one fold's rows, written the moment that fold
                                          finishes. Not a result and not read by any
                                          consumer: an invocation here runs 0.95 to 3.4 h,
                                          so this is the difference between a crash
                                          costing the fold in flight and it costing every
                                          fold already completed. Re-invoking with the
                                          same arguments serves the finished folds back
                                          off disk and computes only the rest.

Resume
------
Each spill carries a stamp of the producer, the worktree HEAD, the device kind and every
CLI argument that can move a value, and is reused only on an exact match, so an artifact
cannot be silently assembled from two different arms. A mismatch names the differing keys
in the log and recomputes the fold. The clobber refusal is untouched by any of this: the
spills live in their own subdirectory, outside the guarded output roster, so a directory
holding a COMPLETE prior result is refused exactly as before and resume is reachable only
where that refusal did not fire. ``--smoke`` is part of the stamp, so a one-fold smoke
spill is never served into a full run. Deleting ``_partial_folds/`` forces a full
recompute. ``resumed_folds`` on every summary records which folds an artifact took off
disk, since the ``timing`` block beside it covers only the folds the last invocation ran.

Usage
-----
    PYTHONPATH=<worktree-root> \\
    CUDA_VISIBLE_DEVICES=0 \\
    uv run python scripts/resdec_mhe/interpretability/gradient_shap_smoothgrad_attribution.py \\
        --pred-root outputs/canonical/p5_canonical_seed42 \\
        --out-dir outputs/canonical/interpretability/captum_robustness \\
        --n-steps 50

Smoke-test mode (single fold, tiny budget)::

    uv run python scripts/resdec_mhe/interpretability/gradient_shap_smoothgrad_attribution.py \\
        --smoke --gs-n-samples 2 --sg-n-samples 2 --n-steps 8

The smoke run aborts (sys.exit 2) if wall time exceeds ``--smoke-max-min``
(default 10).

Arguments mirror ``captum_composite_attribution.py`` plus a few method-specific
knobs (``--gs-n-samples``, ``--gs-n-baselines``, ``--gs-stdevs``,
``--sg-n-samples``, ``--sg-stdevs``, ``--ig-vs-path``).

Write guards, also mirroring the IG producer: ``--allow-overwrite`` is required to write
into a resolved out-dir that already holds either method's npz or summary, and
``--allow-canonical-overwrite`` to write into a direct child of
``outputs/canonical/interpretability/``. The second means the ``--out-dir`` DEFAULT
below is refused without the flag, deliberately: it is the committed v8 artifact that the
G1 anchor, the supplementary tables and the consensus figure read.

``--ig-npz-path`` is NOT redirected by the ``_shuffle_<kind>`` derivation, so on a floor
arm it still points at whatever it was given. The IG npz's ARM and REGION are read from
the summary beside it and must match this run's, for the same reason its COHORT must: the
npz schema is identical across arms, regions and cohorts, so a mismatch is reported as a
method-robustness rho rather than caught.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import logging
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
from captum.attr import GradientShap, IntegratedGradients, NoiseTunnel
from omegaconf import OmegaConf
from scipy.stats import spearmanr
from tqdm import tqdm

_WORKTREE_ROOT = Path(__file__).resolve().parents[3]
if not (_WORKTREE_ROOT / "src").is_dir():
    raise RuntimeError(
        f"sys.path bootstrap failed: {_WORKTREE_ROOT}/src not found; "
        "set PYTHONPATH=<worktree-root>."
    )
sys.path.insert(0, str(_WORKTREE_ROOT))

import captum  # noqa: E402  - for provenance version stamp
from src.analysis.whole_model.batch_provider import (  # noqa: E402
    build_seaad_region_batch,
    seaad_region_roster,
)
from src.analysis.whole_model.fold_ensemble import (  # noqa: E402
    ABSFIRST_ESTIMAND,
    N_FOLDS,
    PER_FOLD_ATTRIBUTIONS_FILENAME,
    PER_FOLD_ESTIMAND,
    PRIMARY_ESTIMAND,
    average_rows_over_folds,
    collapse_or_concat,
    fold_spill_stamp,
    run_folds_with_resume,
    save_per_fold_stack,
    stamp_fold_ensemble,
    stamp_resumed_folds,
)
from src.analysis.whole_model.inputs import (  # noqa: E402
    INPUT_SHUFFLE_NONE,
    refuse_canonical_interpretability_write,
    refuse_existing_outputs,
    stamp_provenance,
)
from src.analysis.whole_model.structural_floor import SHUFFLE_KINDS  # noqa: E402
from src.data.cohorts.seaad import SeaadCohort  # noqa: E402
from src.data.constants import CELL_TYPE_ORDER  # noqa: E402
from src.data.feature_loaders import compute_age_stats_from_training  # noqa: E402
from src.data.splits import load_splits  # noqa: E402
from src.utils.cell_types import pad_cell_type_names  # noqa: E402
from src.utils.provenance import git_sha, pick_max_r2_ckpt  # noqa: E402

from scripts.resdec_mhe.interpretability._fold_loader import (  # noqa: E402
    load_fold_model_and_val_batches,
    move_batch_to_device,
)

# Reuse the wrapper + summary helpers from the canonical IG orchestrator —
# same input contract (pseudobulk [B, C, G] → residual scalar) so the only
# axis that varies is the attribution method itself. The structural-floor arm
# helpers come from there too, so the two producers cannot drift on where an arm
# writes, on how its loader is built, on how its input is shuffled, or on what it
# stamps.
from scripts.resdec_mhe.interpretability.captum_composite_attribution import (  # noqa: E402
    DEFAULT_PRED_ROOT,
    IG_OUTPUT_FILENAMES,
    RunTiming,
    SeaadRegionBatches,
    _ResDecCompositeWrapper,
    # IMPORTED, NEVER REIMPLEMENTED. The goal spec's line on this is "Change both or
    # neither", and the IG producer's own note says two copies of five lines is how the
    # two arms of a comparison drift apart one flag at a time. The donor-mean reference,
    # its train-only assertion, the D-1 guard and the D-5 matched-floor construction are
    # therefore the SAME objects on both producers, not parallel implementations.
    _fold_donor_mean_baseline,
    _load_gene_names,
    _matched_shuffle_baselines,
    _require_shuffle_baseline_choice,
    apply_input_shuffle,
    rosmap_val_loader,
    shuffle_arm_out_dir,
    stamp_ig_baseline,
    stamp_shuffle_baseline,
    shuffle_stamps,
    summarize,
)

# SEA-AD cohort config (relative to the repo-root cwd, matching this script's
# existing OmegaConf.load("configs/default.yaml") convention). Only read on the
# ``--cohort seaad`` path; the default ``rosmap`` path never touches it.
_SEAAD_COHORT_CONFIG = "configs/cohorts/seaad.yaml"

# The artifacts THIS producer writes, and therefore the ones whose presence in a
# resolved out-dir means a previous run is about to be clobbered.
# One run writes BOTH methods, so a half-written attempt that produced only the
# GradientSHAP pair must block a resume in place just as a complete one does.
# ``attribution_methods_comparison.json`` and the seaad-only ``_absfirst`` summaries are
# derived from these and never exist without them.
# The seaad-only per-fold sidecar IS listed, because it is written BEFORE the four
# below and is therefore the one artifact a crashed run can leave behind alone, and
# because it is the only copy of the stack the collapse discards.
GS_OUTPUT_FILENAMES = (
    "gradientshap_attributions.npz",
    "gradientshap_attribution_summary.json",
    "smoothgrad_attributions.npz",
    "smoothgrad_attribution_summary.json",
    PER_FOLD_ATTRIBUTIONS_FILENAME,
)

# The IG summary that sits beside an ``--ig-npz-path`` and carries the arm, region and
# cohort stamps the comparison axis is checked against. Taken from the IG producer's own
# artifact roster rather than restated, so the file this reads and the file that producer
# writes are one name. Selected by suffix rather than by position, so a reordering of that
# roster cannot silently point this at another artifact.
# This unpack REQUIRES exactly one ``_summary.json`` entry in ``IG_OUTPUT_FILENAMES``.
# Adding a second (an ``_absfirst`` sidecar, say, to bring it under
# ``refuse_existing_outputs``) makes this module fail at IMPORT time, a long way from
# the roster that caused it. Widen the selection here in the same change.
(_IG_SUMMARY_FILENAME,) = [
    name for name in IG_OUTPUT_FILENAMES if name.endswith("_summary.json")
]

logger = logging.getLogger(__name__)


def sampling_arm_stamps(args: argparse.Namespace) -> dict[str, object]:
    """The SAMPLING-path identity of a run, as summary keys.

    Every knob here has two runnable arms that produce different numbers, and the npz
    schema is identical across all of them, so without these keys an artifact cannot be
    placed on the path that produced it and two arms are indistinguishable by content.
    The same reasoning as ``shuffle_stamps``, one axis over: that one records WHICH
    INPUT was attributed, this one records HOW it was sampled.

    Every flag is read DIRECTLY off the namespace. A defaulted read would stamp one arm's
    identity onto an artifact produced on the other whenever a flag is renamed or dropped,
    which is a confident lie in the one field whose whole job is to be believed. An
    AttributeError is the reportable failure instead.
    """
    return {
        "gs_batched_samples": bool(args.gs_batched_samples),
        "sg_nt_batch_size": int(args.sg_nt_batch_size),
        "internal_batch_size": int(args.internal_batch_size),
    }


# Offset that keeps the GLOBAL noise seed off the dedicated baseline generator's seed.
# Two torch generators handed the SAME seed emit the SAME sequence, so seeding the
# process-wide stream with the baseline generator's own ``baseline_seed + fold`` would
# make NoiseTunnel's input noise a replica of the gaussian baselines instead of an
# independent draw, correlating the two by construction.
_NOISE_SEED_OFFSET = 1_000_003

# Stream index per attribution method. Both methods read the SAME process-wide
# generators and GradientSHAP is attributed first, so on one shared stream SmoothGrad
# would resume from wherever GradientSHAP stopped: a change to GradientSHAP's sampling
# would then move SmoothGrad's output for a reason unrelated to SmoothGrad, and a
# SmoothGrad diff would not be evidence about SmoothGrad.
_METHOD_STREAM_INDEX = {"gradientshap": 0, "smoothgrad": 1}

# Batch-index stride in the per-batch sub-seed packing. A batch index at or above it
# would alias onto the next fold's block, so :func:`_method_noise_seed` refuses one
# rather than colliding silently. A fold's roster is one batch per subject, orders of
# magnitude below this.
_MAX_BATCHES_PER_FOLD = 4096


def _noise_seed(baseline_seed: int, fold: int) -> int:
    """Per-fold seed for the GLOBAL noise streams, derived from ``--baseline-seed``.

    Deliberately NOT the dedicated baseline generator's ``baseline_seed + fold``, on two
    counts. :data:`_NOISE_SEED_OFFSET` keeps the two streams from coinciding, because two
    torch generators handed the same seed emit the same sequence. And ``baseline_seed`` is
    scaled by :data:`N_FOLDS` so that seeds do not ALIAS across folds: under plain
    addition ``(42, fold=1)`` and ``(43, fold=0)`` would land on one stream, which would
    silently couple the arms of a seed-sensitivity sweep. The baseline generator keeps its
    own ``seed + fold`` convention unchanged, so the two formulas differ on purpose.

    The modulus keeps the result inside numpy's legal seed range ``[0, 2**32)`` for ANY
    ``--baseline-seed``, including a negative or 64-bit one that
    ``torch.Generator.manual_seed`` accepts but ``np.random.seed`` rejects.
    """
    return (int(baseline_seed) * N_FOLDS + int(fold) + _NOISE_SEED_OFFSET) % 2**32


def _method_noise_seed(
    baseline_seed: int, fold: int, batch_index: int, method: str,
) -> int:
    """Sub-seed for ONE method's noise draws on ONE batch of ONE fold.

    A positional-radix packing of ``(baseline_seed, fold, batch_index, method)`` that
    extends :func:`_noise_seed`, so every tuple owns a distinct stream: the
    :data:`N_FOLDS` scaling separates ``(42, fold=1)`` from ``(43, fold=0)``, the
    :data:`_MAX_BATCHES_PER_FOLD` stride separates batches within a fold, and
    :data:`_METHOD_STREAM_INDEX` separates the two methods within a batch.
    :data:`_NOISE_SEED_OFFSET` keeps the result off the dedicated baseline generator's
    ``baseline_seed + fold``, since two torch generators handed the same seed emit the
    same sequence.

    Deriving from a batch COUNTER is what makes a per-batch reseed reproducible rather
    than degenerate: reseeding every batch with one fold-level constant would hand every
    batch the identical noise. It also makes a subject's noise independent of how many
    subjects preceded it, so the stream is resumable and order-independent.

    The modulus keeps the result inside numpy's legal seed range ``[0, 2**32)`` for ANY
    ``--baseline-seed``, including a negative or 64-bit one that
    ``torch.Generator.manual_seed`` accepts but ``np.random.seed`` rejects.
    """
    batch_index = int(batch_index)
    if not 0 <= batch_index < _MAX_BATCHES_PER_FOLD:
        raise ValueError(
            f"batch_index {batch_index} is outside "
            f"[0, {_MAX_BATCHES_PER_FOLD}); the sub-seed packing would alias it onto "
            "another fold's noise stream."
        )
    stream = _METHOD_STREAM_INDEX[method]
    packed = (
        (int(baseline_seed) * N_FOLDS + int(fold)) * _MAX_BATCHES_PER_FOLD
        + batch_index
    ) * len(_METHOD_STREAM_INDEX) + stream
    return (packed + _NOISE_SEED_OFFSET) % 2**32


def _seed_noise_streams(seed: int, device: torch.device) -> None:
    """Seed, in place, the GLOBAL streams Captum's noise draws read.

    WHICH streams, read off captum 0.8.0 and then confirmed by running it rather than
    inferred:

      * **torch, on the INPUT'S DEVICE.** ``NoiseTunnel._add_noise_to_input`` draws
        ``torch.normal(0, stdev_expanded)`` with ``stdev_expanded`` built on
        ``input.device`` (``captum/attr/_core/noise_tunnel.py:349-357``), so on a CUDA
        run the noise comes from that device's default generator, not the CPU one.
        Both methods consume it: GradientShap runs NoiseTunnel internally
        (``captum/attr/_core/gradient_shap.py:269-283``).
      * **numpy, global.** GradientShap ALSO reads the numpy global stream twice, for
        the interpolation coefficient (``gradient_shap.py:370-371``,
        ``np.random.uniform``) and for which baseline each sample draws
        (``captum/_utils/common.py:400-402``, ``np.random.choice``). Seeding torch
        alone therefore leaves GradientSHAP irreproducible while SmoothGrad, which
        keeps a fixed zero baseline and wraps a deterministic IG, becomes reproducible.
        Measured on a nonlinear CPU stand-in: torch-only and numpy-only seeding each
        left GradientSHAP differing between two calls, both together made it agree
        exactly.

    The seeded set is exactly the set :func:`_forked_noise_rng` forks:
    ``default_generator`` for CPU, and ``cuda.manual_seed`` under ``cuda.device`` for
    the run device alone. The blunt one-line ``torch.manual_seed`` would instead reach
    EVERY visible CUDA device through ``cuda.manual_seed_all`` and so reset device
    generators the fork never captured and cannot put back. The dedicated baseline
    generator is a user-owned ``torch.Generator``, neither forked nor seeded here, so
    its draws are untouched.

    This is a side effect on everything downstream in the process, so it is only ever
    called inside :func:`_forked_noise_rng`.
    """
    torch.default_generator.manual_seed(seed)
    if device.type == "cuda":
        with torch.cuda.device(device):
            torch.cuda.manual_seed(seed)
    np.random.seed(seed)


@contextlib.contextmanager
def _forked_noise_rng(seed: int, device: torch.device) -> Iterator[None]:
    """Seed the GLOBAL RNG streams Captum reads, then restore the caller's.

    The save/restore boundary for :func:`_seed_noise_streams`, which names the streams
    and does the seeding. The torch streams are forked with ``torch.random.fork_rng``
    and the numpy state is saved and restored explicitly. That fork-and-restore SHAPE
    mirrors ``run_structural_floor._untrained_model``; the seeding call inside it
    deliberately does not, because that sibling pairs ``fork_rng(devices=[])`` with the
    device-wide ``torch.manual_seed``.

    Entered ONCE per fold and never re-entered inside it: a second entry would snapshot
    a state the first had already displaced and restore that instead of the caller's.
    The per-batch, per-method sub-seeding happens inside this one scope, so it needs no
    save/restore of its own.

    This buys a reproducible RNG STREAM, not bit-exact GPU arithmetic.
    ``torch.use_deterministic_algorithms`` (``src/utils/reproducibility.py``) is
    deliberately NOT enabled and must not be: it can hard-error on ops with no
    deterministic kernel, and it would shift these numbers relative to the cached v8
    artifacts the G1 anchor compares against, buying a property the spec never asked
    for at the cost of the one it did. What the residual nondeterminism actually costs
    was measured, not assumed: about 1e-9 per element, per-cell-type Spearman exactly
    1.0. The MODULE docstring carries the full figures.
    """
    devices = [device] if device.type == "cuda" else []
    numpy_state = np.random.get_state()
    try:
        with torch.random.fork_rng(devices=devices):
            _seed_noise_streams(seed, device)
            yield
    finally:
        np.random.set_state(numpy_state)


class _BatchTilingWrapper(torch.nn.Module):
    """Wraps ``_ResDecCompositeWrapper`` and auto-tiles fixed inputs.

    Captum's GradientSHAP / NoiseTunnel internally replicate the input along
    the batch dimension (n_samples copies). The encoder strictly validates
    that ``cell_type_mask``, ``cell_offsets``, ``pathology`` etc. all share
    the **same** batch size as ``pseudobulk``. This wrapper detects the size
    mismatch in ``forward()`` and tiles the cached fixed inputs along dim 0
    to match.

    For the ragged ``cell_data`` / ``cell_offsets`` pair: ``cell_offsets``
    is replicated K times (each copy still points into the same flat
    ``cell_data``), giving K identical cell-context replicas. This is the
    correct semantics for IG/GS/SG since only ``pseudobulk`` is being noised.
    """

    def __init__(self, base: "_ResDecCompositeWrapper"):
        super().__init__()
        self.base = base
        self._original_fixed: dict = {}

    def set_fixed_inputs(self, batch: dict) -> None:
        # Capture both sides: forward to the inner wrapper, and keep our own
        # copy for tiling logic.
        self.base.set_fixed_inputs(batch)
        self._original_fixed = dict(self.base._fixed_kwargs)
        self._B0 = int(batch["pseudobulk"].shape[0])

    def _tile_fixed(self, tile_factor: int) -> dict:
        """Tile each cached fixed kwarg along dim 0 by ``tile_factor``.

        Strategy
        --------
        Goal: lay out tiled ``cell_data`` and ``cell_offsets`` so that the
        cell_transformer's linear traversal ``arange(cell_data.shape[0])``
        consistently lands in the right (sample, replica, type) group when
        the batch dim is expanded by Captum to ``B*K``.

        The cell_transformer expects:
          * ``cell_data``: flat ``[total_cells_internal, n_genes]``.
          * ``cell_offsets``: ``[B*K, n_types+1]`` with absolute pointers
            into ``cell_data``.
          * ``counts_flat.sum() == total_cells_internal``.

        Our layout (per-sample K-tile so that ``arange`` traversal is
        consistent):
          * ``cell_data_tiled``: for each sample i, repeat its slice
            ``cell_data[orig_offsets[i, 0] : orig_offsets[i, n_types]]`` K
            times consecutively. Sample 0's K replicas occupy
            ``[0, K * count_0)``; sample 1's K replicas occupy
            ``[K * count_0, K * count_0 + K * count_1)``; etc.
          * ``cell_offsets_tiled``: for row ``i*K + k``, type t,
            ``offset = sample_starts_tiled[i] + k * count_i + within_sample[i, t]``,
            where ``within_sample[i, t] = orig_offsets[i, t] - orig_offsets[i, 0]``
            and ``sample_starts_tiled[i] = K * sum_{j<i} count_j``.

        Other fixed kwargs (``cell_type_mask``, ``pathology``) tile via
        standard ``repeat_interleave`` along dim 0. ``ccc_*`` graph edges
        are batch-invariant and pass through unchanged.
        """
        if tile_factor <= 1:
            return dict(self._original_fixed)

        tiled: dict = {}
        cell_offsets = self._original_fixed.get("cell_offsets")
        cell_data = self._original_fixed.get("cell_data")

        if cell_offsets is None or cell_data is None:
            cd_tiled = None
            co_tiled = None
        else:
            B0 = int(cell_offsets.shape[0])
            K = tile_factor
            device = cell_offsets.device

            # Per-sample counts: [B0]. orig_offsets[i, n_types] - orig_offsets[i, 0]
            sample_counts = (cell_offsets[:, -1] - cell_offsets[:, 0]).to(
                device=device, dtype=cell_offsets.dtype,
            )
            # Cumulative starts after tiling: [B0]. K * cumsum_excl(sample_counts).
            cum = torch.cumsum(sample_counts, dim=0)  # [B0]
            sample_starts_tiled = torch.cat(
                [torch.zeros(1, dtype=cum.dtype, device=device), K * cum[:-1]],
            )  # [B0]

            # Per-sample slice + K-repeat to build tiled flat cell_data.
            # Done sample-by-sample to keep memory tight and the layout
            # exactly matching cell_offsets_tiled.
            sample_blocks = []
            for i in range(B0):
                s = int(cell_offsets[i, 0].item())
                e = int(cell_offsets[i, -1].item())
                if e > s:
                    block = cell_data[s:e]  # [count_i, F]
                    sample_blocks.append(block.repeat(K, *([1] * (block.dim() - 1))))
                # else: empty sample — skipped (count = 0 contributes nothing).
            cd_tiled = torch.cat(sample_blocks, dim=0) if sample_blocks else cell_data

            # Tiled cell_offsets:
            i_idx = torch.arange(B0, device=device).repeat_interleave(K)  # [B0*K]
            k_idx = torch.arange(K, device=device).repeat(B0)  # [B0*K]
            # within_sample[i, t] = orig_offsets[i, t] - orig_offsets[i, 0]
            within_sample = cell_offsets - cell_offsets[:, :1]  # [B0, n_types+1]
            within_sample_tiled = within_sample[i_idx]  # [B0*K, n_types+1]
            shift = (
                sample_starts_tiled[i_idx]
                + k_idx.to(sample_counts.dtype) * sample_counts[i_idx]
            )  # [B0*K]
            co_tiled = within_sample_tiled + shift.unsqueeze(1)

        for k, v in self._original_fixed.items():
            if v is None or not torch.is_tensor(v):
                tiled[k] = v
                continue
            if k.startswith("ccc_"):
                # Graph-level edge tensors — not batch-indexed.
                tiled[k] = v
                continue
            if k == "cell_data":
                tiled[k] = cd_tiled if cd_tiled is not None else v
                continue
            if k == "cell_offsets":
                tiled[k] = co_tiled if co_tiled is not None else v
                continue
            # Default: tile dim-0 by tile_factor.
            tiled[k] = v.repeat_interleave(tile_factor, dim=0)
        return tiled

    def forward(self, pseudobulk: torch.Tensor) -> torch.Tensor:
        B_in = int(pseudobulk.shape[0])
        if B_in == self._B0:
            return self.base(pseudobulk)
        if B_in % self._B0 != 0:
            raise ValueError(
                f"BatchTilingWrapper: pseudobulk batch {B_in} is not a "
                f"multiple of cached fixed batch {self._B0}; cannot tile."
            )
        tile_factor = B_in // self._B0
        # Temporarily swap in tiled fixed kwargs. ``_active_slot_per_row``, the
        # per-donor-row active region slot the base wrapper derived from
        # region_mask, is NOT part of _fixed_kwargs, so it needs its own tile/restore
        # here -- otherwise a tiled pseudobulk (B0*K rows) would be indexed against
        # an untiled B0-length slot vector and either shape-mismatch or silently
        # misroute rows K..2K-1 etc. into donor 0's slot. repeat_interleave matches
        # the same per-sample K-tile layout _tile_fixed uses for the other kwargs.
        saved = self.base._fixed_kwargs
        saved_slots = self.base._active_slot_per_row
        self.base._fixed_kwargs = self._tile_fixed(tile_factor)
        if saved_slots is not None:
            self.base._active_slot_per_row = saved_slots.repeat_interleave(tile_factor)
        try:
            out = self.base(pseudobulk)
        finally:
            self.base._fixed_kwargs = saved
            self.base._active_slot_per_row = saved_slots
        return out


def _gradient_shap_attribute(
    gshap: GradientShap, pseudobulk: torch.Tensor, *,
    baselines: torch.Tensor, n_samples: int, stdevs: float, sequential: bool,
) -> torch.Tensor:
    """GradientSHAP over ``n_samples`` draws, batched or one draw at a time.

    ``sequential=False`` is one ``attribute`` call at ``n_samples=K``. Captum expands the
    input to K replicas inside that call, so :meth:`_BatchTilingWrapper._tile_fixed` runs
    and the CCC edge tensors it passes through untiled address replica 0 alone
    (``src/data/collate.py:207`` offsets edge node indices per sample and
    ``HGTConvTensor`` indexes the flattened ``B*N`` space), leaving replicas 1..K-1 with
    zero contribution from every HGT convolution.

    ``sequential=True``, the DEFAULT, is K calls at ``n_samples=1``, averaged. At
    ``--attribution-batch-size 1`` the expanded batch is then ``B_in == self._B0``, so
    :meth:`_BatchTilingWrapper.forward` takes its bypass and the tiling is never reached.
    It also never materialises the K-replica expansion, which is the peak-VRAM driver of
    the whole run, at the cost of K separate forward/backward passes.
    SmoothGrad chunks its own noise through ``--sg-nt-batch-size``, which
    ``NoiseTunnel`` exposes directly. ``GradientShap.attribute`` builds its own
    ``NoiseTunnel`` and calls it with a hardcoded argument list that omits
    ``nt_samples_batch_size`` (``captum/attr/_core/gradient_shap.py:264-283``), so the
    knob exists one layer down and is unreachable from here.

    The two are the SAME Monte Carlo estimator over the SAME draw distribution, verified
    against captum 0.8.0 rather than assumed. ``nt_type="smoothgrad"`` sums over
    ``n_samples`` i.i.d. draws and divides by ``n_samples``
    (``noise_tunnel.py:212-276``), and each draw is independent in all three of its
    stochastic parts: the input noise (``torch.normal`` over the expanded batch,
    ``noise_tunnel.py:349-357``), the baseline index under
    ``draw_baseline_from_distrib=True`` (``np.random.choice`` per expanded row,
    ``captum/_utils/common.py:400-402``), and the interpolation coefficient
    (``np.random.uniform`` per expanded row, ``gradient_shap.py:370-371``). The two paths
    therefore differ only in the ORDER the process-wide streams are consumed in, which
    means they do NOT agree element by element on a given seed even though they estimate
    the same quantity.

    The baseline STACK is drawn once per batch and re-used across the K calls. It is the
    distribution GradientSHAP samples from, so redrawing it per iteration would change
    the estimator rather than the schedule.
    """
    if not sequential:
        return gshap.attribute(
            pseudobulk, baselines=baselines, n_samples=n_samples, stdevs=stdevs,
        )
    if n_samples < 1:
        raise ValueError(
            f"the sequential GradientSHAP path needs --gs-n-samples >= 1, "
            f"got {n_samples}."
        )
    total = gshap.attribute(
        pseudobulk, baselines=baselines, n_samples=1, stdevs=stdevs,
    )
    # Accumulated rather than collected: K draws of [B, C, G] float32 held at once are
    # 20 x 31 x 4785 x 4 B = 238 MB of device memory for a value that is only summed.
    for _ in range(n_samples - 1):
        total = total + gshap.attribute(
            pseudobulk, baselines=baselines, n_samples=1, stdevs=stdevs,
        )
    return total / n_samples


def _make_gradient_shap_baselines(
    pseudobulk: torch.Tensor, n_baselines: int, stdev_scale: float,
    rng: torch.Generator, anchor: torch.Tensor | None = None,
) -> torch.Tensor:
    """Stack of [anchor] + ``n_baselines`` gaussian baselines drawn AROUND the anchor.

    GradientSHAP samples baselines from this stack. ``anchor`` is the reference point the
    stack is centred on, matching whatever single-point reference IG is using so the three
    methods stay comparable: ``None`` keeps the historical true-zero anchor with gaussians
    around zero, and a donor-mean tensor recentres BOTH the anchor and the cloud on it.

    THE SPEC FIXES THIS AND IT IS NOT A FREE CHOICE. `2026-08-21-next-goal-spec.md` lines
    68-70: "takes a baseline DISTRIBUTION, currently a stack of `[zeros, 5 gaussian
    baselines]`. **Replace the zeros anchor with the donor-mean and keep 5 gaussians drawn
    around it.**" Recentring the cloud is what "around it" requires; leaving the gaussians at
    zero while moving only the anchor would make the stack straddle two different reference
    points and is NOT what was specified.

    The gaussian SCALE is deliberately unchanged, still ``pseudobulk.std() * stdev_scale``.
    The spec moves where the cloud sits, not how wide it is, and widening it here would be an
    unrequested second change riding along with the first.
    """
    zeros = (torch.zeros_like(pseudobulk[:1]) if anchor is None
             else anchor.to(pseudobulk.dtype).to(pseudobulk.device)[:1])  # [1, C, G]
    if n_baselines <= 0:
        return zeros
    # The gaussian baseline scale is a single global std over the input. That
    # is only well-defined per subject; with a multi-subject batch the std
    # mixes subjects and makes the baseline distribution batch-composition
    # dependent. Pin the single-subject regime (the canonical attribution
    # batch size) so the scale is per-subject by construction.
    if pseudobulk.shape[0] != 1:
        raise ValueError(
            "_make_gradient_shap_baselines assumes a single-subject batch "
            f"(got batch size {pseudobulk.shape[0]}); the global input std "
            "would otherwise mix subjects. Run with attribution_batch_size=1 "
            "or compute the baseline std per subject."
        )
    base_std = pseudobulk.std().item() * stdev_scale
    if base_std == 0.0:
        base_std = 1e-3
    rand = torch.randn(
        (n_baselines,) + tuple(pseudobulk.shape[1:]),
        generator=rng, device=pseudobulk.device, dtype=pseudobulk.dtype,
    ) * base_std
    # Drawn around the anchor. Guarded on `anchor is not None` rather than relying on
    # "+ zeros is a no-op": it is a no-op for every value this can hold, but skipping the
    # add entirely makes the historical arm bit-identical by construction instead of by
    # an argument about floating point, and the generator is consumed identically either way.
    if anchor is not None:
        rand = rand + zeros
    return torch.cat([zeros, rand], dim=0)  # [1 + n_baselines, C, G]


def _seaad_val_batches(
    args: argparse.Namespace, cfg, fold: int,
    cache: dict[str, SeaadRegionBatches] | None = None,
) -> list[dict]:
    """SEA-AD per-donor batches that replace ``dm.val_dataloader()`` on the seaad path.

    Sources the ROSMAP fold-train ``age_mean`` / ``age_std`` for faithful FiLM
    metadata z-scoring exactly as ``run_fullstack_transport`` does (its
    ``fold_age_stats`` -> ``compute_age_stats_from_training`` on
    ``splits["folds"][fold]["train"]``), reads the ROSMAP ``metadata.csv`` from the
    same ``cfg.data.metadata_path`` the shared model-load used, then returns ONE
    single-donor batch PER donor in the region roster.

    Per-donor (not one full-roster) batches: this script forces
    ``cfg.data.dataloader.batch_size = 1`` and ``_make_gradient_shap_baselines``
    asserts a single-subject batch (the input-stdev gaussian baseline scale is only
    well-defined per subject), so the seaad path must also yield one subject per
    batch. The roster is ``seaad_region_roster`` (== the sorted pseudobulk ``.pt``
    stems, the same donors ``build_seaad_region_batch`` batches when ``donors=None``);
    each donor's batch is built with ``donors=[donor]``, so the fold GS+SG loop below is
    unchanged.

    Returns the FULL region roster for THIS fold (all donors, one batch each);
    ``main`` collapses the resulting per-(fold, donor) rows to one per-donor mean,
    and derives the abs-first sensitivity arm from the same signed rows.

    ``cache`` is the fold loop's region cache (``main`` owns one per run, keyed by
    region), so the region's per-donor batches are built once and only their FiLM
    metadata is recomputed per fold; see :class:`SeaadRegionBatches`. With
    ``cache=None`` the region is rebuilt from disk for this fold. The ROSMAP ``splits``
    / ``metadata.csv`` are re-read on EVERY fold either way (a small JSON plus the same
    CSV the model-load already used) so the age stats are guaranteed identical to the
    loaded fold model's.
    """
    splits = load_splits(str(args.splits_path))
    train_ids = splits["folds"][int(fold)]["train"]
    metadata_csv = Path(cfg.data.metadata_path) / "metadata.csv"
    age_mean, age_std = compute_age_stats_from_training(metadata_csv, train_ids)

    region = str(args.region)
    batches = None if cache is None else cache.get(region)
    if batches is None:
        cohort = SeaadCohort.from_config(_SEAAD_COHORT_CONFIG, region=region)
        batches = SeaadRegionBatches.build(
            region, cohort,
            donor_chunks=[[donor] for donor in seaad_region_roster(cohort)],
            batch_builder=build_seaad_region_batch,
            age_mean=age_mean, age_std=age_std,
        )
        if cache is not None:
            cache[region] = batches
    return batches.for_fold(age_mean=age_mean, age_std=age_std)


def attribute_one_fold(
    args: argparse.Namespace, fold: int, device: torch.device, *,
    seaad_cache: dict[str, SeaadRegionBatches] | None = None,
    timing: RunTiming | None = None,
) -> dict:
    """Run GradientSHAP + SmoothGrad on the val loader of ``fold``.

    Returns
    -------
    dict with keys ``subject_ids``, ``gradientshap``, ``smoothgrad``,
    ``predictions_residual``, ``fold``.
    """
    if args.cohort == "seaad" and args.region is None:
        raise ValueError(
            "--region is required when --cohort=seaad (the SEA-AD region to "
            "attribute, e.g. DFC/MTG/MEC); got --region=None."
        )
    load_start = time.perf_counter()
    cfg = OmegaConf.merge(
        OmegaConf.load("configs/default.yaml"),
        OmegaConf.load(args.config),
    )
    OmegaConf.set_struct(cfg, False)
    cfg.model.head.type = "deterministic"
    cfg.data.fold = int(fold)
    if getattr(args, "metadata_path", None) is not None:
        cfg.data.metadata_path = str(args.metadata_path)
    if getattr(args, "precomputed_dir", None) is not None:
        cfg.data.precomputed_dir = str(args.precomputed_dir)
    # Force per-subject attribution batch. Noise tunneling replicates each subject by
    # its sample count, so the effective in-flight batch is val_batch * tile_factor and
    # the canonical batch_size=24 OOMs a 47 GB GPU. Single-subject batches keep peak
    # memory linear in tile_factor only. It is also a CONTRACT rather than a tuning
    # knob: _make_gradient_shap_baselines scales its gaussians by a single global input
    # std, which is only well-defined per subject.
    cfg.data.dataloader.batch_size = int(getattr(args, "attribution_batch_size", 1))

    # ONCE per fold, before the loop, exactly as the IG producer does it and through the SAME
    # function, so "the donor-mean" means one thing across all three methods.
    shuffle_baseline_mode = _require_shuffle_baseline_choice(args)
    ig_baseline = (None if getattr(args, "ig_baseline", "zeros") == "zeros"
                   else _fold_donor_mean_baseline(args, cfg, fold, device))

    fold_dir = Path(args.pred_root) / f"fold{fold}"
    ckpt_path = pick_max_r2_ckpt(fold_dir / "checkpoints")
    logger.info("fold %d: loading %s", fold, ckpt_path.name)

    # Captum requires fp32 for stable gradients (bf16 mantissa too short).
    model, dm, _ = load_fold_model_and_val_batches(
        cfg, ckpt_path, args.splits_path, fold, device,
        to_float=True, collect_val_batches=False,
    )
    # The attributed function is differentiated with respect to the INPUT alone, so no
    # parameter gradient is ever computed. But matmul and bmm decide what to SAVE for
    # backward at FORWARD time, from requires_grad on BOTH operands, so a trainable weight
    # keeps the other operand resident for a grad_weight that is then pruned. Freezing
    # drops those saves. It changes no arithmetic that executes, forward or backward, so
    # the attribution is bitwise unchanged.
    model.requires_grad_(False)
    load_seconds = time.perf_counter() - load_start
    attribute_start = time.perf_counter()

    base_wrapper = _ResDecCompositeWrapper(model).to(device)
    wrapper = _BatchTilingWrapper(base_wrapper).to(device)
    gshap = GradientShap(wrapper)
    smoothgrad = NoiseTunnel(IntegratedGradients(wrapper))

    # Per-fold deterministic generator for the gradient-SHAP baseline draws.
    rng = torch.Generator(device=device).manual_seed(int(args.baseline_seed) + fold)

    sids_all: list[str] = []
    gs_all: list[np.ndarray] = []
    sg_all: list[np.ndarray] = []
    preds_all: list[np.ndarray] = []

    if args.cohort == "seaad":
        # Only the batch SOURCE changes: each SEA-AD single-donor batch is
        # structurally identical to a ROSMAP val batch (which this script already
        # forces to batch_size=1), so the attributed function (f̂_1), the
        # GradientSHAP / SmoothGrad params, the baselines, the tiling wrapper, and
        # the loop below are all unchanged.
        # ROSMAP folds PARTITION the cohort (one out-of-fold attribution per donor),
        # but every ROSMAP-trained fold model attributes the FULL SEA-AD roster here,
        # so this function returns one row per (fold, donor). The across-fold collapse
        # to a per-donor mean is main()'s job (fold_ensemble.collapse_or_concat),
        # deliberately NOT done inside this seam: a fold's rows must stay separable
        # until every fold has been attributed, and the abs-first sensitivity arm
        # needs those same signed per-fold rows.
        val_loader = _seaad_val_batches(args, cfg, fold, cache=seaad_cache)
    else:
        val_loader = rosmap_val_loader(dm, args.input_shuffle)
    # STRUCTURAL FLOOR arm, applied AFTER the cohort's batch source is chosen and
    # BEFORE the per-batch loop: the shuffle must see the fold's whole roster, which
    # here spans the per-donor batches this script runs. On the observed arm this is a
    # pass-through. GradientSHAP and SmoothGrad are attributed inside the same loop,
    # so they necessarily share this one shuffled draw.
    val_loader = apply_input_shuffle(val_loader, args.input_shuffle, fold=fold)
    # D-5, as on the IG producer: on the matched reading the floor's reference is permuted
    # with the SAME order as its input, so the input term is pi(x - mean) rather than the
    # mismatched x_shuffled - mean_unshuffled. Built here because it needs the shuffled
    # roster's batch sizes. Batches are single-donor on this producer, so each element of
    # this list is one donor's own permuted reference.
    matched_baselines = None
    if shuffle_baseline_mode == "matched":
        val_loader = list(val_loader)
        matched_baselines = _matched_shuffle_baselines(val_loader, ig_baseline, fold=fold)
    # The fork spans the whole loop because the noise is drawn inside the attribute
    # calls; the loader iteration it also covers draws from no global stream of its own
    # (val is ``shuffle=False``, ``src/data/datamodule.py:485``, and CellSampler owns a
    # dedicated ``default_rng``, ``src/data/cell_sampling.py:67``). Inside it, each
    # (batch, method) pair is reseeded from its own counter-derived sub-seed, so a rerun
    # at identical settings draws the identical noise sequence and neither method's
    # sampling can move the other's output. Reproduction is UP TO the GPU
    # nondeterminism this script deliberately keeps, about 1e-9 per element, leaving the
    # per-cell-type Spearman at exactly 1.0; the module docstring carries the figures.
    with _forked_noise_rng(_noise_seed(args.baseline_seed, fold), device):
        for batch_index, batch in enumerate(
            tqdm(val_loader, desc=f"fold {fold} GS+SG", unit="batch"),
        ):
            sids = list(batch["subject_ids"])
            batch_d = move_batch_to_device(batch, device, cast_float=True)
            wrapper.set_fixed_inputs(batch_d)
            pseudobulk = batch_d["pseudobulk"]  # [B, C, G]

            # Drawn from the DEDICATED per-fold generator, so the baseline stack is
            # untouched by the process-wide reseeds below and by either method's
            # consumption of them.
            # The single-point reference this batch is attributed against. On the matched
            # floor arm it is THIS donor's own permuted donor-mean, which is why the list
            # is indexed rather than shared: batches here are single-donor and each carries
            # its own permutation.
            batch_anchor = (ig_baseline if matched_baselines is None
                            else matched_baselines[batch_index])
            baselines = _make_gradient_shap_baselines(
                pseudobulk,
                n_baselines=int(args.gs_n_baselines),
                stdev_scale=float(args.gs_stdevs),
                rng=rng,
                anchor=batch_anchor,
            )
            _seed_noise_streams(
                _method_noise_seed(
                    args.baseline_seed, fold, batch_index, "gradientshap",
                ),
                device,
            )
            gs_attr = _gradient_shap_attribute(
                gshap,
                pseudobulk,
                baselines=baselines,
                n_samples=int(args.gs_n_samples),
                stdevs=float(args.gs_stdevs),
                sequential=not bool(args.gs_batched_samples),
            )

            _seed_noise_streams(
                _method_noise_seed(
                    args.baseline_seed, fold, batch_index, "smoothgrad",
                ),
                device,
            )
            sg_attr = smoothgrad.attribute(
                pseudobulk,
                nt_type="smoothgrad",
                nt_samples=int(args.sg_n_samples),
                nt_samples_batch_size=int(args.sg_nt_batch_size) or None,
                stdevs=float(args.sg_stdevs),
                # IG kwargs forwarded via **kwargs. THE SPEC EXPECTED SMOOTHGRAD TO INHERIT
                # THE NEW BASELINE AUTOMATICALLY BECAUSE IT WRAPS IG, AND ASKED FOR THAT TO BE
                # CONFIRMED RATHER THAN ASSUMED. It does not: this explicit kwarg overrode the
                # wrapper's reference, so a "donor-mean" SmoothGrad arm would silently have
                # remained a zero-baseline arm. Passing it here is the fix.
                baselines=(torch.zeros_like(pseudobulk) if batch_anchor is None
                           else batch_anchor.to(pseudobulk.dtype).to(pseudobulk.device)),
                n_steps=int(args.n_steps),
                internal_batch_size=int(args.internal_batch_size),
            )

            with torch.no_grad():
                pred = wrapper(pseudobulk)

            sids_all.extend(sids)
            gs_all.append(gs_attr.detach().cpu().numpy())
            sg_all.append(sg_attr.detach().cpu().numpy())
            preds_all.append(pred.detach().cpu().numpy())

    if timing is not None:
        timing.record(
            fold, load_seconds=load_seconds,
            attribute_seconds=time.perf_counter() - attribute_start,
        )
    return {
        "subject_ids": np.array(sids_all, dtype=object),
        "gradientshap": np.concatenate(gs_all, axis=0).astype(np.float32),
        "smoothgrad": np.concatenate(sg_all, axis=0).astype(np.float32),
        "predictions_residual": np.concatenate(preds_all, axis=0).astype(np.float32),
        "fold": np.full(len(sids_all), fold, dtype=np.int32),
    }


def _spearman_rank_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman ρ between two flattened mean-|attribution| vectors."""
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    rho, _ = spearmanr(a.flatten(), b.flatten())
    return float(rho)


def _build_comparison(
    method_arrays: dict[str, np.ndarray],
    ct_names: list[str],
    gene_names: list[str],
    top_k: int,
) -> dict:
    """Per-method top-K + cross-method Spearman ρ matrix.

    ``method_arrays``: {method_name: [N, C, G] attribution array}.
    Comparison metric: mean |attribution| over the N axis → [C, G] flattened
    to a length-CG ranking vector. Spearman over those.
    """
    summaries: dict[str, dict] = {}
    flat_means: dict[str, np.ndarray] = {}
    for name, arr in method_arrays.items():
        # The name lists index the same axes as ``arr``, so a short one is a caller
        # wiring error. Raised rather than absorbed at each lookup, which would emit a
        # placeholder name into an otherwise complete and plausible top-K list.
        if len(ct_names) < arr.shape[1] or len(gene_names) < arr.shape[2]:
            raise ValueError(
                f"_build_comparison needs one name per axis entry; got {len(ct_names)} "
                f"cell-type name(s) and {len(gene_names)} gene name(s) for method "
                f"{name!r} of shape {tuple(arr.shape)}"
            )
        per_ct = np.abs(arr).mean(axis=0)  # [C, G]
        flat_means[name] = per_ct.flatten()
        # Top-K (ct, gene) pairs. kind="stable" so ties break by original
        # index (matches captum_composite_attribution.summarize convention).
        flat_idx = np.argsort(-per_ct.flatten(), kind="stable")[:top_k]
        top_pairs = []
        for k in flat_idx:
            c, g = divmod(int(k), per_ct.shape[1])
            top_pairs.append({
                "cell_type": ct_names[c],
                "gene": gene_names[g],
                "mean_abs_attribution": float(per_ct[c, g]),
            })
        summaries[name] = {
            "n_subjects": int(arr.shape[0]),
            "n_cell_types": int(arr.shape[1]),
            "n_genes": int(arr.shape[2]),
            "top_pairs": top_pairs,
        }

    # Pairwise Spearman over flattened C × G means.
    # Upper-triangular only (and diagonal) — full matrix is redundant since
    # ρ(a, b) == ρ(b, a). Consumer can mirror if symmetric access is needed.
    method_names = list(method_arrays.keys())
    rho_matrix: dict[str, dict[str, float]] = {m: {} for m in method_names}
    for i, mi in enumerate(method_names):
        rho_matrix[mi][mi] = 1.0
        for j in range(i + 1, len(method_names)):
            mj = method_names[j]
            rho_matrix[mi][mj] = _spearman_rank_corr(
                flat_means[mi], flat_means[mj],
            )
    return {
        "per_method_top_pairs": summaries,
        # Upper triangle (i<=j) only — mirror at the consumer if needed.
        "spearman_rho_over_celltype_x_gene_means": rho_matrix,
    }


def _required_ig_region(args: argparse.Namespace) -> str | None:
    """The region an IG summary must carry to be comparable with THIS run.

    ``--region`` is accepted unconditionally and documented as ignored on rosmap, and
    ``inputs.stamp_provenance`` normalises it to ``None`` off the seaad path, so the
    demanded value is normalised the same way. Otherwise a stray ``--region`` on a ROSMAP
    run would demand a region no ROSMAP summary carries.
    """
    return str(args.region) if args.cohort == "seaad" else None


def _refuse_mismatched_ig_arm(
    ig_npz_path: Path, *, require_fold_ensembled: bool, require_input_shuffle: str,
    require_region: str | None, require_ig_baseline: str = "zeros",
    require_model_arm: str = DEFAULT_PRED_ROOT,
    require_subject_ids: set[str] | None = None,
) -> bool:
    """Refuse an IG npz from another cohort, region, floor arm, REFERENCE POINT or TRAINED MODEL.

    Returns whether the file is present at all: a missing one is a skipped comparison
    axis rather than an error.

    ``require_fold_ensembled`` refuses a ROSMAP IG npz on a seaad run. The
    default ``--ig-npz-path`` points at the ROSMAP IG tree, and the caller's
    shape check compares only ``(C, G)``, which matches across cohorts, so the
    comparison would otherwise correlate SEA-AD GradientSHAP/SmoothGrad against
    ROSMAP IG and stamp ``ig_loaded: true``. A cross-cohort rho reported as a
    method-robustness rho is a wrong conclusion rather than a missing one, so
    this raises rather than skipping.

    ``require_input_shuffle`` is the same guard one axis over, and it is needed
    for the same reason: the ARM is not encoded in the npz at all, only in the
    sibling summary, and ``--ig-npz-path`` is NOT redirected by this run's
    ``_shuffle_<kind>`` derivation. So on a floor arm at the default path the
    file exists, the ``(C, G)`` check passes, and the reported rho is
    floor-GradientSHAP against OBSERVED IG, stamped ``ig_loaded: true``. The
    arm is read from the summary beside the npz, which is where the producers
    stamp it; a summary that is absent, or that carries no ``input_shuffle`` at all, is
    refused rather than assumed observed. An unstamped summary must stay refused: the
    guard is not to be softened to admit one, because an unstamped summary is exactly
    the case whose arm cannot be established.

    ``require_region`` is the third axis, and it fails the same way. Two SEA-AD regions
    produce npzs of identical ``(C, G)`` shape, both carry ``n_folds_ensembled``, and both
    carry the run's own ``input_shuffle``, so an MTG GradientSHAP correlated against a DFC
    IG passes every other check and is stamped ``ig_loaded: true``. The region lives only
    in the sibling summary, where ``inputs.stamp_provenance`` writes it, and it is ``None``
    on ROSMAP by that same function, so the ROSMAP path requires ``None`` rather than
    skipping: a summary carrying a region has no business in a ROSMAP comparison either.

    Run from PRE-FLIGHT, before the first checkpoint load, and again from
    :func:`_load_ig_attribution`. The comparison axis is only read after every fold has
    been attributed and written, so a mismatch caught solely at that point costs a whole
    multi-fold GPU run before it can be reported. Running it twice costs no array
    decompression (``NpzFile.files`` reads the archive directory, not the arrays, and
    the sibling summary is a small JSON) and is what keeps the guard attached to the
    load itself rather than to a caller that remembered to pre-flight.
    """
    if not ig_npz_path.exists():
        logger.warning("IG comparison file not found: %s — skipping IG axis.",
                       ig_npz_path)
        return False
    d = np.load(ig_npz_path, allow_pickle=True)
    if require_fold_ensembled and "n_folds_ensembled" not in d.files:
        raise ValueError(
            f"--cohort seaad but --ig-npz-path {ig_npz_path} carries no "
            "n_folds_ensembled key, so it is not a fold-ensembled SEA-AD IG "
            "artifact (the default path is the ROSMAP IG tree). Comparing "
            "across cohorts would report a cohort difference as a "
            "method-robustness rho. Point --ig-npz-path at this region's IG "
            "output, or pass --ig-npz-path '' to run the 2-way GS x SG "
            "comparison."
        )
    summary_path = ig_npz_path.parent / _IG_SUMMARY_FILENAME
    if not summary_path.is_file():
        raise FileNotFoundError(
            f"--ig-npz-path {ig_npz_path} has no {summary_path.name} beside it, so "
            "the structural-floor ARM it belongs to cannot be identified. The arm "
            "lives only in that summary; the npz schema is identical across arms."
        )
    ig_summary = json.loads(summary_path.read_text())
    ig_region = ig_summary.get("region")
    if ig_region != require_region:
        raise ValueError(
            f"--region {require_region!r} but --ig-npz-path {ig_npz_path} belongs to "
            f"region {ig_region!r} (from {summary_path}). The npz schema, its (C, G) "
            "shape and its fold-ensemble stamps are identical across regions, so "
            "comparing them would report a region difference as a method-robustness "
            "rho. Point --ig-npz-path at THIS region's IG output, or pass "
            "--ig-npz-path '' to run the 2-way GS x SG comparison."
        )
    # THE REFERENCE POINT IS AN ARM TOO, and until 2026-08-21 nothing checked it. A donor-mean run
    # pointed at a zero-baseline IG npz matches on cohort, region and shuffle and would sail past every
    # check below, reporting a BASELINE difference as a method-robustness rho. That is the same error
    # class the region and shuffle checks above exist to prevent. Absent means the artifact predates
    # the flag, and every such artifact used the hardwired zero reference, so absent reads as "zeros".
    run_baseline = str(require_ig_baseline or "zeros")
    ig_baseline_arm = str(ig_summary.get("ig_baseline") or "zeros")
    if ig_baseline_arm != run_baseline:
        raise ValueError(
            f"this run attributes against the {run_baseline!r} reference but --ig-npz-path "
            f"{ig_npz_path} was produced against {ig_baseline_arm!r} (from {summary_path}"
            + ("; the summary carries no ig_baseline key at all, which means it predates the flag "
               "and therefore used the zero reference" if "ig_baseline" not in ig_summary else "")
            + "). Attributions taken against different reference points are not comparable: the "
            "per-cell-type vectors agree at about +0.97 while the gene level differs completely, so "
            "the mismatch would surface as a plausible number rather than an error. Point "
            "--ig-npz-path at an IG output built with the SAME --ig-baseline, or pass "
            "--ig-npz-path '' to run the 2-way GS x SG comparison."
        )
    ig_shuffle = ig_summary.get("input_shuffle")
    if ig_shuffle != require_input_shuffle:
        raise ValueError(
            f"--input-shuffle {require_input_shuffle!r} but --ig-npz-path "
            f"{ig_npz_path} belongs to arm {ig_shuffle!r} (from {summary_path}; "
            "the COMMITTED v8 summaries predate the provenance seam and carry no "
            "input_shuffle at all, which reads as None here). The npz schema is "
            "identical across arms, so comparing them would report an arm "
            "difference as a method-robustness rho. Point --ig-npz-path at THIS "
            "arm's IG output, or pass --ig-npz-path '' to run the 2-way GS x SG "
            "comparison."
        )
    # THE TRAINED MODEL IS AN ARM TOO, and it is the axis the default path gets wrong. This
    # producer's --ig-npz-path defaults to the level arm's tree, so a run on a model trained
    # against a different target passes every check above: same (C, G), same cohort, same region,
    # same shuffle, same reference point. Absent means the default arm, which is what every
    # artifact written before this stamp existed came off.
    ig_arm = str(ig_summary.get("model_arm") or DEFAULT_PRED_ROOT)
    if ig_arm != str(require_model_arm):
        raise ValueError(
            f"this run attributes the model under {require_model_arm!r} but --ig-npz-path "
            f"{ig_npz_path} came off {ig_arm!r} (from {summary_path}"
            + ("; the summary carries no model_arm key, which means it came off the default arm"
               if "model_arm" not in ig_summary else "")
            + "). Two models trained on different targets produce npzs of identical shape and "
            "identical stamps, so the comparison would report a TARGET difference as a "
            "method-robustness rho. Point --ig-npz-path at this arm's IG output, or pass "
            "--ig-npz-path '' to run the 2-way GS x SG comparison."
        )
    if require_subject_ids is not None:
        # The roster is carried by every artifact ever written, stamp or no stamp, so it is what
        # catches an arm mismatch on a file that predates the seam. It is checked at LOAD time
        # rather than at pre-flight, because only then is the run's own attributed roster known;
        # reading it from the splits file instead would make a pre-flight depend on a file the
        # run has not needed yet.
        ig_subjects = {str(s) for s in d["subject_ids"]} if "subject_ids" in d.files else None
        if ig_subjects is not None and ig_subjects != require_subject_ids:
            only_ig = sorted(ig_subjects - require_subject_ids)[:3]
            only_run = sorted(require_subject_ids - ig_subjects)[:3]
            raise ValueError(
                f"--ig-npz-path {ig_npz_path} was attributed over {len(ig_subjects)} donors and "
                f"this run covers {len(require_subject_ids)}, e.g. {only_ig} only in the IG file "
                f"and {only_run} only in this run. A different donor roster is a different arm, "
                "and the mean-|attr| vectors it produces are comparable in shape while answering "
                "a different question. Point --ig-npz-path at this arm's IG output, or pass "
                "--ig-npz-path '' to run the 2-way GS x SG comparison."
            )
    return True


def _load_ig_attribution(
    ig_npz_path: Path, *, require_fold_ensembled: bool, require_input_shuffle: str,
    require_region: str | None, require_ig_baseline: str = "zeros",
    require_model_arm: str = DEFAULT_PRED_ROOT,
    require_subject_ids: set[str] | None = None,
) -> np.ndarray | None:
    """IG attributions for the cross-method Spearman comparison, or ``None``.

    ``None`` means the file is missing and the IG axis is skipped. Cohort, region and
    floor-arm identity are :func:`_refuse_mismatched_ig_arm`.
    """
    if not _refuse_mismatched_ig_arm(
        ig_npz_path, require_ig_baseline=require_ig_baseline,
        require_fold_ensembled=require_fold_ensembled,
        require_input_shuffle=require_input_shuffle,
        require_region=require_region,
        require_model_arm=require_model_arm,
        require_subject_ids=require_subject_ids,
    ):
        return None
    return np.load(ig_npz_path, allow_pickle=True)["attributions"]


def main(args: argparse.Namespace) -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    out_dir = shuffle_arm_out_dir(Path(args.out_dir), args.input_shuffle)
    # Both guards run on the RESOLVED arm directory, and BEFORE mkdir: an arm derived
    # from a committed --out-dir is a sibling of the committed artifacts, so a check on
    # the un-derived path would miss it, and a directory created before the refusal
    # would leave a stray empty arm dir behind on every refused run.
    refuse_canonical_interpretability_write(
        out_dir, allow_canonical_overwrite=args.allow_canonical_overwrite,
    )
    refuse_existing_outputs(
        out_dir, GS_OUTPUT_FILENAMES, allow_overwrite=args.allow_overwrite,
    )
    # The IG comparison axis is only read once every fold has been attributed, so its
    # cohort and floor-arm identity is established HERE instead, before the first
    # checkpoint load. Everything it needs is on disk already, so a mismatch costs a
    # startup rather than a whole multi-fold run.
    if args.ig_npz_path:
        _refuse_mismatched_ig_arm(
            Path(args.ig_npz_path),
            require_fold_ensembled=args.cohort == "seaad",
            require_input_shuffle=args.input_shuffle,
            require_region=_required_ig_region(args),
            require_ig_baseline=getattr(args, "ig_baseline", "zeros"),
            require_model_arm=str(args.pred_root),
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s (input_shuffle=%s)", device, args.input_shuffle)

    # Smoke mode: one fold, abort if wall too long.
    folds = [0] if args.smoke else list(range(N_FOLDS))
    logger.info("Running folds: %s (smoke=%s)", folds, args.smoke)

    t0 = time.time()
    # One region batch cache and one timer for the WHOLE fold loop: the region is
    # fold-invariant apart from its FiLM metadata (SeaadRegionBatches), and the
    # load-versus-attribute split is a per-run measurement (RunTiming). Both are
    # defined in the IG producer and imported, so the two cannot drift.
    seaad_cache: dict[str, SeaadRegionBatches] = {}
    timing = RunTiming()

    def _after_fold(fold: int, fold_dict: dict, resumed: bool) -> bool:
        elapsed_min = (time.time() - t0) / 60.0
        logger.info("fold %d %s — %s GS / %s SG / elapsed %.2f min",
                    fold, "resumed" if resumed else "done",
                    fold_dict["gradientshap"].shape, fold_dict["smoothgrad"].shape,
                    elapsed_min)
        if args.smoke and elapsed_min > float(args.smoke_max_min):
            logger.error(
                "SMOKE ABORT: elapsed %.1f min > --smoke-max-min %.1f. "
                "Likely cause: too-large n_samples or n_steps for a smoke run; "
                "try --gs-n-samples 2 --sg-n-samples 2 --n-steps 8.",
                elapsed_min, float(args.smoke_max_min),
            )
            return False
        return True

    # Each fold reaches disk as it finishes, and a re-invocation with the same
    # arguments serves the finished ones back instead of recomputing them. Only
    # reachable when the completed-output guards above did not fire, so resume
    # never touches a finished result. A phase-B invocation runs 0.95 to 3.4 h, so
    # this is the difference between losing the fold in flight and losing them all.
    run = run_folds_with_resume(
        out_dir, folds,
        stamp=fold_spill_stamp("gradient_shap_smoothgrad", vars(args),
                               device_type=device.type, git_sha=git_sha(_WORKTREE_ROOT)),
        compute=lambda fold: attribute_one_fold(
            args, fold, device, seaad_cache=seaad_cache, timing=timing,
        ),
        after_fold=_after_fold,
    )
    if not run.completed:
        return 2
    per_fold = run.per_fold
    resumed_folds = run.resumed
    # The tuple holds a SECOND reference to the full per-(fold, donor) stack, so
    # the ``del per_fold`` below would free nothing while it is alive.
    del run
    timing.log_totals()

    ensemble = args.cohort == "seaad"
    context = f"cohort={args.cohort} region={args.region} out_dir={out_dir}"
    rows = collapse_or_concat(
        per_fold, folds, ("gradientshap", "smoothgrad", "predictions_residual"),
        ensemble=ensemble, context=context,
    )
    sids = rows.arrays["subject_ids"]
    gs = rows.arrays["gradientshap"]
    sg = rows.arrays["smoothgrad"]
    preds = rows.arrays["predictions_residual"]
    fold_arr = rows.arrays["fold"]

    smoke = bool(args.smoke)
    absfirst: dict[str, np.ndarray] = {}
    if ensemble:
        logger.info("Ensembled folds %s -> %d donor(s)",
                    [int(f) for f in rows.require_stamps()[1]], len(sids))
        # The SIGNED per-fold rows of BOTH methods, to disk, seaad only: ROSMAP's
        # folds partition the cohort, so each donor has exactly one row there and
        # no cross-fold stack exists to keep. Written FIRST, before the
        # sensitivity arm allocates on top of the stack, and stamped through the
        # same helpers as the summaries so a stamp cannot reach one artifact and
        # not the other. Its estimand names the pre-collapse rows rather than
        # either collapse.
        per_fold_provenance: dict = {}
        stamp_provenance(per_fold_provenance, cohort=args.cohort,
                         region=args.region, smoke=smoke,
                         estimand=PER_FOLD_ESTIMAND,
                         **shuffle_stamps(args.input_shuffle))
        stamp_shuffle_baseline(per_fold_provenance, args)
        stamp_ig_baseline(per_fold_provenance, args)
        per_fold_provenance.update(sampling_arm_stamps(args))
        per_fold_provenance["timing"] = timing.summary_block()
        stamp_resumed_folds(per_fold_provenance, resumed_folds)
        stamp_fold_ensemble(per_fold_provenance, rows)
        per_fold_path = out_dir / PER_FOLD_ATTRIBUTIONS_FILENAME
        save_per_fold_stack(per_fold_path, per_fold,
                            provenance=per_fold_provenance)
        logger.info("Wrote %s", per_fold_path)

        # SENSITIVITY arm: summarize() takes |.| AFTER the collapse, so the
        # primary per-cell-type score is |mean_f attr| while a single-fold ROSMAP
        # row gives |attr|. Where folds disagree in sign the collapsed magnitude
        # shrinks, cell-type-dependently, and Spearman is not invariant to that.
        # It is computed here rather than from the sidecar because the stack is
        # already resident, so reading it back would be a second full-size copy.
        absfirst = average_rows_over_folds(
            per_fold, ("gradientshap", "smoothgrad"), expected_n_folds=len(folds),
            context=context, per_fold_transform=np.abs,
        )
    # per_fold pins the full per-(fold, donor) stack for BOTH methods, and
    # everything below (two summaries, the config reload, the Spearman matrix)
    # allocates on top of it.
    del per_fold

    n_subj, n_ct, n_genes = gs.shape
    logger.info(
        "Total: %d subjects × %d cell types × %d genes  "
        "(%.1f MB GS, %.1f MB SG)",
        n_subj, n_ct, n_genes, gs.nbytes / 1e6, sg.nbytes / 1e6,
    )

    gs_npz = out_dir / "gradientshap_attributions.npz"
    sg_npz = out_dir / "smoothgrad_attributions.npz"

    def _write_attributions(path: Path, attributions: np.ndarray) -> None:
        """Write one method's npz, adding the ensemble stamps only when collapsed."""
        if rows.n_folds_ensembled is None:
            np.savez(path, subject_ids=sids, attributions=attributions,
                     predictions_residual=preds, fold=fold_arr)
        else:
            n_folds_arr, fold_ids_arr = rows.require_stamps()
            np.savez(path, subject_ids=sids, attributions=attributions,
                     predictions_residual=preds, fold=fold_arr,
                     n_folds_ensembled=n_folds_arr, folds_ensembled=fold_ids_arr)

    _write_attributions(gs_npz, gs)
    _write_attributions(sg_npz, sg)
    logger.info("Wrote %s", gs_npz)
    logger.info("Wrote %s", sg_npz)

    # Cell-type + gene names for summaries.
    ct_names = pad_cell_type_names(CELL_TYPE_ORDER, n_ct)

    cfg = OmegaConf.merge(
        OmegaConf.load("configs/default.yaml"),
        OmegaConf.load(args.config),
    )
    # Apply the --precomputed-dir override before resolving gene names, matching
    # captum_composite_attribution.main. Without this, the sanitized
    # configs/default.yaml placeholder path is used and the summary falls back
    # to gene_<i> placeholders even though a real sidecar exists.
    if getattr(args, "precomputed_dir", None) is not None:
        OmegaConf.set_struct(cfg, False)
        cfg.data.precomputed_dir = str(args.precomputed_dir)
    gene_names, used_real_gene_names = _load_gene_names(
        Path(cfg.data.precomputed_dir), n_genes
    )

    # Per-method summaries reuse the same logic as captum_composite_attribution.
    # Pass the live in-memory gs/sg arrays via attr= so summarize skips the
    # redundant re-read of the just-written .npz.
    gs_summary = summarize(gs_npz, ct_names, gene_names, top_k=int(args.top_k), attr=gs)
    sg_summary = summarize(sg_npz, ct_names, gene_names, top_k=int(args.top_k), attr=sg)
    # Stamp gene-name provenance so consumers can detect placeholder use.
    gs_summary["_no_gene_names"] = not used_real_gene_names
    sg_summary["_no_gene_names"] = not used_real_gene_names
    # Stamp the fold ensemble so a consumer can tell a collapsed per-donor row
    # from a raw per-(fold, donor) one without inspecting the fold sentinel.
    for summary in (gs_summary, sg_summary):
        # Run provenance goes on BOTH cohorts: a consumer must be able to
        # identify the arm without first knowing the cohort.
        stamp_provenance(summary, cohort=args.cohort, region=args.region,
                         smoke=smoke, estimand=PRIMARY_ESTIMAND,
                         **shuffle_stamps(args.input_shuffle))
        stamp_shuffle_baseline(summary, args)
        stamp_ig_baseline(summary, args)
        # WHICH sampling path produced these numbers. Both arms of every knob here stay
        # runnable and they disagree, so without this the artifact cannot be placed.
        summary.update(sampling_arm_stamps(args))
        # Cost, on BOTH cohorts (see RunTiming): the Task-3 gate reads the load
        # share off the artifact rather than off 99 scattered logs. One run writes
        # both methods, so both summaries carry the same run's split.
        summary["timing"] = timing.summary_block()
        # Which folds came off a spill rather than being run here, so the timing
        # block above is read as covering this invocation and not the artifact.
        stamp_resumed_folds(summary, resumed_folds)
        # The fold-ensemble stamps are SEA-AD ONLY, deliberately. The presence
        # of ``fold_ensembled`` is the content-derived cohort discriminator
        # downstream, so tidying these into both branches would kill that guard.
        if rows.n_folds_ensembled is not None:
            stamp_fold_ensemble(summary, rows)
    (out_dir / "gradientshap_attribution_summary.json").write_text(
        json.dumps(gs_summary, indent=2),
    )
    (out_dir / "smoothgrad_attribution_summary.json").write_text(
        json.dumps(sg_summary, indent=2),
    )

    # SENSITIVITY summaries: same summarize() over the abs-first arrays.
    for method, npz_path in (("gradientshap", gs_npz), ("smoothgrad", sg_npz)):
        if method not in absfirst:
            continue
        summary = summarize(npz_path, ct_names, gene_names,
                            top_k=int(args.top_k), attr=absfirst[method])
        summary["_no_gene_names"] = not used_real_gene_names
        stamp_provenance(summary, cohort=args.cohort, region=args.region,
                         smoke=smoke, estimand=ABSFIRST_ESTIMAND,
                         **shuffle_stamps(args.input_shuffle))
        stamp_shuffle_baseline(summary, args)
        stamp_ig_baseline(summary, args)
        summary.update(sampling_arm_stamps(args))
        summary["timing"] = timing.summary_block()
        stamp_resumed_folds(summary, resumed_folds)
        stamp_fold_ensemble(summary, rows)
        absfirst_path = out_dir / f"{method}_attribution_summary_absfirst.json"
        absfirst_path.write_text(json.dumps(summary, indent=2))
        logger.info("Wrote %s", absfirst_path)

    # Cross-method comparison — load IG if available so we get a 3-method
    # rho matrix instead of just GradientSHAP × SmoothGrad.
    method_arrays: dict[str, np.ndarray] = {
        "gradientshap": gs,
        "smoothgrad": sg,
    }
    ig_loaded = False
    ig_skip_reason: str | None = None
    if args.ig_npz_path:
        ig_arr = _load_ig_attribution(
            Path(args.ig_npz_path), require_fold_ensembled=ensemble,
            require_input_shuffle=args.input_shuffle,
            require_region=_required_ig_region(args),
            require_ig_baseline=getattr(args, "ig_baseline", "zeros"),
            require_model_arm=str(args.pred_root),
            require_subject_ids={str(x) for x in sids},
        )
        if ig_arr is None:
            ig_skip_reason = f"file_missing: {args.ig_npz_path}"
        else:
            # Spearman is computed on the [C, G] mean-|attr| vector, so a different N is
            # arithmetically fine; the loader refuses one anyway, because in practice a
            # different roster means a different arm.
            if ig_arr.shape[1:] == gs.shape[1:]:
                method_arrays["integrated_gradients"] = ig_arr
                ig_loaded = True
            else:
                ig_skip_reason = (
                    f"shape_mismatch: IG (C,G)={ig_arr.shape[1:]} vs "
                    f"GS (C,G)={gs.shape[1:]}"
                )
                logger.warning(
                    "IG (C, G)=%s != GS (C, G)=%s — skipping IG axis.",
                    ig_arr.shape[1:], gs.shape[1:],
                )
    else:
        ig_skip_reason = "no_ig_npz_path_passed"

    comparison = _build_comparison(method_arrays, ct_names, gene_names,
                                   top_k=int(args.top_k))
    # Stamp ig_loaded explicitly so a consumer notices when the comparison
    # is 2-way (GS × SG only) rather than the canonical 3-way (with IG).
    comparison["ig_loaded"] = bool(ig_loaded)
    comparison["ig_skip_reason"] = ig_skip_reason
    # Which cohort/region these rho values describe, and whether the rows behind
    # them are per-donor means or per-(fold, donor). Without this the JSON is
    # indistinguishable across the 11 region roots.
    comparison["cohort"] = args.cohort
    comparison["region"] = args.region
    comparison["fold_ensembled"] = rows.n_folds_ensembled is not None
    # And which structural-floor ARM. Without it the three arms' rho matrices are
    # indistinguishable by content, and the IG axis in particular is only meaningful
    # once it is known to have come from the same arm (see _load_ig_attribution).
    comparison["input_shuffle"] = args.input_shuffle
    # And which SAMPLING path, for the same reason: the rho matrix is a comparison
    # BETWEEN methods, so it moves when either method's sampling path does.
    comparison.update(sampling_arm_stamps(args))
    # GradientSHAP draws an input-stdev gaussian baseline distribution while
    # IG and SmoothGrad both use a fixed zero baseline. A low GS-vs-IG (or
    # GS-vs-SG) Spearman can therefore reflect this baseline difference rather
    # than method instability; the SG-vs-IG comparison shares the zero baseline.
    comparison["baseline_note"] = (
        "GradientSHAP uses an input-stdev gaussian baseline distribution; "
        "IntegratedGradients and SmoothGrad use a fixed zero baseline. "
        "GS-vs-IG and GS-vs-SG rho conflate method and baseline choice; "
        "SG-vs-IG shares the zero baseline."
    )

    def _provenance_arg_serializer(v: object) -> object:
        """Best-effort JSON-safe serializer for argparse Namespace values.

        Path → str; primitives pass through; other types fall back to
        ``str(v)`` so the JSON write always succeeds.
        """
        if isinstance(v, Path):
            return str(v)
        if isinstance(v, (str, int, float, bool, type(None))):
            return v
        return str(v)

    comparison["provenance"] = {
        "git_sha": git_sha(_WORKTREE_ROOT),
        "captum_version": captum.__version__,
        "args": {k: _provenance_arg_serializer(v) for k, v in vars(args).items()},
        "folds_run": folds,
        "wall_time_minutes": round((time.time() - t0) / 60.0, 3),
    }
    cmp_path = out_dir / "attribution_methods_comparison.json"
    cmp_path.write_text(json.dumps(comparison, indent=2))
    logger.info("Wrote %s", cmp_path)

    print()
    print("=== GradientSHAP top-5 (cell_type, gene) ===")
    for i, p in enumerate(gs_summary["top_cell_type_gene_pairs"][:5], 1):
        print(f"  {i}. {p['cell_type']:<40s}  {p['gene']:<20s}  "
              f"{p['mean_abs_attribution']:.6f}")
    print()
    print("=== SmoothGrad top-5 (cell_type, gene) ===")
    for i, p in enumerate(sg_summary["top_cell_type_gene_pairs"][:5], 1):
        print(f"  {i}. {p['cell_type']:<40s}  {p['gene']:<20s}  "
              f"{p['mean_abs_attribution']:.6f}")
    print()
    print("=== Spearman ρ (over [C, G] mean-|attr| vector) ===")
    # rho_matrix is now upper-triangular (i<=j); skip mi == mj (always 1.0).
    for mi, row in comparison["spearman_rho_over_celltype_x_gene_means"].items():
        for mj, rho in row.items():
            if mi != mj:
                print(f"  {mi:<22s} vs {mj:<22s}  ρ={rho:.4f}")

    return 0


def _nonnegative_int(value: str) -> int:
    """argparse type for a count whose only sub-zero meaning would be an accident.

    A negative ``--sg-nt-batch-size`` survives ``min(nt_samples, n)`` and reaches
    ``nt_samples // n``, where it yields a negative partition count, an empty
    accumulation loop and a failure inside captum that names neither the flag nor the
    value. Refused at the parser instead.
    """
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {parsed}")
    return parsed


def _positive_int(value: str) -> int:
    """argparse type for a count that is meaningless at zero or below."""
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {parsed}")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Captum GradientSHAP + SmoothGrad robustness companion.",
    )
    # Same canonical flags as captum_composite_attribution.py:
    p.add_argument("--config", default="configs/resdec_mhe/canonical.yaml")
    p.add_argument("--pred-root", default="outputs/canonical/p5_canonical_seed42")
    p.add_argument("--splits-path", default="outputs/splits.json")
    p.add_argument("--out-dir",
                   default="outputs/canonical/interpretability/captum_robustness")
    p.add_argument("--n-steps", type=int, default=50,
                   help="IG interpolation steps (used by SmoothGrad's wrapped IG).")
    p.add_argument(
        "--internal-batch-size", type=_positive_int, default=1,
        help="Captum runs min(max(1, this // n_examples), --n-steps) interpolation "
             "steps per forward (captum/attr/_utils/batching.py:58,78), so it stacks "
             "two or more steps into one forward once it reaches 2 * n_examples. A "
             "stacked forward is a tiled batch, and two things go wrong in it. The "
             "BINDING one: the head attends over the BATCH axis (NPTStage reshapes the "
             "batch into the attention sequence), and one head call covers the whole "
             "expansion, so each interpolation step's output depends on the other steps "
             "stacked with it and the attributed function is no longer the single-donor "
             "f_hat_1. The second: the CCC edge tensors _BatchTilingWrapper passes "
             "through UNTILED address step 0 alone, leaving every other step with zero "
             "contribution from each HGT convolution. Only the second is repairable "
             "without changing the attributed function, so a value above 1 stays "
             "unavailable at this estimand. The default 1 never stacks, so together "
             "with --sg-nt-batch-size 1 it reaches the bypass. It reaches SmoothGrad "
             "only; GradientSHAP does not run an interpolation path.")
    p.add_argument("--top-k", type=int, default=50)

    # GradientSHAP knobs:
    p.add_argument("--gs-n-samples", type=int, default=20,
                   help="GradientSHAP n_samples (gaussian draws around input).")
    p.add_argument("--gs-n-baselines", type=int, default=5,
                   help="Number of random gaussian baselines (in addition to zero).")
    p.add_argument("--gs-stdevs", type=float, default=0.1,
                   help="GradientSHAP stdev scale (relative to input stdev).")
    p.add_argument(
        "--gs-batched-samples", action="store_true",
        help="Draw the GradientSHAP noise samples in ONE call at n_samples=K instead of "
             "the default --gs-n-samples calls at n_samples=1. Same Monte Carlo "
             "estimator over the same draw distribution, differing only in the order "
             "the RNG streams are consumed in. The batched call expands the input past "
             "the cached batch size, and two things go wrong in that expansion. The "
             "BINDING one: the head attends over the BATCH axis and one head call covers "
             "the whole expansion, so each replica's output depends on the other replicas "
             "and the attributed function is no longer the single-donor f_hat_1. The "
             "second: the CCC edge tensors _BatchTilingWrapper passes through UNTILED "
             "address replica 0 alone, leaving replicas 1..K-1 with zero contribution "
             "from every HGT convolution. The default sequential path keeps the expanded "
             "batch at the cached size, takes the bypass, and reaches neither. It also "
             "holds K-fold less of the expansion in memory, which is the peak-VRAM driver "
             "of the whole run. This flag keeps the batched path runnable and "
             "reproducible; it is not the recommended arm.",
    )

    # SmoothGrad (NoiseTunnel + IG) knobs:
    p.add_argument("--sg-n-samples", type=int, default=10,
                   help="SmoothGrad nt_samples (noisy input copies).")
    p.add_argument("--sg-stdevs", type=float, default=0.1,
                   help="SmoothGrad input-noise stdev.")
    p.add_argument(
        "--sg-nt-batch-size", type=_nonnegative_int, default=1,
        help="How many of the --sg-n-samples noisy copies NoiseTunnel attributes per "
             "call. The default 1 puts each noisy copy in its own call, so no two "
             "copies share a Captum-expanded batch and none of them is left addressing "
             "another replica's CCC edges, and none of them co-batched with another copy "
             "through the batch-axis attention in the head. 0 is the sentinel for "
             "captum's nt_samples_batch_size=None, which attributes every copy in ONE "
             "expanded batch; under it each copy's output depends on the other copies "
             "(the binding constraint, see --internal-batch-size) and the untiled edge "
             "tensors address copy 0 alone. The sentinel is "
             "kept so that arm stays runnable and reproducible, and is not the "
             "recommended value. Chunking the noise does NOT on its own reach "
             "_BatchTilingWrapper's bypass: Captum then stacks "
             "min(max(1, --internal-batch-size // n_examples), --n-steps) interpolation "
             "steps into the forward instead (captum/attr/_utils/batching.py:58,78), so "
             "the bypass needs --internal-batch-size 1 as well, which is its default.",
    )

    # Cross-method comparison:
    p.add_argument(
        "--ig-npz-path",
        default="outputs/canonical/interpretability/captum_ig/composite_attributions.npz",
        help=("Path to existing IG composite_attributions.npz for 3-way "
              "Spearman comparison. Pass empty string to skip."),
    )
    p.add_argument("--baseline-seed", type=int, default=42,
                   help="Seed for the GradientSHAP baseline gaussian draws AND, through "
                        "a distinct per-fold derivation, for the process-wide generators "
                        "Captum draws its sampling noise from. It therefore governs "
                        "SmoothGrad too, which never touches the baseline generator. The "
                        "name is narrower than the role and is kept because it is "
                        "stamped into the provenance block of committed artifacts.")

    # Smoke-test mode:
    p.add_argument("--smoke", action="store_true",
                   help="Run only fold 0; abort if wall > --smoke-max-min.")
    p.add_argument("--smoke-max-min", type=float, default=10.0,
                   help="Smoke-test wall-time cap (minutes).")
    p.add_argument("--metadata-path", type=Path, default=None,
                   help="Override cfg.data.metadata_path (variant pipelines).")
    p.add_argument("--precomputed-dir", type=Path, default=None,
                   help="Override cfg.data.precomputed_dir.")
    p.add_argument("--attribution-batch-size", type=int, default=1,
                   help="Val DataLoader batch size during attribution. Default 1 to "
                        "keep peak memory linear in the noise-tunnel tile factor only, "
                        "and because the GradientSHAP baseline std is only "
                        "well-defined per subject. The sequential GradientSHAP path "
                        "needs it at 1 to take the tiling bypass.")
    p.add_argument(
        "--cohort", choices=["rosmap", "seaad"], default="rosmap",
        help="Cohort to attribute. 'rosmap' (default) is the ROSMAP val "
             "path, with its source path and artifact schema unchanged. 'seaad' "
             "attributes SEA-AD region batches from "
             "build_seaad_region_batch instead of dm.val_dataloader() (requires "
             "--region), one single-donor batch per donor to keep the batch_size=1 "
             "single-subject baseline contract; the attributed function and methods "
             "are identical. NOTE: on seaad every fold attributes the full roster, so "
             "the per-fold rows are collapsed to ONE per-donor mean row, sorted by "
             "donor id, with fold=-1 and an added n_folds_ensembled scalar.",
    )
    p.add_argument(
        "--region", default=None,
        help="SEA-AD region to attribute (e.g. DFC/MTG/MEC). Required when "
             "--cohort=seaad; ignored for --cohort=rosmap.",
    )
    p.add_argument(
        "--input-shuffle", choices=[INPUT_SHUFFLE_NONE, *SHUFFLE_KINDS],
        default=INPUT_SHUFFLE_NONE,
        help="Structural-floor arm. 'none' (default) is the observed arm and writes "
             "to --out-dir unchanged. A shuffle kind recomputes BOTH attributions on "
             "an input whose biological structure is destroyed but whose stated "
             "marginal is preserved ('gene_axis' permutes the gene axis within each "
             "(donor, cell type) row; 'marginal_matched' redraws every (cell type, "
             "gene) feature at its own mean and variance), seeded with the FOLD "
             "INDEX, and writes to the sibling <out-dir>_shuffle_<kind>.",
    )
    p.add_argument(
        "--ig-baseline", choices=["zeros", "donor_mean"], default="zeros",
        help="The single-point reference BOTH methods are attributed against. 'zeros' "
             "(default) preserves every artifact on record. 'donor_mean' uses the fold's "
             "TRAINING donors' mean pseudobulk, so attribution measures deviation from a "
             "typical brain rather than from silence; with a zero baseline and non-negative "
             "expression the input term IS the expression, which is why attribution magnitude "
             "ranks by abundance at rho about +0.94. Computed by the SAME function the IG "
             "producer uses, so the three methods share one definition of the reference. For "
             "GradientSHAP it replaces the zeros ANCHOR and the gaussians are drawn around it; "
             "for SmoothGrad it replaces the baselines kwarg forwarded into IG, which does NOT "
             "inherit it automatically despite wrapping IG.",
    )
    p.add_argument(
        "--seaad-baseline-source", choices=["rosmap", "own"], default=None,
        help="REQUIRED with --cohort seaad and --ig-baseline donor_mean. 'rosmap' applies "
             "ROSMAP's donor-mean to SEA-AD (Option B, consistent with how FiLM age stats "
             "already cross cohorts); 'own' would use each cohort's own donor-mean (Option A) "
             "and is not implemented. No default, because this code reads the ROSMAP splits and "
             "precomputed tree on both cohort paths, so leaving it unset would apply ROSMAP's "
             "reference to SEA-AD by inheritance rather than by choice.",
    )
    p.add_argument(
        "--shuffle-baseline", choices=["matched", "fixed"], default=None,
        help="REQUIRED when --input-shuffle is a shuffle kind AND --ig-baseline is "
             "donor_mean. 'matched' permutes each donor's reference with the SAME gene_axis "
             "order as its input, so the floor's input term is pi(x - mean); 'fixed' keeps one "
             "shared unshuffled reference, MEASURED to let gene identity back in through the "
             "reference. Irrelevant under a zero baseline, where the two readings coincide.",
    )
    p.add_argument(
        "--allow-overwrite", action="store_true",
        help="Permit writing into a resolved out-dir that already holds either "
             "method's npz or summary. Off by default: a retry writes to a NEW "
             "suffixed directory, so a rerun cannot silently replace an artifact a "
             "consumer has already read.",
    )
    p.add_argument(
        "--allow-canonical-overwrite", action="store_true",
        help="Permit writing into a DIRECT CHILD of "
             "outputs/canonical/interpretability/, the committed v8 attribution tree "
             "read by run_fidelity_anchor (the G1 gate), the supplementary-table "
             "builders and the consensus figure. Off by default: regenerating those "
             "artifacts is legitimate but must be intentional.",
    )
    return p


if __name__ == "__main__":
    sys.exit(main(build_parser().parse_args()))
