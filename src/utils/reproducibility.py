"""
Reproducibility utilities for deterministic experiments.

Reproducibility guarantee levels:
- CPU: bit-reproducible given same seed AND PYTHONHASHSEED set at launch,
  config, and data order. PYTHONHASHSEED must be exported before the
  interpreter starts; a runtime os.environ assignment does not affect hashing.
- CUDA: statistically reproducible (same convergence, not bit-for-bit).
  Non-deterministic operations: scatter_add in HGT message passing (atomicAdd),
  scatter_reduce_ in HGT softmax (amax), and nn.MultiheadAttention with
  dropout via FlashAttention kernel. warn_only=True permits all three.
- Checkpoint resume: converges to same quality but exact gradient trajectory
  differs from uninterrupted run. See ResilienceModelCheckpoint.on_load_checkpoint()
  for limitations (DataLoader position, CellSampler per-worker RNG).
"""

import logging
import os
import random
from typing import Any

import numpy as np
import torch

logger = logging.getLogger(__name__)


def set_seed(
    seed: int,
    deterministic: bool = True,
    benchmark: bool = False,
    allow_nondet: bool = True,
) -> None:
    """
    Set random seeds for reproducibility across all relevant libraries.

    Args:
        seed: Random seed value.
        deterministic: If True, use deterministic algorithms (slower but
            reproducible).
        benchmark: If True, enable cuDNN autotuner (faster but
            non-deterministic).
        allow_nondet: When ``deterministic=True``, this is forwarded to
            ``torch.use_deterministic_algorithms(..., warn_only=allow_nondet)``.
            ``True`` (default) keeps the historical behaviour of warning when
            an op (e.g., scatter_add in HGT) has no deterministic CUDA path.
            Set ``False`` for a strict run that errors on the first
            non-deterministic op.
    """
    # PYTHONHASHSEED governs hash randomization and must be fixed before the
    # interpreter starts. Assigning os.environ["PYTHONHASHSEED"] here would be a
    # no-op for hashing (unlike CUBLAS_WORKSPACE_CONFIG, which cuBLAS reads
    # lazily). Warn the caller if it was not pinned to this seed at launch.
    if os.environ.get("PYTHONHASHSEED") != str(seed):
        logger.warning(
            "PYTHONHASHSEED is not set to %s at interpreter start "
            "(current value: %r). Bit-reproducibility requires re-launching "
            "with PYTHONHASHSEED=%s set before the interpreter starts; a "
            "runtime assignment is ineffective for hash randomization.",
            seed, os.environ.get("PYTHONHASHSEED"), seed,
        )

    # Python random
    random.seed(seed)

    # NumPy
    np.random.seed(seed)

    # PyTorch CPU
    torch.manual_seed(seed)

    # PyTorch CUDA
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    # Pyro (Bayesian inference) — separate RNG from PyTorch
    try:
        import pyro
        pyro.set_rng_seed(seed)
    except ImportError:
        pass

    # Deterministic operations.
    # ``warn_only=True`` (default) because scatter_add (used in HGT message
    # passing) has no deterministic CUDA implementation. Setting
    # warn_only=False would error on every HGT forward pass. On CPU, scatter
    # ops are deterministic. Callers can flip via ``allow_nondet=False`` for
    # strict-determinism runs that error on the first non-deterministic op.
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=allow_nondet)
        # Required for cuBLAS deterministic GEMM kernels.
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    # cuDNN settings
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = benchmark


def get_rng_states() -> dict[str, Any]:
    """
    Capture current RNG states for all relevant libraries.

    Note: Pyro state is NOT captured separately because Pyro delegates
    entirely to PyTorch/Python/NumPy RNG (confirmed on Pyro 1.9.1:
    pyro.set_rng_seed calls torch.manual_seed + random.seed + np.random.seed).
    Capturing torch + python + numpy state covers Pyro completely.

    Also records the live determinism settings (CUBLAS_WORKSPACE_CONFIG,
    torch.are_deterministic_algorithms_enabled, cudnn.deterministic) so a
    resume can warn when the determinism regime differs from the saved run.

    Returns:
        Dictionary containing RNG states for Python, NumPy, and PyTorch, plus
        the determinism settings under "determinism".
    """
    states = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "determinism": {
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
        },
    }

    if torch.cuda.is_available():
        states["cuda"] = torch.cuda.get_rng_state_all()

    return states


def set_rng_states(states: dict[str, Any]) -> None:
    """
    Restore RNG states from a previous capture.

    Args:
        states: Dictionary of RNG states (from get_rng_states)
    """
    random.setstate(states["python"])
    np.random.set_state(states["numpy"])
    torch.set_rng_state(states["torch"])

    # Warn when the live determinism regime differs from the saved one. A
    # checkpoint produced under deterministic=True resumed under
    # deterministic=False (or vice versa) will not reproduce the saved
    # trajectory even with RNG state restored.
    saved_determinism = states.get("determinism")
    if saved_determinism is not None:
        live_determinism = {
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
        }
        if live_determinism != saved_determinism:
            logger.warning(
                "Determinism settings differ from the checkpoint. "
                "Saved: %r. Live: %r. Restored RNG state will not reproduce "
                "the saved run's trajectory under a different determinism "
                "regime.",
                saved_determinism, live_determinism,
            )

    if "cuda" in states and torch.cuda.is_available():
        # set_rng_state_all requires the live visible-device count to match the
        # number of saved per-device states. A 2-GPU save resumed on 1 GPU
        # would raise or mis-restore, so restore CUDA RNG only when the counts
        # match; warn and skip otherwise.
        saved_n = len(states["cuda"])
        live_n = torch.cuda.device_count()
        if saved_n == live_n:
            torch.cuda.set_rng_state_all(states["cuda"])
        else:
            logger.warning(
                "Checkpoint has CUDA RNG states for %d device(s) but %d "
                "device(s) are visible. Skipping CUDA RNG restore to avoid a "
                "device-count mismatch; CUDA RNG will continue from its "
                "current state.",
                saved_n, live_n,
            )
