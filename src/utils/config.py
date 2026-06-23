"""
Configuration loading and management utilities.
"""

import logging
from pathlib import Path
from typing import Any

import yaml
from omegaconf import OmegaConf, DictConfig
from omegaconf.errors import (
    ConfigKeyError,
    ConfigAttributeError,
    MissingMandatoryValue,
    InterpolationKeyError,
    InterpolationResolutionError,
)

logger = logging.getLogger(__name__)


# Exception types raised when navigating an OmegaConf node with missing or
# unresolvable keys. Centralised so the cross-field validation blocks below
# share a single ``except`` tuple instead of repeating the same five names.
_CONFIG_NAV_EXCEPTIONS: tuple[type[BaseException], ...] = (
    KeyError,
    TypeError,
    ConfigKeyError,
    ConfigAttributeError,
    MissingMandatoryValue,
    InterpolationKeyError,
    InterpolationResolutionError,
)


def _safe_get(config: Any, dotpath: str, default: Any = None) -> Any:
    """Walk ``config`` along a dotted path and return the value or ``default``.

    Returns ``default`` when any segment is missing / unresolvable. Centralises
    the try/except pattern used by ``validate_config``'s cross-field checks.
    """
    node = config
    try:
        for key in dotpath.split("."):
            if isinstance(node, dict):
                node = node[key]
            else:
                node = getattr(node, key)
        return node
    except _CONFIG_NAV_EXCEPTIONS:
        return default


def load_config(
    path: str | Path,
    overrides: dict[str, Any] | list[str] | None = None,
) -> DictConfig:
    """
    Load configuration from YAML file.

    Supports:
    - YAML with OmegaConf interpolation
    - Optional runtime overrides (dict or dotlist format)

    Args:
        path: Path to YAML configuration file
        overrides: Optional overrides — either a dict of values or a list
            of dotlist strings (e.g., ["training.max_epochs=50"])

    Returns:
        OmegaConf DictConfig object

    Raises:
        FileNotFoundError: If config file doesn't exist
        yaml.YAMLError: If config file is invalid YAML
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with open(path) as f:
        raw = yaml.safe_load(f)
        if raw is None:
            raw = {}
        config = OmegaConf.create(raw)

    if overrides:
        if isinstance(overrides, list):
            override_config = OmegaConf.from_dotlist(overrides)
        else:
            override_config = OmegaConf.create(overrides)
        config = OmegaConf.merge(config, override_config)

    return config


def save_config(config: DictConfig | dict, path: str | Path) -> None:
    """
    Save configuration to YAML file.

    Args:
        config: Configuration to save (DictConfig or dict)
        path: Output path for YAML file
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Convert to dict if OmegaConf
    if isinstance(config, DictConfig):
        config_dict = OmegaConf.to_container(config, resolve=True)
    else:
        config_dict = config

    with open(path, "w") as f:
        yaml.dump(config_dict, f, default_flow_style=False, sort_keys=False)



def validate_config(config: DictConfig, required_keys: list[str]) -> None:
    """
    Validate configuration structure, types, ranges, and enumerations.

    Level 3 validation:
    - Required key presence
    - Type checks for critical fields
    - Range checks for numeric parameters
    - Enum checks for categorical parameters

    Args:
        config: Configuration to validate
        required_keys: List of required top-level keys

    Raises:
        ValueError: If validation fails
    """
    errors = []

    # Level 1: Required keys
    missing = [key for key in required_keys if key not in config]
    if missing:
        errors.append(f"Missing required keys: {missing}")

    # Level 2+3: Type, range, enum checks for known fields
    _FIELD_RULES = {
        "training.max_epochs": (int, lambda v: v > 0),
        "training.optimizer.lr": ((int, float), lambda v: v > 0),
        "training.optimizer.weight_decay": ((int, float), lambda v: v >= 0),
        # gradient_clip_val: when present, must be a positive number.
        # To disable clipping, omit the key entirely (Lightning defaults to None).
        # Setting it to null in YAML will fail validation — use omission instead.
        "training.gradient_clip_val": ((int, float), lambda v: v > 0),
        "training.loss.type": (str, lambda v: v in ("beta_nll", "mse")),
        "training.loss.beta": ((int, float), lambda v: 0 <= v <= 1),
        "training.precision": (str, lambda v: v in ("32-true", "16-mixed", "bf16-mixed")),
        "model.dropout": ((int, float), lambda v: 0 <= v < 1),
        "model.d_embed": (int, lambda v: v > 0),
        "model.d_fused": (int, lambda v: v > 0),
        "model.n_cell_types": (int, lambda v: v > 0),
        "model.head.type": (str, lambda v: v in ("bayesian", "deterministic")),
        "model.head.d_hidden": (int, lambda v: v > 0),
        "model.hgt.n_layers": (int, lambda v: v > 0),
        "model.hgt.n_heads": (int, lambda v: v > 0),
        "model.set_transformer.n_inducing_points": (int, lambda v: v > 0),
        "model.fusion.n_heads": (int, lambda v: v > 0),
        "data.dataloader.batch_size": (int, lambda v: v > 0),
        "data.dataloader.num_workers": (int, lambda v: v >= 0),
        # Logging
        "training.logging.log_every_n_steps": (int, lambda v: v > 0),
        # Scheduler
        "training.scheduler.type": (str, lambda v: v in ("cosine",)),
        "training.scheduler.warmup_epochs": (int, lambda v: v >= 0),
        "training.scheduler.eta_min": ((int, float), lambda v: v >= 0),
        "training.scheduler.T_max": (int, lambda v: v > 0),
        # Optimizer type
        "training.optimizer.type": (str, lambda v: v in ("adamw", "adam")),
        # Per-step LR decay for Bayesian SVI (ignored in deterministic mode)
        "training.optimizer.lrd": ((int, float), lambda v: 0 < v <= 1),
        # Separate LR for the Bayesian SVI guide parameters.
        # null is a documented sentinel meaning "reuse the encoder LR", so None
        # is accepted; any concrete value must be a positive number.
        "training.optimizer.guide_lr": ((int, float, type(None)), lambda v: v is None or v > 0),
        # Sampling
        "data.cell_sampling.sampling_strategy": (str, lambda v: v in ("random", "stratified", "importance")),
        "data.cell_sampling.max_cells_per_type": (int, lambda v: v > 0),
        "data.cell_sampling.min_cells_threshold": (int, lambda v: v >= 0),
        # Splits
        "data.splits.test_frac": ((int, float), lambda v: 0 <= v < 1),  # 0 = no holdout (all subjects in CV)
        "data.splits.n_folds": (int, lambda v: v >= 2),
        # Inference
        "inference.num_posterior_samples": (int, lambda v: v > 0),
        "inference.batch_size": (int, lambda v: v > 0),
        # Visualization
        "visualization.format": (str, lambda v: v in ("png", "svg", "pdf")),
    }

    for dotpath, (expected_type, validator) in _FIELD_RULES.items():
        keys = dotpath.split(".")
        value = config
        try:
            for k in keys:
                value = value[k]
        except (KeyError, TypeError, ConfigKeyError, ConfigAttributeError,
            MissingMandatoryValue, InterpolationKeyError, InterpolationResolutionError):
            continue  # Field not present — only required_keys are mandatory

        # OmegaConf returns int for YAML integers, but check robustly
        if not isinstance(value, expected_type):
            type_name = expected_type.__name__ if isinstance(expected_type, type) else str(expected_type)
            errors.append(
                f"{dotpath}: expected {type_name}, got {type(value).__name__} ({value!r})"
            )
        elif not validator(value):
            errors.append(f"{dotpath}: invalid value {value!r}")

    # Cross-field validation
    # 1. LR > eta_min
    try:
        lr = config.training.optimizer.lr
        eta_min = config.training.scheduler.eta_min
        if eta_min >= lr:
            errors.append(
                f"Scheduler eta_min ({eta_min}) must be < optimizer lr ({lr})"
            )
    except (KeyError, TypeError, ConfigKeyError, ConfigAttributeError,
            MissingMandatoryValue, InterpolationKeyError, InterpolationResolutionError):
        pass

    # 1b. AdamW betas: a length-2 sequence of floats, each in the open (0, 1).
    #     A (type, validator) rule cannot capture sequence structure, so betas
    #     gets a bespoke check here. Absent key is fine (validation is opt-in).
    if _safe_get(config, "training.optimizer.betas", None) is not None:
        betas = config.training.optimizer.betas
        if isinstance(betas, DictConfig):
            valid_betas = False
        else:
            try:
                betas_seq = list(betas)
            except TypeError:
                betas_seq = None
            valid_betas = (
                betas_seq is not None
                and len(betas_seq) == 2
                and all(isinstance(b, (int, float)) for b in betas_seq)
                and all(0 < float(b) < 1 for b in betas_seq)
            )
        if not valid_betas:
            errors.append(
                f"training.optimizer.betas must be a length-2 sequence of "
                f"floats in (0, 1), got {betas!r}"
            )

    # 2. Bayesian SVI uses Adam + ExponentialLR (Pyro convention).
    #    Warn if user configured non-default scheduler/optimizer, since those
    #    settings are silently ignored in Bayesian mode.
    try:
        head_type = config.model.head.type
        if head_type == "bayesian":
            # Bayesian SVI uses its own optimizer/scheduler (Adam + ExponentialLR).
            # These diagnostics are DEBUG-level because the config intentionally
            # carries settings for both head types in a single file.
            opt_type = config.training.optimizer.type
            if opt_type != "adamw":
                logger.debug(
                    "Bayesian SVI ignores training.optimizer.type='%s'. "
                    "SVI uses Adam (Pyro convention).",
                    opt_type,
                )

            sched_type = config.training.scheduler.type
            warmup = config.training.scheduler.get("warmup_epochs", 0)
            if sched_type != "cosine" or warmup > 0:
                logger.debug(
                    "Bayesian SVI ignores training.scheduler (type='%s', warmup_epochs=%d). "
                    "SVI uses per-step ExponentialLR via training.optimizer.lrd.",
                    sched_type, warmup,
                )

            wd = config.training.optimizer.get("weight_decay", 0)
            if wd > 0:
                logger.debug(
                    "Bayesian SVI ignores training.optimizer.weight_decay=%.4f. "
                    "Pyro's Adam does not support decoupled weight decay (AdamW).",
                    wd,
                )
    except (KeyError, TypeError, ConfigKeyError, ConfigAttributeError,
            MissingMandatoryValue, InterpolationKeyError, InterpolationResolutionError):
        pass

    # 3. n_pathology_features must match len(pathology_columns)
    try:
        n_path_cols = len(config.data.pathology_columns)
        n_path_model = config.model.pathology_attention.n_pathology_features
        if n_path_cols != n_path_model:
            errors.append(
                f"data.pathology_columns has {n_path_cols} entries but "
                f"model.pathology_attention.n_pathology_features={n_path_model}. "
                f"These must match."
            )
    except (KeyError, TypeError, ConfigKeyError, ConfigAttributeError,
            MissingMandatoryValue, InterpolationKeyError, InterpolationResolutionError):
        pass

    # 4. n_regions must match dataset constant if specified
    try:
        from src.data.constants import N_REGIONS
        cfg_n_regions = config.model.n_regions
        if cfg_n_regions != N_REGIONS:
            errors.append(
                f"model.n_regions={cfg_n_regions} but data constant N_REGIONS={N_REGIONS}. "
                f"Region count is fixed by dataset schema — remove n_regions from config."
            )
    except (KeyError, TypeError, ConfigKeyError, ConfigAttributeError,
            MissingMandatoryValue, InterpolationKeyError, InterpolationResolutionError):
        pass  # n_regions not in config — correct behavior

    # 5. (Removed) Old warning about find_unused_parameters for HGT.
    # The tensorized HGTConvTensor uses single w_att/w_msg parameter tensors
    # via einsum — all parameters participate in every forward pass regardless
    # of which edge types appear in a batch. find_unused_parameters is not needed.

    # 6. n_cell_types must match dataset constant if specified
    try:
        from src.data.constants import N_CELL_TYPES
        cfg_n_ct = config.model.n_cell_types
        if cfg_n_ct != N_CELL_TYPES:
            errors.append(
                f"model.n_cell_types={cfg_n_ct} but data constant N_CELL_TYPES={N_CELL_TYPES}. "
                f"Cell type count is fixed by dataset schema."
            )
    except (KeyError, TypeError, ConfigKeyError, ConfigAttributeError,
            MissingMandatoryValue, InterpolationKeyError, InterpolationResolutionError):
        pass

    if errors:
        raise ValueError(
            "Configuration validation failed:\n" +
            "\n".join(f"  - {e}" for e in errors)
        )


