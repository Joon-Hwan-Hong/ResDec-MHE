"""The per-visit trajectory loss and the metric that reads the rate rather than the level.

THE MODEL, IN ONE LINE. With ``t`` the lag in years before death, never negative, zero at death:

    y_hat_i(t)  =  level_i  -  rate_i * t

``level`` and ``rate`` are both OUTPUTS OF THE NETWORK from one donor's tissue, so there are no
per-donor free parameters. That is what lets a donor with a single dated visit contribute a
legitimate constraint: their one visit is one row of a regression with two SHARED coefficients, and
the separation of the pair is done by the cohort rather than by that donor.

THE SIGN IS NOT A CONVENTION ANYONE MAY FLIP. The deployed decline target is the slope of the
composite on FORWARD time, so a decliner's rate is negative and their predicted composite is HIGHER
further back. Rebuilding that target from source and residualising it reproduces the deployed
artifact to a largest absolute difference of 0.000000 over 468 donors, which is what pins it. The
oracle test in the unit suite makes the loss exactly zero only under this sign.

THE REDUCTION IS A METHOD CHOICE AND IT IS NAMED, NOT DEFAULTED QUIETLY.

  * ``donor``: mean the squared error within a donor, then over donors. Every donor counts once,
    whatever their follow-up depth, which is the weighting the deployed level arm and the deployed
    decline arm both use. It reduces exactly to the deployed MSE when every donor has one visit at
    lag zero.
  * ``pooled``: mean over every visit in the batch. Measured on this cohort, the deepest tenth of
    donors by visit count hold 21.4 percent of the 3,975 visits, and depth of follow-up is
    enrolment date and survival, so this tilts the fitted cohort along that axis. It is kept as the
    CONTROL ARM for the weighting choice rather than removed, because "donor-balanced was right" is
    a claim that needs its own measurement.

Follow-up depth differs across donors because enrolment and survival differ. That is the sample,
and both reductions condition on each donor's own visits rather than on a common depth.
"""
from __future__ import annotations

import torch

VALID_REDUCTIONS = ("donor", "pooled")


def trajectory_predictions(
    level: torch.Tensor, rate: torch.Tensor, visit_lag: torch.Tensor,
    *, anchor_lag_years: float = 0.0,
) -> torch.Tensor:
    """``[B, V]`` predicted composite at each visit, from ``[B]`` level and rate.

    Padded columns produce a value like any other; they are meaningless and the mask is what keeps
    them out of every reduction. Nothing here treats a padded entry as special, deliberately, so
    that a caller which forgets the mask gets a WRONG answer rather than a plausible one.

    ``anchor_lag_years`` moves WHERE the level output is defined, in years before death. The default
    0.0 anchors it at death, which is the deployed level target's own anchor and the only value at
    which this arm's level is comparable with that arm's numbers. A COHORT-FIXED anchor, for
    instance the cohort median lag of about 4 years, decorrelates the two outputs at the cost of
    that comparability, and is a knob so the question can be measured rather than argued. A
    PER-DONOR anchor is deliberately not offered: it would make the level a different estimand for
    every donor, depending on their enrolment and survival.
    """
    if level.dim() != 1 or rate.dim() != 1:
        raise ValueError(
            f"level and rate must be [B]; got {tuple(level.shape)} and {tuple(rate.shape)}"
        )
    if visit_lag.dim() != 2 or visit_lag.shape[0] != level.shape[0]:
        raise ValueError(
            f"visit_lag must be [B, V] with B={level.shape[0]}; got {tuple(visit_lag.shape)}"
        )
    return level.unsqueeze(1) - rate.unsqueeze(1) * (visit_lag - anchor_lag_years)


def _check_mask(visit_mask: torch.Tensor) -> torch.Tensor:
    """Per-donor visit counts, refusing a donor with none rather than returning a NaN."""
    counts = visit_mask.sum(dim=1)
    if bool((counts == 0).any()):
        rows = torch.nonzero(counts == 0, as_tuple=False).flatten().tolist()
        raise ValueError(
            f"rows {rows[:8]} carry zero valid visits, so the per-donor mean would be 0/0. "
            "A donor with no dated visit is refused by the target producer; a batch carrying one "
            "means the mask and the padding disagree."
        )
    return counts


def trajectory_visit_loss(
    level: torch.Tensor,
    rate: torch.Tensor,
    visit_lag: torch.Tensor,
    visit_target: torch.Tensor,
    visit_mask: torch.Tensor,
    *,
    reduction: str = "donor",
    anchor_lag_years: float = 0.0,
) -> torch.Tensor:
    """Mean squared error over the dated visits, balanced over donors or pooled over visits.

    ``donor``  =  (1/B) * sum_i [ sum_v m_iv (y_iv - y_hat_iv)^2 / sum_v m_iv ]
    ``pooled`` =  sum_iv m_iv (y_iv - y_hat_iv)^2 / sum_iv m_iv
    """
    if reduction not in VALID_REDUCTIONS:
        raise ValueError(
            f"reduction must be one of {VALID_REDUCTIONS}; got {reduction!r}. The two weight the "
            "cohort differently and the choice belongs to the config, not to a default."
        )
    counts = _check_mask(visit_mask)
    m = visit_mask.to(visit_target.dtype)
    pred = trajectory_predictions(level, rate, visit_lag, anchor_lag_years=anchor_lag_years)
    sq = (pred - visit_target).pow(2) * m
    if reduction == "pooled":
        return sq.sum() / m.sum()
    return (sq.sum(dim=1) / counts.to(sq.dtype)).mean()


def within_donor_r2(
    level: torch.Tensor,
    rate: torch.Tensor,
    visit_lag: torch.Tensor,
    visit_target: torch.Tensor,
    visit_mask: torch.Tensor,
) -> float:
    """R2 over the visits AFTER removing each donor's own mean from target and prediction.

    WHY THIS IS THE METRIC THE ARM IS STOPPED ON. The plain per-visit R2 is dominated by the level:
    measured on this cohort, a per-donor constant already reaches 0.6989 of the visit variance and a
    per-donor straight line 0.8588, so the level is 81 percent of what that metric can reward. An
    early-stopping rule watching it selects epochs for the level and leaves the rate output in the
    position of an auxiliary head under the main task's stopping rule, which this project has
    already measured training such a head LESS.

    Removing each donor's own mean from BOTH sides makes the level cancel algebraically: the
    demeaned prediction is ``-rate_i * (t - tbar_i)``, so this quantity is a function of the rate
    output alone and cannot be improved by a better level. Its denominator is the within-donor
    variation in time, which is exactly what the rate competes for.

    Measured range on the 3,952 visits of the 493 donors with two or more: a per-donor straight line
    fitted on the donor's own outcome reaches +0.5324, and the same line fitted after permuting that
    donor's own lags reaches -0.1015. Read a value against those, never against 1.0.

    Donors with a single visit contribute exactly zero to both sums, so they drop out of this metric
    by construction while still contributing to the loss. That is correct and is asserted in the
    tests rather than left implicit.

    The metric takes no anchor, because it does not need one: demeaning removes any constant shift
    in the lag axis, so this value is identical under every choice of ``anchor_lag_years``. That
    invariance is asserted rather than argued.
    """
    _check_mask(visit_mask)
    # float64 DELIBERATELY. This metric selects checkpoints, and in float32 its value moves with
    # an ADDITIVE CONSTANT in the level: subtracting a donor mean of about 100 from values of
    # about 100 leaves seven significant digits, and the metric is algebraically level-independent
    # but was then numerically not. Measured before the cast: level 0 gave -0.14120090 and level
    # 100 gave -0.14119999 on the same rate. In float64 the same contrast agrees past 1e-12.
    level = level.double()
    rate = rate.double()
    visit_lag = visit_lag.double()
    visit_target = visit_target.double()
    m = visit_mask.to(visit_target.dtype)
    counts = m.sum(dim=1, keepdim=True)
    pred = trajectory_predictions(level, rate, visit_lag)

    def _demean(x: torch.Tensor) -> torch.Tensor:
        mean = (x * m).sum(dim=1, keepdim=True) / counts
        return (x - mean) * m

    t_c, p_c = _demean(visit_target), _demean(pred)
    ss_tot = float((t_c * t_c).sum())
    if ss_tot <= 0.0:
        # Every donor has one visit, or every donor's visits share a target value. There is no
        # within-donor variation for a rate to explain, so the metric is undefined rather than 0.
        return float("nan")
    ss_res = float(((t_c - p_c) ** 2).sum())
    return 1.0 - ss_res / ss_tot
