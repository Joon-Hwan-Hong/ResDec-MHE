"""The donor's dated cognitive visits: the ante-mortem record, as a per-donor sequence.

ONE SOURCE FOR THE VISIT TABLE. Several producers already reconstruct this table inline, each
re-deriving the projid to individualID map and the lag. Putting it here means the trajectory target,
its floor, and anything that scores against visits all read the same rows with the same filters.

THE TWO TIME AXES, AND WHY BOTH ARE KEPT.

  * ``lag`` is years BEFORE death, ``age_death - age_at_visit``. It is never negative, it is zero at
    death, and it is the axis the model's trajectory is written on.
  * ``fu_year`` counts FORWARD from enrolment. It is the axis the deployed decline target is defined
    on: ``slope_cogn_global`` is the OLS slope of the composite on ``fu_year``.

The two differ by a per-donor constant and a sign, so a slope on one is minus the slope on the
other. Both are carried because using the wrong one silently inverts every rate in the arm.

WHAT IS DROPPED, AND IT IS THE SAMPLE RATHER THAN A DEFECT. A visit with no date or no composite
cannot be placed on the axis and is not carried. Follow-up depth then differs across donors because
enrolment date and survival differ: 23 of the 516 modelling donors carry one dated visit, 25 carry
two, and the deepest carries 21. That is what the cohort has, and every consumer here conditions on
each donor's own visits rather than on a common depth.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# The longitudinal composite table and the identifier map. Named here rather than in each producer
# so a change of source is one edit and shows up in one diff.
_ROSMAP = Path("/host/milan/tank/Joon/__datasets/ROSMAP/metadata")
DEFAULT_LONG_CSV = _ROSMAP / "from_proj_molecular_determinants/dataset_810_long_10-30-2023.csv"
DEFAULT_CLINICAL_CSV = _ROSMAP / "synapse_canonical/ROSMAP_clinical.csv"


@dataclass(frozen=True)
class VisitRecord:
    """One donor's dated visits, sorted by lag ascending, so index 0 is nearest death."""

    subject_id: str
    lag: np.ndarray        # [V] years before death, >= 0
    fu_year: np.ndarray    # [V] years forward from enrolment
    composite: np.ndarray  # [V] the cognitive composite at that visit

    def __post_init__(self) -> None:
        n = len(self.lag)
        if n == 0:
            raise ValueError(
                f"donor {self.subject_id} has zero dated visits with a composite. A per-visit "
                "loss has nothing to score them on, so they are refused here rather than "
                "producing a 0/0 mean twenty optimizer steps later."
            )
        if not (len(self.fu_year) == len(self.composite) == n):
            raise ValueError(
                f"donor {self.subject_id}: lag/fu_year/composite lengths disagree "
                f"({n}/{len(self.fu_year)}/{len(self.composite)})"
            )


def load_visit_records(
    subject_ids: list[str],
    *,
    long_csv: Path = DEFAULT_LONG_CSV,
    clinical_csv: Path = DEFAULT_CLINICAL_CSV,
    metadata: pd.DataFrame,
    composite_column: str = "cogn_global",
    subject_column: str = "ROSMAP_IndividualID",
    age_death_column: str = "age_death",
) -> dict[str, VisitRecord]:
    """Return ``{subject_id: VisitRecord}`` for every requested donor that has a dated visit.

    ``metadata`` supplies ``age_death``, which is what converts a visit's age into a lag. A donor
    with no age at death, or with no visit carrying both a date and a composite, is simply absent
    from the result; the caller decides what that means for its cohort rather than having a silent
    policy applied here.
    """
    long_df = pd.read_csv(long_csv, low_memory=False)
    clinical = pd.read_csv(clinical_csv, low_memory=False)

    projid_to_individual = {
        int(p): str(i)
        for p, i in zip(clinical["projid"], clinical["individualID"].astype(str))
        if pd.notna(p) and str(i) != "nan"
    }
    long_df["_subject_id"] = long_df["projid"].map(
        lambda v: projid_to_individual.get(int(v)) if pd.notna(v) else None
    )

    meta = metadata.drop_duplicates(subject_column).set_index(subject_column)
    age_death = pd.to_numeric(meta[age_death_column], errors="coerce")

    wanted = set(subject_ids)
    sub = long_df[long_df["_subject_id"].isin(wanted)].copy()
    sub["_age_visit"] = pd.to_numeric(sub["age_at_visit"], errors="coerce")
    sub["_composite"] = pd.to_numeric(sub[composite_column], errors="coerce")
    sub["_fu_year"] = pd.to_numeric(sub["fu_year"], errors="coerce")
    sub["_lag"] = sub["_subject_id"].map(age_death) - sub["_age_visit"]
    sub = sub.dropna(subset=["_lag", "_composite"])

    out: dict[str, VisitRecord] = {}
    for sid, g in sub.groupby("_subject_id"):
        g = g.sort_values("_lag")
        out[str(sid)] = VisitRecord(
            subject_id=str(sid),
            lag=g["_lag"].to_numpy(dtype=np.float64),
            fu_year=g["_fu_year"].to_numpy(dtype=np.float64),
            composite=g["_composite"].to_numpy(dtype=np.float64),
        )
    return out


def donor_slopes_forward_time(
    visits: dict[str, VisitRecord], *, min_visits: int = 3,
) -> dict[str, float]:
    """Each donor's OLS slope of the composite on FORWARD time, where it is defined.

    This is the deployed decline target's definition: the slope of ``cogn_global`` on ``fu_year``
    over the donor's own visits, fitted only where at least ``min_visits`` exist. Rebuilding it this
    way and residualising on the deployed 15 columns reproduces the deployed artifact to a largest
    absolute difference of 0.000000 over 468 donors, which is what fixes the sign convention.

    A donor below the threshold, or whose visits share one time, is absent from the result. Their
    slope does not exist and no amount of engineering creates it; the trajectory arm still carries
    them, through the pathology-expected rate and through their own visits in the loss.
    """
    out: dict[str, float] = {}
    for sid, rec in visits.items():
        t = rec.fu_year
        ok = np.isfinite(t) & np.isfinite(rec.composite)
        if int(ok.sum()) < min_visits:
            continue
        t_ok, y_ok = t[ok], rec.composite[ok]
        if float(np.ptp(t_ok)) == 0.0:
            continue
        out[sid] = float(np.polyfit(t_ok, y_ok, 1)[0])
    return out
