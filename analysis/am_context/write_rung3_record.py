"""Record rung 3 as a rung with a trigger, without building it.

A knob invented mid-flight is not a pre-registered arm. This writes down what rung 3 would be, what
would trigger it, and why it leaks nothing, so that if rung 2 returns a null the spread table can
explain, the remedy is already specified rather than reached for after seeing the number.
"""
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/canonical/am_context_rung3_record.json"
if OUT.exists():
    raise SystemExit(f"{OUT} already exists; it is written once, before rung 2 is read.")

OUT.write_text(json.dumps({
    "what": "rung 3 of the ante-mortem-as-context arm, recorded before rung 2 was read, not built",
    "written_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    "git_head": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                               capture_output=True, text=True, check=False).stdout.strip(),
    "status": "NOT BUILT AND NOT AN ARM OF RUNG 2. Adding it now would be a knob invented "
              "mid-flight, which is not a pre-registered arm.",
    "the_change": "weight or drop each key column by its first-stage reliability, so the distance "
                  "stops giving equal weight to columns whose predictor carries nothing. It is a "
                  "decision about the DISTANCE and not a property of the key, so the same key file "
                  "serves it.",
    "why_it_is_the_remedy_the_spread_table_points_at": (
        "the stacked key's five columns are standardised to unit training variance each, so the "
        "distance weights them equally, but only two platforms' first stages carry signal, "
        "metabolome at +0.1254 and lipidome at +0.1693. The other three contribute a coordinate "
        "whose query side has collapsed to 0.01 to 0.24 of its training spread, which stops "
        "ordering training donors by anything about the query donor and starts ordering them by "
        "closeness to the global mean. That is a hub, and it is imposed by the distance rather "
        "than by the data."
    ),
    "why_it_leaks_nothing": (
        "first-stage reliability is a TRAINING-side quantity computed out of fold: each platform's "
        "inner out-of-fold correlation with the target over that fold's training carriers, which "
        "the stacked producer already emits as first_stage_oof_on_training_carriers. No held-out "
        "donor's target enters the weight, so weighting by it is not a selection on the outcome the "
        "arm is scored against."
    ),
    "trigger": "rung 2 returns a null on retrieval_am minus retrieval_random that the spread table "
               "can explain, meaning the columns carrying signal are outvoted by columns whose "
               "query side has collapsed. If rung 2 returns a gain, rung 3 is not needed to explain "
               "it; if rung 2's null holds with the informative columns already dominating the "
               "distance, the null is about retrieval and rung 3 changes nothing.",
    "controls_it_would_need": [
        "the same five arms, since a reweighted distance is still a retrieval key",
        "a weight-shuffled control: the same weights permuted across platforms, which holds the "
        "weighting's dispersion and destroys which column it favours",
        "the unweighted arm as the immediate comparator, on one paired bootstrap with it",
    ],
    "what_it_could_not_settle": (
        "a gain from reweighting is a gain from a better distance over the same key, so it would "
        "say the ante-mortem panels carry retrievable similarity that the equal-weight distance "
        "was drowning. It would NOT say blood beats tissue: that comparison still runs through the "
        "tissue and matched controls at whatever weighting is used."
    ),
}, indent=1) + "\n")
print(f"[WROTE] {OUT}")
