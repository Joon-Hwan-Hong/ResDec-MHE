"""Supervise the encoder on a donor's ante-mortem blood signature, and drop it at inference.

WHAT THIS IS FOR. The project has two studies sharing 516 donors and one target: a cross-attention
encoder reading post-mortem brain tissue, and a ridge regression reading serum metabolites. Nothing
connects them. EXP-324 measured that serum reads NO direction of the encoder's 64-dimensional donor
representation (largest absolute correlation 0.2119 against a null-of-the-maximum of 0.2156,
p 0.4995) while the residual control passes at +0.2005, so the blood carries something the encoder
does not. Supervising on it should ADD rather than duplicate.

WHY IT LIVES HERE AND NOT IN `full_model.py`. The head is owned by the training wrapper, so no
inference path constructs it and none can call it. That makes "dropped at inference" a property of
where the code sits rather than a flag someone can forget to set. SEA-AD and PsychAD have no blood,
and they are scored by exactly the model that exists today.

WHAT THAT DOES NOT BUY, and the first SEA-AD transport of the blood arm is where it surfaced.
Lightning's `state_dict()` walks every registered submodule of the LightningModule, so the head IS
written into the checkpoint as `blood_head.*`. A driver rebuilding the deployed module from the
deployed config gets no head and loads with strict=True, and those two keys raise.
`ResDecLightningModule.on_load_checkpoint` drops them for a module that has no head, and keeps them
for one that does so a blood run can still resume.

WHY THE MASK IS THE WHOLE PROBLEM. 253 of 516 donors carry a serum metabolome. The lazy way to handle
the rest is to mean-fill their signature and take the loss over everybody; it runs, it converges, and
it teaches the encoder that a donor with no blood draw looks average. `tests/unit/training/
test_blood_auxiliary.py` asserts the property that version breaks: a donor without a signature
contributes EXACTLY zero gradient to the shared representation.

TWO ROUTES LIVE HERE AND THEY ASK DIFFERENT QUESTIONS. The head above asks the representation to
REGENERATE a signature, and in four configurations it never learned to. `BloodAlignmentProjections`
and `masked_alignment_loss` ask only that the tissue and the blood agree about WHICH DONOR IS WHICH,
through a symmetric InfoNCE between two trained projections into a common space. Reconstruction
demands the 64-dim vector contain enough to reproduce specific values; alignment demands only shared
structure, and it is the objective that tests whether the representation CAN be made readable by
blood. The three masking properties above carry over unchanged, and the contrastive form adds a
fourth: a batch with fewer than two covered donors has no negatives, so a softmax over one candidate
is identically 1 and the term must be an explicit differentiable zero. `tests/unit/training/
test_blood_alignment.py` asserts all four, each against the implementation that gets it wrong.
"""

from __future__ import annotations

import hashlib

import numpy as np
import torch
from torch import nn


class BloodAuxiliaryHead(nn.Module):
    """Map the encoder's donor representation to a compressed serum signature.

    Deliberately small. The point is to shape the representation, not to predict blood well, and a
    wide head would let the auxiliary task absorb capacity the main task needs.
    """

    def __init__(self, d_subject: int, d_signature: int, hidden: int = 0) -> None:
        super().__init__()
        if hidden > 0:
            self.net: nn.Module = nn.Sequential(
                nn.Linear(d_subject, hidden), nn.GELU(), nn.Linear(hidden, d_signature))
        else:
            self.net = nn.Linear(d_subject, d_signature)

    def forward(self, attended: torch.Tensor) -> torch.Tensor:
        return self.net(attended)


def masked_signature_loss(
    pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor,
) -> torch.Tensor:
    """Mean squared error over the donors that HAVE a signature, and nothing from the others.

    Three properties, each of which a plausible implementation gets wrong:

    * **Selection, not weighting.** Rows without a signature are indexed out, so they never enter the
      graph and their gradient is exactly zero rather than approximately so.
    * **Averaged over the donors that have one**, not over the batch. Dividing by the batch size
      would make the effective auxiliary weight depend on how many donors in that batch happened to
      carry blood, so the same configuration would train differently from batch to batch.
    * **An all-missing batch returns a differentiable zero**, not NaN. With 253 of 516 donors
      carrying serum, a batch where nobody does is not hypothetical, and `pred[mask].mean()` over an
      empty selection would poison every parameter on the first one.
    """
    if mask.dtype != torch.bool:
        raise TypeError(f"mask must be boolean, got {mask.dtype}; an integer mask would silently "
                        f"index rows by position instead of selecting them")
    if not bool(mask.any()):
        return pred.sum() * 0.0
    return nn.functional.mse_loss(pred[mask], target[mask])


# ------------------------------------------------------------------------------------------- #
# The alignment route: agree about WHICH DONOR IS WHICH rather than regenerate a signature      #
# ------------------------------------------------------------------------------------------- #


class BloodAlignmentProjections(nn.Module):
    """`g_t` and `g_b`, the two projections a symmetric InfoNCE compares.

    WHY PROJECTIONS RATHER THAN A DECODER. Asking the 64-dim attended vector to reproduce a
    specific set of blood values demands that it CONTAIN them; asking two projections to agree
    about which donor is which demands only that the two representations share structure. Both
    sides are trained, so neither has to be recoverable from the other.

    Both live here rather than in `full_model.py` for the same reason `BloodAuxiliaryHead` does:
    no inference path constructs them, so "dropped at inference" is a property of where the code
    sits. Lightning still writes them into the checkpoint, and
    `ResDecLightningModule.on_load_checkpoint` drops the keys for a module that has none.
    """

    def __init__(self, d_subject: int, d_blood: int, d_align: int = 32) -> None:
        super().__init__()
        self.g_t = nn.Linear(d_subject, d_align)
        self.g_b = nn.Linear(d_blood, d_align)

    def forward(
        self, attended: torch.Tensor, blood: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.g_t(attended), self.g_b(blood.to(self.g_b.weight.dtype))


def masked_alignment_loss(
    tissue_proj: torch.Tensor,
    blood_proj: torch.Tensor,
    mask: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """Symmetric InfoNCE over the donors that HAVE blood, and nothing from the others.

    A donor's tissue projection should score highest against their OWN blood projection among the
    covered donors of that batch, and their blood projection should score highest against their own
    tissue projection. Both directions are averaged, so a collapsed representation on either side
    is penalised.

    FOUR properties, the first three inherited from `masked_signature_loss` and the fourth new to
    the contrastive form:

    * **Selection, not weighting.** Uncovered rows are indexed out before the softmax, so they are
      neither scored nor available as negatives and their gradient is exactly zero. A weighted form
      leaves them in the candidate set, where a donor with no blood draw becomes a negative for
      everybody else.
    * **Averaged over the covered donors**, which is what `cross_entropy`'s mean reduction over the
      selected rows gives. Dividing by the batch size would make the effective weight depend on how
      many donors in that batch happened to carry an assay.
    * **An all-missing batch returns a differentiable zero**, not NaN. `cross_entropy` over an empty
      selection is NaN and poisons every parameter on the first such batch.
    * **Fewer than two covered donors returns a differentiable zero.** One candidate makes the
      softmax identically 1, so the term carries no information; writing it explicitly stops an
      implementation whose denominator runs over NEGATIVES ONLY from dividing by an empty set.

    The similarity is computed in float32 even under bf16-mixed precision. Cosines of 32-dim unit
    vectors divided by a temperature of order 0.1 land in a range where bf16's three significant
    digits are visible in the softmax, and this term's arithmetic is the whole objective.
    """
    if mask.dtype != torch.bool:
        raise TypeError(f"mask must be boolean, got {mask.dtype}; an integer mask would silently "
                        f"index rows by position instead of selecting them")
    if not float(temperature) > 0.0:
        raise ValueError(
            f"temperature must be positive, got {temperature}. It is a hyperparameter of this arm "
            f"and belongs in the config, so the run records the value it trained under")
    # Touches both sides so the zero is differentiable with respect to each, which is what keeps an
    # all-missing batch from silently detaching the encoder for that step.
    zero = tissue_proj.sum() * 0.0 + blood_proj.sum() * 0.0
    n_covered = int(mask.sum())
    if n_covered < 2:
        return zero
    zt = nn.functional.normalize(tissue_proj[mask].float(), dim=-1)
    zb = nn.functional.normalize(blood_proj[mask].float(), dim=-1)
    logits = (zt @ zb.transpose(0, 1)) / float(temperature)
    labels = torch.arange(n_covered, device=logits.device)
    return 0.5 * (nn.functional.cross_entropy(logits, labels)
                  + nn.functional.cross_entropy(logits.transpose(0, 1), labels))


def content_shuffle_block(
    block: dict[str, "torch.Tensor"], bit_columns: list[int], seed: int, fold: int,
) -> tuple[dict[str, "torch.Tensor"], dict]:
    """Permute WHICH donor carries WHICH blood, holding every donor's coverage PATTERN fixed.

    THE CONTROL MAY DIFFER FROM THE ARM IN EXACTLY ONE PLACE, and a uniform permutation over the
    covered donors is not that. 346 of 516 donors carry at least one ante-mortem assay and they hold
    12 distinct coverage patterns, sizes [74, 58, 55, 54, 27, 20, 19, 14, 10, 9, 5, 1]. Permuting
    across them preserves a donor's pattern with probability 0.1393, so 86 percent of donors would
    receive somebody else's missingness bits.

    WHY THAT WOULD HAVE BROKEN THE CONTRAST RATHER THAN MERELY WEAKENED IT. Coverage is
    outcome-selected: within these same 346 donors, SomaScan carriers differ from non-carriers on
    the fold-0 residual at Cohen d -0.5695, Mann-Whitney p 2.22e-08. The arm's projection sees every
    donor's true pattern; a pattern-scrambling control's does not. The arm could then beat the
    control, and clear the retrieval gate, by encoding WHO WAS ASSAYED rather than what their blood
    says, which needs no blood measurement to be informative. Dropping the bits from the projection
    input does not help either, because the loader fills absent components with 0.0 and the pattern
    is therefore encoded twice in the row.

    So the permutation runs WITHIN each exact bit pattern and copies only the component columns.
    Two traps, both handled rather than noted:

    * **Inside a group it is a DERANGEMENT.** A plain shuffle leaves about one donor per group
      holding their own blood, which is treatment inside a control whose entire purpose is that the
      treatment did not happen. A rotation of a shuffled group is a derangement of it at any size
      two or above.
    * **A donor whose pattern is unique to them cannot move**, and keeps their own row. There is one
      such donor at fold 0. They are COUNTED in the returned record rather than hidden, because a
      control with unreported treated rows is worse than one with reported ones.

    Uncovered donors are left alone: their components are all zero, so a swap among them is inert.

    Returns the permuted block and a record carrying the permutation's sha256, so the run states
    which permutation it trained under rather than only that one happened.
    """
    ids = list(block)
    comp_columns = [c for c in range(len(next(iter(block.values())))) if c not in set(bit_columns)]
    patterns: dict[tuple, list[int]] = {}
    n_uncovered = 0
    for i, sid in enumerate(ids):
        bits = tuple(float(block[sid][c]) for c in bit_columns)
        if min(bits) != 0.0:                      # no platform at all
            n_uncovered += 1
            continue
        patterns.setdefault(bits, []).append(i)

    rng = np.random.default_rng([int(seed), int(fold)])
    target_of = list(range(len(ids)))             # target_of[i] = the row donor i receives
    for key in sorted(patterns):
        rows = patterns[key]
        if len(rows) < 2:
            continue
        order = [int(x) for x in rng.permutation(rows)]
        rotated = order[1:] + order[:1]
        for dst, src in zip(order, rotated):
            target_of[dst] = src

    out: dict[str, torch.Tensor] = {}
    for i, sid in enumerate(ids):
        v = block[sid].clone()
        if target_of[i] != i:
            src = block[ids[target_of[i]]]
            for c in comp_columns:
                v[c] = src[c]
        out[sid] = v

    n_covered = sum(len(v) for v in patterns.values())
    digest = hashlib.sha256(
        np.asarray(target_of, dtype=np.int64).tobytes() + b"|" + "\x00".join(ids).encode()
    ).hexdigest()
    return out, {
        "permuted": True,
        "n_covered": n_covered,
        "n_uncovered": n_uncovered,
        "n_pattern_groups": len(patterns),
        "pattern_group_sizes": sorted((len(v) for v in patterns.values()), reverse=True),
        "n_fixed_points": sum(1 for i in range(len(ids))
                              if target_of[i] == i and i in
                              {j for v in patterns.values() for j in v}),
        "sha256": digest,
        "seed": int(seed),
        "fold": int(fold),
    }


def retrieval_readout(
    tissue_proj: torch.Tensor,
    blood_proj: torch.Tensor,
    *,
    n_candidates: int = 16,
    n_groups: int = 200,
    n_perm: int = 200,
    seed: int = 0,
) -> dict:
    """How often a held-out donor's tissue projection retrieves their OWN blood, against chance.

    THIS IS THE GATE. A null anywhere else in this arm is unreadable until the objective is shown
    to have trained, which is the failure EXP-359 recorded: an auxiliary head that sat at 0.980 of
    a fresh initialisation would have carried a negative result about blood that was really a
    result about the configuration.

    Both directions are scored and averaged. Three statistics, because each has a different blind
    spot at these sample sizes:

    * **top-1 within a candidate set of `n_candidates`**, which is the difficulty the objective
      trained under: about 16 covered donors in a batch of 24 at a union coverage of 346 of 516.
      Its chance is 1 / (candidate set), and the set shrinks to the fold's own covered count when
      that is smaller, so the chance reported is the chance that ran.
    * **top-1 over the whole held-out fold**, a harder problem whose chance is 1 / n_covered.
    * **the mean percentile rank of the true match**, which does not move with the candidate count
      and is 0.5 under no information.

    The null permutes the pairing rather than assuming chance is exactly 1/K: a single draw spans a
    wide range at these n, so `n_perm` draws are taken and the same candidate groups are scored
    under each, which makes the observed and null statistics differ only in the pairing.
    """
    zt = nn.functional.normalize(torch.as_tensor(tissue_proj).float(), dim=-1)
    zb = nn.functional.normalize(torch.as_tensor(blood_proj).float(), dim=-1)
    n = int(zt.shape[0])
    out: dict = {"n_covered_donors": n, "n_candidates": int(min(n_candidates, n))}
    if n < 2:
        out.update({k: float("nan") for k in (
            "top1_in_candidate_set", "top1_whole_fold", "mean_percentile_rank",
            "null_mean_in_candidate_set", "null_sd_in_candidate_set", "p_vs_permuted_pairing")})
        out["chance_whole_fold"] = float("nan")
        out["chance_in_candidate_set"] = float("nan")
        out["n_permutations"] = 0
        return out

    sim = (zt @ zb.transpose(0, 1)).numpy().astype(np.float64)
    k = out["n_candidates"]
    rng = np.random.default_rng(seed)
    groups = [rng.choice(n, size=k, replace=False) for _ in range(n_groups)]

    def candidate_top1(s: np.ndarray) -> float:
        hits, trials = 0, 0
        for g in groups:
            sub = s[np.ix_(g, g)]
            hits += int((sub.argmax(axis=1) == np.arange(k)).sum())
            hits += int((sub.argmax(axis=0) == np.arange(k)).sum())
            trials += 2 * k
        return hits / trials

    diag = np.diag(sim)
    out["top1_in_candidate_set"] = float(candidate_top1(sim))
    out["top1_whole_fold"] = float(
        0.5 * ((sim.argmax(axis=1) == np.arange(n)).mean()
               + (sim.argmax(axis=0) == np.arange(n)).mean()))
    beats_row = (sim < diag[:, None]).sum(axis=1) / (n - 1)
    beats_col = (sim < diag[None, :]).sum(axis=0) / (n - 1)
    out["mean_percentile_rank"] = float(0.5 * (beats_row.mean() + beats_col.mean()))
    out["chance_whole_fold"] = 1.0 / n
    out["chance_in_candidate_set"] = 1.0 / k

    null = np.empty(n_perm)
    for i in range(n_perm):
        p = rng.permutation(n)
        null[i] = candidate_top1(sim[:, p])
    out["null_mean_in_candidate_set"] = float(null.mean())
    out["null_sd_in_candidate_set"] = float(null.std())
    out["p_vs_permuted_pairing"] = float(
        (np.sum(null >= out["top1_in_candidate_set"]) + 1) / (n_perm + 1))
    out["n_permutations"] = int(n_perm)
    return out
