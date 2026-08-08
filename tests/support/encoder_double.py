"""One definition of the interpretability-option signature every encoder double must accept.

THE DEFECT THIS REMOVES. ``CognitiveResilienceModel.forward_with_cached_cell_emb`` takes
``batch``, ``cell_emb`` and five keyword options. Nine test classes stand in for it, and each
one that spells the signature by hand is a SECOND DEFINITION that goes stale the moment a
producer starts passing an option it does not accept. That happened on 2026-08-08: adding
``return_attention_weights=False`` to three counterfactual closures raised ``TypeError`` in
``test_counterfactuals_region_slot.py``, a file the change never touched.

It is the same shape as the args-fixture defect ``tests/support/driver_args.py`` removes, one
layer down: there a hand-copied DEST LIST, here a hand-copied SIGNATURE. The remedy is the
same one, a single definition rather than N copies kept in sync by hand.

USAGE. Inherit, and implement ``_forward_cached`` with the arguments the double actually
uses::

    class _FakeEncoder(CachedCellEmbDouble):
        def _forward_cached(self, batch, cell_emb):
            return {"attended": batch["region_pseudobulk"].sum(dim=(2, 3))}

WHY A CATCH-ALL IS RIGHT HERE AND EXPLICIT IS RIGHT ELSEWHERE. A double that IGNORES every
option, as these do, only needs to be callable with them; naming five parameters it never
reads adds noise without adding a check. A double whose test asserts on what an option DOES
should name that option explicitly instead, so a keyword the real encoder does not have still
fails loudly. ``tests/unit/ops/test_encoder_doubles_match_the_real_signature.py`` enforces
callability, which is the property that actually breaks, and permits both spellings.
"""
from __future__ import annotations

from typing import Any


class CachedCellEmbDouble:
    """Accepts every interpretability option the real encoder does, and ignores them."""

    def forward_with_cached_cell_emb(
        self,
        batch: dict,
        cell_emb: Any,
        *,
        return_hgt_attention: bool = False,
        return_pma_attention: bool = False,
        return_region_attention: bool = False,
        return_embeddings: bool = False,
        return_attention_weights: bool | None = None,
    ) -> dict:
        out = self._forward_cached(batch, cell_emb)
        # Mirror the real method's one observable response to the flag, so a caller that
        # reads the slot sees the same shape it would from the encoder.
        if return_attention_weights is False and "attention_weights" not in out:
            out["attention_weights"] = None
        return out

    def _forward_cached(self, batch: dict, cell_emb: Any) -> dict:
        raise NotImplementedError(
            f"{type(self).__name__} must implement _forward_cached(batch, cell_emb)"
        )
