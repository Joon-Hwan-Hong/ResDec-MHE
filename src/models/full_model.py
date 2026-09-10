"""
Cognitive Resilience Model - Full end-to-end architecture.

Two-branch architecture combining HGT and CellTransformer encoders with
RegionHandler, FusionLayer, PathologyEncoder, PathologyStratifiedAttention,
and prediction heads to predict cognitive resilience from multi-modal inputs.

Data flow:
    region_pseudobulk [B, n_regions, 31, G] -> GeneAttentionGate_HGT -> Linear(G, d)
        -> RegionHandler -> pooled [B, 31, d] + region_context [B, d]
        -> HGTEncoderTensor -> hgt_emb [B, 31, d]
    cell_data [total_cells, G] + cell_offsets [B, 32] -> CellTransformer -> cell_emb [B, 31, d]

    [hgt_emb, cell_emb] -> FusionLayer -> fused [B, 31, d_fused]
    [pathology, region_context] -> PathologyEncoder -> path_emb [B, d_cond]
    [fused, path_emb] -> PathologyStratifiedAttention -> attended [B, d_fused] + weights
    attended -> PredictionHead -> mean [B, 1] (+ std [B, 1] if Bayesian)

Expected Input Format:
    This model expects data from collate_for_hgt_multiregion() which provides:
    - region_pseudobulk: [B, n_regions, n_cell_types, n_genes]
    - region_mask: [B, n_regions]
    - ccc_edge_index: [2, E_total] flat edge indices
    - ccc_edge_type: [E_total] edge type indices
    - ccc_edge_attr: [E_total, 1] edge attributes
    - cell_data: [total_cells, n_genes] concatenated cell expressions
    - cell_offsets: [B, n_cell_types + 1] cumulative offsets
    - pathology, etc.

    For single-region data, use pseudobulk [B, n_cell_types, n_genes] which will
    be automatically expanded to region format.
"""

import warnings
from typing import Optional

import torch
import logging
import torch.nn as nn
from pyro.nn import PyroModule

from src.data.constants import CELL_TYPE_ORDER, ALL_EDGE_TYPES, N_REGIONS, PFC_REGION_IDX
from src.models.branches import CellTransformer
from src.models.branches.hgt_encoder_tensor import HGTEncoderTensor
from src.models.components import GeneAttentionGate, RegionHandler
from src.models.fusion import FusionLayer, PathologyEncoder, PathologyStratifiedAttention
from src.models.fusion.blood_tokens import BloodPlatformTokens
from src.models.fusion.cross_attention_fusion import CrossAttentionFusionLayer
from src.models.fusion.normalized_concat_fusion import NormalizedConcatFusionLayer
from src.models.heads import BayesianPredictionHead, DeterministicPredictionHead

logger = logging.getLogger(__name__)


class CognitiveResilienceModel(PyroModule):
    """
    Full end-to-end model for cognitive resilience prediction.

    Two-branch architecture:
    - HGT branch: GeneAttentionGate → Linear → RegionHandler → HGTEncoderTensor
    - CellTransformer: GeneAttentionGate → SetTransformer → cell-level embeddings

    These are fused and processed through pathology-conditioned attention
    to produce a final cognition prediction.

    Args:
        n_genes: Number of input genes
        n_cell_types: Number of cell types (default: 31)
        d_embed: Embedding dimension for all branches
        d_fused: Fused representation dimension
        d_cond: Pathology conditioning dimension
        n_regions: Number of brain regions (default: 6)
        n_hgt_layers: Number of HGT layers (default: 3)
        n_hgt_heads: Number of HGT attention heads (default: 4)
        n_cell_transformer_heads: Number of Set Transformer attention heads (default: 4).
            Independent from n_hgt_heads — HGT heads attend over graph edges while
            Set Transformer heads attend over cells within a type.
        n_isab_layers: Number of ISAB layers in CellTransformer (default: 2)
        n_inducing_points: Number of inducing points in ISAB (default: 32)
        n_attention_heads: Number of attention heads in PathologyStratifiedAttention (default: 4)
        use_bayesian_head: Whether to use Bayesian prediction head (default: True)
        d_head_hidden: Hidden dimension in prediction head (default: 64)
        dropout: Dropout probability (default: 0.1)
        node_types: Cell type names (default: from constants)
        edge_categories: Edge type names (default: from constants)

    Forward inputs (collate_for_hgt_multiregion format):
        region_pseudobulk: [B, n_regions, n_cell_types, n_genes] OR
        pseudobulk: [B, n_cell_types, n_genes] (single-region, auto-expanded)
        region_mask: [B, n_regions]
        ccc_edge_index: [2, E_total] flat edge indices
        ccc_edge_type: [E_total] edge type indices
        ccc_edge_attr: [E_total, 1] edge attributes
        cell_data: [total_cells, n_genes] concatenated cell expressions
        cell_offsets: [B, n_cell_types + 1] cumulative offsets
        cell_type_mask: [B, n_cell_types] (optional, for masking missing cell types)
        pathology: [B, 3]
        cognition: [B, 1] (optional, for training)

    Forward outputs:
        dict with 'mean', 'std' (if Bayesian), 'attention_weights',
        and optionally 'hgt_attention' if return_hgt_attention=True
    """

    def __init__(
        self,
        n_genes: int,
        n_cell_types: int = 31,
        d_embed: int = 128,
        d_fused: int = 128,
        d_cond: int = 64,
        n_regions: int = 6,
        n_hgt_layers: int = 3,
        n_hgt_heads: int = 4,
        n_cell_transformer_heads: int = 4,
        n_isab_layers: int = 2,
        n_inducing_points: int = 32,
        n_attention_heads: int = 4,
        use_bayesian_head: bool = True,
        d_head_hidden: int = 64,
        dropout: float = 0.1,
        n_pathology_features: int = 3,
        n_pma_seeds: int = 1,
        node_types: Optional[list[str]] = None,
        edge_categories: Optional[list[str]] = None,
        use_hgt_encoder: bool = True,
        use_cell_transformer: bool = True,
        use_pathology_attention: bool = True,
        condition_on_cell_type: bool = True,
        use_gradient_checkpointing: bool = False,
        use_torch_compile: bool = False,
        target_mean: float = 0.0,
        fusion_type: str = "concat",
        fusion_n_heads: int = 4,
        return_attention_in_training: bool = False,
        gene_gate_enabled: bool = True,
        blood_token_layout=None,
    ):
        super().__init__("cognitive_resilience_model")

        # Validate inputs
        if n_genes <= 0:
            raise ValueError(f"n_genes must be positive, got {n_genes}")
        if n_cell_types <= 0:
            raise ValueError(f"n_cell_types must be positive, got {n_cell_types}")
        if d_embed <= 0:
            raise ValueError(f"d_embed must be positive, got {d_embed}")
        if d_fused <= 0:
            raise ValueError(f"d_fused must be positive, got {d_fused}")
        if d_cond <= 0:
            raise ValueError(f"d_cond must be positive, got {d_cond}")
        if d_fused % n_attention_heads != 0:
            raise ValueError(
                f"d_fused ({d_fused}) must be divisible by n_attention_heads ({n_attention_heads})"
            )

        # Store configuration
        self.n_genes = n_genes
        self.n_cell_types = n_cell_types
        self.d_embed = d_embed
        self.d_fused = d_fused
        self.d_cond = d_cond
        self.n_regions = n_regions
        self.use_bayesian_head = use_bayesian_head
        self.n_pma_seeds = n_pma_seeds
        self.use_hgt_encoder = use_hgt_encoder
        self.use_cell_transformer = use_cell_transformer
        self.use_pathology_attention = use_pathology_attention
        self.use_gradient_checkpointing = use_gradient_checkpointing
        # When True, override the eval-only attention extraction so
        # attention_weights are returned during training too, and flip
        # PathologyStratifiedAttention into its in-graph mode so attention is
        # differentiable. Required for any training loss term computed on
        # attention weights. Default False preserves canonical behavior (SDPA
        # + detached attention extraction).
        self.return_attention_in_training = bool(return_attention_in_training)

        disabled = [name for name, on in [
            ("hgt_encoder", use_hgt_encoder),
            ("cell_transformer", use_cell_transformer),
        ] if not on]
        if disabled:
            logger.warning("Branch ablation: disabled branches = %s", disabled)

        # Node and edge type configuration
        self.node_types = node_types if node_types is not None else list(CELL_TYPE_ORDER)
        self.edge_categories = edge_categories if edge_categories is not None else list(ALL_EDGE_TYPES)

        # HGT input pipeline: GeneAttentionGate → Linear → RegionHandler → HGT
        # Gene attention gate + linear projection from gene space to embedding space
        self.hgt_gene_gate = GeneAttentionGate(
            n_cell_types=n_cell_types,
            n_genes=n_genes,
            enabled=gene_gate_enabled,
        )
        self.hgt_input_proj = nn.Linear(n_genes, d_embed)

        # Region Handler (pools across regions)
        self.region_handler = RegionHandler(
            d_model=d_embed,
            n_regions=n_regions,
        )

        # Branch 2: HGT Encoder (cell-cell communication) - tensor-native version
        # HGT takes encoded pseudobulk embeddings as node features
        # Uses HGTEncoderTensor for batched tensor operations (no dict round-trip)
        self.hgt_encoder = HGTEncoderTensor(
            d_input=d_embed,  # Takes encoded embeddings, not raw genes
            d_hidden=d_embed,
            d_output=d_embed,
            n_heads=n_hgt_heads,
            n_layers=n_hgt_layers,
            n_node_types=n_cell_types,
            n_edge_types=len(self.edge_categories),
            edge_dim=1,  # LIANA magnitude scores
            dropout=dropout,
            use_gradient_checkpointing=use_gradient_checkpointing,
        )

        # Branch 2: Cell Transformer (cell-level heterogeneity)
        # CellTransformer has its own GeneAttentionGate internally.
        self.cell_transformer = CellTransformer(
            n_genes=n_genes,
            n_cell_types=n_cell_types,
            d_model=d_embed,
            n_heads=n_cell_transformer_heads,
            n_isab_layers=n_isab_layers,
            n_inducing=n_inducing_points,
            n_pma_seeds=n_pma_seeds,
            dropout=dropout,
            use_gradient_checkpointing=use_gradient_checkpointing,
            condition_on_cell_type=condition_on_cell_type,
            gene_gate_enabled=gene_gate_enabled,
        )

        # Fusion Layer
        #
        # Ablation seam map (for component-ablation experiments):
        #   - Fusion concat-vs-cross-attention is a pure config flip via
        #     fusion_type (fusion.type): cross_attention/crossfuse/crossfuse_blend
        #     route to CrossAttentionFusionLayer, concat_normalized to
        #     NormalizedConcatFusionLayer, otherwise the plain FusionLayer.
        #   - A no-HGT ablation (use_hgt_encoder=False) zeroes hgt_emb but does
        #     NOT remove region_context: RegionHandler runs unconditionally in
        #     the forward HGT-input pipeline and feeds PathologyEncoder
        #     regardless of use_hgt_encoder. Such an ablation must therefore
        #     supply a region_context substitute (zeros or a learned constant),
        #     not rely on the flag alone.
        #   - FiLM and the differential / cross-stage attention switches are
        #     head-only (resdec_head.use_film, etc.); removing FiLM does not
        #     touch this encoder.
        _xattn_types = {"cross_attention": "standard", "crossfuse": "reverse", "crossfuse_blend": "blend"}
        if fusion_type in _xattn_types:
            self.fusion_layer = CrossAttentionFusionLayer(
                d_embed=d_embed,
                d_fused=d_fused,
                n_cell_types=n_cell_types,
                n_heads=fusion_n_heads,
                dropout=dropout,
                n_pma_seeds=n_pma_seeds,
                attention_mode=_xattn_types[fusion_type],
            )
        elif fusion_type == "concat_normalized":
            self.fusion_layer = NormalizedConcatFusionLayer(
                d_embed=d_embed,
                d_fused=d_fused,
                n_cell_types=n_cell_types,
                dropout=dropout,
                n_pma_seeds=n_pma_seeds,
            )
        else:
            self.fusion_layer = FusionLayer(
                d_embed=d_embed,
                d_fused=d_fused,
                n_cell_types=n_cell_types,
                dropout=dropout,
                n_pma_seeds=n_pma_seeds,
            )

        # Ante-mortem blood as extra key-value tokens inside the fusion attention.
        #
        # WHY THIS IS A SEAM THE FOUR MEASURED ONES DO NOT COVER. FiLM scales the FINISHED attended
        # vector, so no cell type can read a donor's blood while its own representation forms. A
        # platform token on the key-value side is read by all 31 cell-type queries during fusion,
        # and its missingness bit becomes an attention mask rather than a value, so a donor missing
        # a platform attends over what they have instead of being placed at the cohort centre.
        #
        # It is refused outside cross-attention fusion because the concat and plain fusion layers
        # have no key-value set to add a token to; enabling it there would build the tokens, put
        # them in the checkpoint and never let them reach the computation.
        self.blood_tokens = None
        self.blood_block_width = None
        if blood_token_layout is not None:
            if fusion_type not in _xattn_types:
                raise ValueError(
                    f"blood tokens need a cross-attention fusion layer to sit in; fusion.type is "
                    f"{fusion_type!r}, which has no key-value set. Set fusion.type to one of "
                    f"{sorted(_xattn_types)} or disable model.blood_tokens.")
            self.blood_tokens = BloodPlatformTokens(
                platforms=blood_token_layout.platforms,
                slices=blood_token_layout.slices,
                bit_index=blood_token_layout.bit_index,
                d_embed=d_embed,
            )
            self.blood_block_width = int(blood_token_layout.width)

        # Pathology Encoder (combines pathology with region context)
        self.pathology_encoder = PathologyEncoder(
            n_pathology_features=n_pathology_features,
            d_region=d_embed,
            d_cond=d_cond,
            dropout=dropout,
        )

        # Pathology-Stratified Attention
        self.pathology_attention = PathologyStratifiedAttention(
            d_fused=d_fused,
            d_cond=d_cond,
            n_heads=n_attention_heads,
            n_cell_types=n_cell_types,
        )
        # Wire the in-graph attention path when the encoder-level flag is set.
        if self.return_attention_in_training:
            self.pathology_attention.compute_attention_with_grad = True

        # Prediction Head (Bayesian or Deterministic)
        if use_bayesian_head:
            self.prediction_head = BayesianPredictionHead(
                d_input=d_fused,
                d_hidden=d_head_hidden,
                target_mean=target_mean,
            )
        else:
            self.prediction_head = DeterministicPredictionHead(
                d_input=d_fused,
                d_hidden=d_head_hidden,
                dropout=dropout,
            )

        # torch.compile fuses Linear+LN+GELU+Dropout into fewer CUDA kernels.
        # BayesianPredictionHead uses pyro.sample which is incompatible.
        # hgt_encoder excluded: scatter_add produces symbolic strides that
        # trip an Inductor codegen assertion (even with dynamic=True).
        # cell_transformer uses dynamic=True: total_cells varies per batch.
        # cache_size_limit raised from 8 to 64: DDP with variable shapes can
        # exhaust the default 8-entry cache, triggering excessive recompilation.
        self.use_torch_compile = use_torch_compile
        if use_torch_compile:
            import torch._dynamo.config
            torch._dynamo.config.cache_size_limit = 64
            self.hgt_input_proj = torch.compile(self.hgt_input_proj)
            self.fusion_layer = torch.compile(self.fusion_layer)
            self.pathology_encoder = torch.compile(self.pathology_encoder)
            self.cell_transformer = torch.compile(self.cell_transformer, dynamic=True)
            if not use_bayesian_head:
                self.prediction_head = torch.compile(self.prediction_head)

    def _encode_hgt_input_per_region(
        self,
        region_pseudobulk: torch.Tensor,  # [B, n_regions, n_cell_types, n_genes]
        region_mask: Optional[torch.Tensor] = None,  # [B, n_regions]
    ) -> torch.Tensor:
        """
        Apply GeneAttentionGate + Linear projection to each region independently.

        Replaces PseudobulkEncoder. The gate learns cell-type-specific gene
        importance, and the linear layer projects from gene space to d_embed.

        When region_mask is provided, only encodes regions that are active in
        at least one sample (avoids wasting compute on zero-filled regions).
        For single-region subjects this means encoding B instead of B*6 samples.

        Per-(region, cell_type) masking is deliberately NOT applied here. The
        per-region pseudobulk produced upstream omits a per-region
        cell_type_mask / cell_counts, so within an active region this path
        cannot distinguish "no cells of this (region, type)" from "cells
        present with zero mean expression"; both arrive as a zero gene vector
        and are encoded identically. This is asymmetric with the global
        single-region pseudobulk path, which does carry cell_type_mask. The
        asymmetry is accepted because regions are pooled by presence only and
        the canonical headline rests on the global pseudobulk path (most
        subjects are single-region PFC). region_mask still gates whole
        inactive regions to zero embeddings below.

        Returns:
            [B, n_regions, n_cell_types, d_embed]
        """
        B, R, C, G = region_pseudobulk.shape

        if region_mask is not None:
            # Only encode regions active in ANY sample in the batch
            active_regions = region_mask.any(dim=0)  # [R]
            if not active_regions.all():
                active_indices = active_regions.nonzero(as_tuple=True)[0]
                active_data = region_pseudobulk[:, active_indices]  # [B, n_active, C, G]
                n_active = active_indices.size(0)

                flat = active_data.reshape(B * n_active, C, G)
                gated = self.hgt_gene_gate(flat)          # [B*n_active, C, G]
                projected = self.hgt_input_proj(gated)    # [B*n_active, C, d_embed]
                projected = projected.view(B, n_active, C, self.d_embed)

                # Reconstruct full-sized tensor with zeros for inactive regions
                encoded = torch.zeros(
                    B, R, C, self.d_embed,
                    device=region_pseudobulk.device, dtype=projected.dtype,
                )
                encoded[:, active_indices] = projected
                return encoded

        # Default: encode all regions
        flat = region_pseudobulk.view(B * R, C, G)
        gated = self.hgt_gene_gate(flat)          # [B*R, C, G]
        projected = self.hgt_input_proj(gated)    # [B*R, C, d_embed]
        return projected.view(B, R, C, self.d_embed)

    def forward(
        self,
        # Multi-region format (from collate_for_hgt_multiregion)
        region_pseudobulk: Optional[torch.Tensor] = None,  # [B, n_regions, n_cell_types, n_genes]
        region_mask: Optional[torch.Tensor] = None,        # [B, n_regions]
        # Single-region fallback
        pseudobulk: Optional[torch.Tensor] = None,         # [B, n_cell_types, n_genes]
        # CCC edge tensors (from collate)
        ccc_edge_index: Optional[torch.Tensor] = None,     # [2, E_total] flat
        ccc_edge_type: Optional[torch.Tensor] = None,      # [E_total]
        ccc_edge_attr: Optional[torch.Tensor] = None,      # [E_total, 1]
        # Cell-level inputs (flat format)
        cell_data: Optional[torch.Tensor] = None,          # [total_cells, n_genes]
        cell_offsets: Optional[torch.Tensor] = None,        # [B, n_types + 1]
        cell_type_mask: Optional[torch.Tensor] = None,     # [B, n_cell_types] (optional)
        # Pathology and target
        pathology: Optional[torch.Tensor] = None,          # [B, 3]
        cognition: Optional[torch.Tensor] = None,          # [B, 1] for training
        # Ante-mortem blood block, [B, block_width], when the model was built with blood tokens
        blood_block: Optional[torch.Tensor] = None,
        # Interpretability options
        return_hgt_attention: bool = False,
        return_pma_attention: bool = False,
        return_region_attention: bool = False,
        return_embeddings: bool = False,
    ) -> dict[str, torch.Tensor]:
        """
        Forward pass through the full model.

        Supports two input formats:
        1. Multi-region (preferred): region_pseudobulk [B, R, C, G] + region_mask
        2. Single-region (fallback): pseudobulk [B, C, G] (auto-expanded to region format)

        HGT receives batched edge tensors from the collate function.

        Args:
            region_pseudobulk: [B, n_regions, n_cell_types, n_genes] regional pseudobulk
            region_mask: [B, n_regions] bool mask for available regions
            pseudobulk: [B, n_cell_types, n_genes] single-region fallback
            ccc_edge_index: [2, E_total] flat edge indices
            ccc_edge_type: [E_total] edge type indices
            ccc_edge_attr: [E_total, 1] edge attributes
            cell_data: [total_cells, n_genes] concatenated cell expressions
            cell_offsets: [B, n_types + 1] cumulative offsets into cell_data
            cell_type_mask: [B, n_cell_types] optional mask for missing cell types.
                Only affects PathologyStratifiedAttention (masked types get -inf scores
                before softmax). HGT and CellTransformer still process all 31 types:
                HGT needs all node types for correct message-passing topology, and
                CellTransformer already handles empty types via zero cell counts
                (producing zero embeddings).
            pathology: [B, 3] pathology features (amyloid, tau, global)
            cognition: [B, 1] target cognition scores (optional, for training)
            return_hgt_attention: Whether to return HGT attention weights (for interpretability)
            return_pma_attention: Whether to return PMA cell-level attention (for interpretability)
            return_region_attention: Whether to return region-level attention weights
            return_embeddings: Whether to return intermediate embeddings dict

        Returns:
            dict with keys:
                - 'mean': [B, 1] predicted cognition
                - 'std': [B, 1] uncertainty (only if use_bayesian_head)
                - 'attention_weights': [B, n_heads, n_cell_types] pathology attention
                - 'hgt_attention': List of attention dicts per layer (if return_hgt_attention)
                - 'pma_attention': [B, n_cell_types, n_heads, n_seeds, max_cells] tensor (if return_pma_attention)
                - 'region_attention': [B, n_regions] normalized region weights (if return_region_attention)
                - 'embeddings': dict of branch/fused/attended embeddings (if return_embeddings)
        """
        # 2-line dispatch through the new public boundary so callers (e.g. the
        # counterfactual orchestrator) can cache the cell branch via
        # `compute_cell_emb_only` and reuse it across many region_pseudobulk
        # perturbations via `forward_with_cached_cell_emb`. The behavior of
        # `forward()` is unchanged: the cell branch is computed once, then the
        # remainder of the pipeline runs identically to the previous inline
        # implementation. See those methods for the full data flow.
        batch = {
            "region_pseudobulk": region_pseudobulk,
            "region_mask": region_mask,
            "pseudobulk": pseudobulk,
            "ccc_edge_index": ccc_edge_index,
            "ccc_edge_type": ccc_edge_type,
            "ccc_edge_attr": ccc_edge_attr,
            "cell_data": cell_data,
            "cell_offsets": cell_offsets,
            "cell_type_mask": cell_type_mask,
            "pathology": pathology,
            "cognition": cognition,
            "blood_block": blood_block,
        }
        cell_emb = self.compute_cell_emb_only(batch)
        return self.forward_with_cached_cell_emb(
            batch,
            cell_emb,
            return_hgt_attention=return_hgt_attention,
            return_pma_attention=return_pma_attention,
            return_region_attention=return_region_attention,
            return_embeddings=return_embeddings,
        )

    def _blood_tokens_for(
        self, blood_block: Optional[torch.Tensor]
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Turn the donor's ante-mortem block into tokens, or refuse to run without it.

        A SILENT DROP HERE WOULD BE A DIFFERENT MODEL SCORING THE SAME CHECKPOINT. Every scoring,
        occlusion and re-inference driver reaches the encoder through
        ``forward_with_cached_cell_emb`` with a batch dict it assembled itself. If a model built
        with blood tokens computed without them whenever the block happened to be absent from that
        dict, the resulting predictions would belong to neither the arm nor its control, and nothing
        in the output would say so. So the block is required, and a block handed to a model that has
        no tokens is refused for the mirror-image reason.
        """
        if self.blood_tokens is None:
            if blood_block is not None:
                raise ValueError(
                    "a blood block was passed to a model built WITHOUT blood tokens, so it would "
                    "be ignored. Build the model from a config with model.blood_tokens.enabled, "
                    "or stop passing the block.")
            return None, None
        if blood_block is None:
            raise ValueError(
                "this model was built WITH blood tokens and no blood block reached the encoder. "
                "Dropping the tokens silently would score this checkpoint with a different model "
                "than the one that was trained. Pass blood_block= to forward(), or put it in the "
                "batch dict under 'blood_block' for the cached-cell-embedding path.")
        # EXACT width, not merely wide enough. The block reaches the encoder as the tail of the
        # metadata vector, so a d_metadata set to more than the 8 deployed fields plus this block's
        # width would hand over extra columns that no platform's slice reads, and the arm would
        # train on a block quietly narrower than the one the config declares.
        if blood_block.shape[-1] != self.blood_block_width:
            raise ValueError(
                f"the blood block is {blood_block.shape[-1]} wide and this model's layout describes "
                f"{self.blood_block_width}. Check that resdec_head.d_metadata equals the deployed "
                f"metadata field count plus {self.blood_block_width}.")
        return self.blood_tokens(blood_block)

    def compute_cell_emb_only(
        self,
        batch: dict,
    ) -> torch.Tensor:
        """Compute the CellTransformer cell-branch embedding only.

        Returns the same `cell_emb` tensor that `forward()` would compute
        internally before fusion. The cell branch consumes only `cell_data`
        and `cell_offsets`; it is independent of `region_pseudobulk`,
        `region_mask`, `pathology`, and `cell_type_mask`. This boundary lets
        callers (e.g. the counterfactual orchestrator) cache the embedding
        once per subject and reuse it across many region_pseudobulk
        perturbations via `forward_with_cached_cell_emb`.

        Mirrors the cell-branch portion of `forward()` exactly, including
        the gradient-checkpointing branch and the use_cell_transformer=False
        zero-tensor fallback. Always uses `return_attention=False`; if a
        caller needs PMA attention they should use the regular `forward()`
        (which re-runs the cell branch with `return_attention=True` via
        `forward_with_cached_cell_emb` when requested).

        Args:
            batch: dict containing at minimum `cell_data` and `cell_offsets`.
                Other fields (region_pseudobulk, pathology, etc.) are
                ignored — only the inputs the cell branch consumes matter.
                The dict must also let us infer batch size and device:
                we read this from `cell_offsets[:, 0]` (always present).

        Returns:
            cell_emb: [B, n_cell_types, n_pma_seeds * d_embed] tensor.
        """
        cell_data = batch.get("cell_data")
        cell_offsets = batch.get("cell_offsets")
        if cell_data is None or cell_offsets is None:
            raise ValueError(
                "compute_cell_emb_only requires batch['cell_data'] and "
                "batch['cell_offsets'] (matching the canonical collate output)"
            )
        B = cell_offsets.shape[0]
        device = cell_data.device

        if self.use_cell_transformer:
            if self.use_gradient_checkpointing and self.training:
                cell_emb, _ = torch.utils.checkpoint.checkpoint(
                    self.cell_transformer,
                    cell_data, cell_offsets,
                    use_reentrant=False,
                    return_attention=False,
                )
            else:
                cell_emb, _ = self.cell_transformer(
                    cell_data, cell_offsets,
                    return_attention=False,
                )
        else:
            cell_emb = torch.zeros(
                B, self.n_cell_types, self.n_pma_seeds * self.d_embed,
                device=device,
            )
        return cell_emb

    def forward_with_cached_cell_emb(
        self,
        batch: dict,
        cell_emb: torch.Tensor,
        # Interpretability options (mirror forward())
        return_hgt_attention: bool = False,
        return_pma_attention: bool = False,
        return_region_attention: bool = False,
        return_embeddings: bool = False,
        return_attention_weights: bool | None = None,
    ) -> dict[str, torch.Tensor]:
        """Forward pass given a precomputed cell-branch embedding.

        Equivalent to `forward(**batch, return_*=...)` except that the cell
        branch is not recomputed; instead the caller-supplied `cell_emb` is
        used directly. The caller MUST guarantee `cell_emb` was computed
        from a batch with the same `cell_data`/`cell_offsets` as `batch`
        (these are the only fields the cell branch consumes). All other
        fields may differ — this is precisely what enables CF-style reuse.

        When `return_pma_attention=True` the cell branch is re-run with
        `return_attention=True` to recover the PMA attention tensor; in
        eval mode this is deterministic and matches `forward()`'s output.
        In training mode (non-canonical path for interpretability), the
        re-run consumes additional dropout RNG and is NOT bit-identical;
        this matches expected interpretability semantics.

        Because that re-run computes the cell branch a second time (once in
        `compute_cell_emb_only`, once here for the attention), this cached
        path is wasteful when only PMA attention is needed. The clean fix is
        to have `compute_cell_emb_only` optionally return the PMA attention so
        the branch runs once. Until then, use the cached path with
        `return_pma_attention=True` only when the cached embedding is being
        reused across many region perturbations and the per-call attention
        is also needed.

        Args:
            batch: same dict-of-tensors as forward() consumes (region_*,
                cell_*, pathology, etc.).
            cell_emb: [B, n_cell_types, n_pma_seeds * d_embed] tensor from
                `compute_cell_emb_only` (or any equivalent computation).
            return_hgt_attention, return_pma_attention,
                return_region_attention, return_embeddings: see forward().
            return_attention_weights: opt out of the pathology-attention weight
                recovery. ``None`` (the default) applies the eval-mode rule, so
                every caller that does not pass it keeps the weights it reads
                today. ``False`` skips the Q-K einsum and softmax that SDPA does
                not return, and puts ``None`` in the ``attention_weights`` slot;
                ``attended`` and the prediction are unaffected, since neither is
                derived from those weights on the SDPA path.

        Returns:
            Same dict shape as forward().
        """
        # Pull tensors from the batch dict
        region_pseudobulk = batch.get("region_pseudobulk")
        region_mask = batch.get("region_mask")
        pseudobulk = batch.get("pseudobulk")
        ccc_edge_index = batch.get("ccc_edge_index")
        ccc_edge_type = batch.get("ccc_edge_type")
        ccc_edge_attr = batch.get("ccc_edge_attr")
        cell_data = batch.get("cell_data")
        cell_offsets = batch.get("cell_offsets")
        cell_type_mask = batch.get("cell_type_mask")
        pathology = batch.get("pathology")
        cognition = batch.get("cognition")
        blood_kv, blood_mask = self._blood_tokens_for(batch.get("blood_block"))

        # ─────────────────────────────────────────────────────────────────────
        # Handle single-region vs multi-region input (mirrors forward())
        # ─────────────────────────────────────────────────────────────────────
        if region_pseudobulk is not None:
            B = region_pseudobulk.size(0)
            device = region_pseudobulk.device
            if region_mask is None:
                region_mask = torch.ones(B, self.n_regions, dtype=torch.bool, device=device)
        elif pseudobulk is not None:
            B = pseudobulk.size(0)
            device = pseudobulk.device
            region_pseudobulk = torch.zeros(
                B, self.n_regions, self.n_cell_types, self.n_genes,
                device=device, dtype=pseudobulk.dtype,
            )
            region_pseudobulk[:, PFC_REGION_IDX, :, :] = pseudobulk
            region_mask = torch.zeros(B, self.n_regions, dtype=torch.bool, device=device)
            region_mask[:, PFC_REGION_IDX] = True
        else:
            raise ValueError("Must provide either region_pseudobulk or pseudobulk")

        # Validate optional cell_type_mask shape early (mirrors forward())
        if cell_type_mask is not None and cell_type_mask.shape != (B, self.n_cell_types):
            raise ValueError(
                f"cell_type_mask shape must be [{B}, {self.n_cell_types}], "
                f"got {list(cell_type_mask.shape)}"
            )

        if cell_data is None or cell_offsets is None:
            raise ValueError(
                "Must provide (cell_data, cell_offsets) — "
                "check collate function output"
            )
        if pathology is None:
            raise ValueError("pathology tensor is required but got None — check collate function output")

        # ─────────────────────────────────────────────────────────────────────
        # Branch 1: HGT input pipeline + region handling + HGT encoding
        # ─────────────────────────────────────────────────────────────────────
        region_encoded = self._encode_hgt_input_per_region(region_pseudobulk, region_mask)
        hgt_node_features, region_context, region_attn = self.region_handler(region_encoded, region_mask)

        hgt_attention = None
        if self.use_hgt_encoder:
            if ccc_edge_index is None:
                ccc_edge_index = torch.zeros(2, 0, dtype=torch.long, device=device)
                ccc_edge_type = torch.zeros(0, dtype=torch.long, device=device)
                ccc_edge_attr = torch.zeros(0, 1, device=device)

            hgt_result = self.hgt_encoder(
                hgt_node_features, ccc_edge_index, ccc_edge_type, ccc_edge_attr,
                return_attention=return_hgt_attention,
            )
            if return_hgt_attention:
                hgt_emb, hgt_attention = hgt_result
            else:
                hgt_emb = hgt_result
        else:
            hgt_emb = torch.zeros(B, self.n_cell_types, self.d_embed, device=device)

        # ─────────────────────────────────────────────────────────────────────
        # Branch 2: cell branch is precomputed (cached). Recover pma_attention
        # only if explicitly requested.
        # ─────────────────────────────────────────────────────────────────────
        pma_attention = None
        if return_pma_attention and self.use_cell_transformer:
            # Re-run cell branch ONLY for the attention tensor; cell_emb is
            # already cached. Eval-mode: deterministic, bit-identical to a
            # single forward() call. Training-mode (interpretability): may
            # differ in dropout RNG; matches expected interp semantics.
            _, pma_attention = self.cell_transformer(
                cell_data, cell_offsets, return_attention=True,
            )

        # ─────────────────────────────────────────────────────────────────────
        # Fusion: combine HGT + Cell branches
        # ─────────────────────────────────────────────────────────────────────
        # The extra-token arguments are passed ONLY when this model has blood tokens, because the
        # concat and plain fusion layers have no such parameters and a keyword they do not take is
        # a TypeError rather than a silent no-op.
        if self.use_gradient_checkpointing and self.training:
            fused = (
                torch.utils.checkpoint.checkpoint(
                    self.fusion_layer, hgt_emb, cell_emb, use_reentrant=False)
                if self.blood_tokens is None else
                torch.utils.checkpoint.checkpoint(
                    self.fusion_layer, hgt_emb, cell_emb, blood_kv, blood_mask,
                    use_reentrant=False)
            )
        elif self.blood_tokens is None:
            fused = self.fusion_layer(hgt_emb, cell_emb)
        else:
            fused = self.fusion_layer(
                hgt_emb, cell_emb, extra_kv=blood_kv, extra_mask=blood_mask)

        # ─────────────────────────────────────────────────────────────────────
        # Pathology encoding with region context
        # ─────────────────────────────────────────────────────────────────────
        path_emb = self.pathology_encoder(pathology, region_context)

        # ─────────────────────────────────────────────────────────────────────
        # Pathology-stratified attention over cell types (or mean pooling)
        # ─────────────────────────────────────────────────────────────────────
        if self.use_pathology_attention:
            attended, attention_weights = self.pathology_attention(
                fused, path_emb, cell_type_mask=cell_type_mask,
                return_attention_weights=self._want_attention_weights(
                    return_attention_weights
                ),
            )
        else:
            if cell_type_mask is not None:
                mask = cell_type_mask.unsqueeze(-1).float()
                attended = (fused * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            else:
                attended = fused.mean(dim=1)
            attention_weights = None

        # ─────────────────────────────────────────────────────────────────────
        # Output assembly + prediction
        # ─────────────────────────────────────────────────────────────────────
        output = {'attention_weights': attention_weights, 'attended': attended}

        if return_hgt_attention and hgt_attention is not None:
            output['hgt_attention'] = hgt_attention

        if return_pma_attention and pma_attention is not None:
            output['pma_attention'] = pma_attention

        if return_region_attention:
            output['region_attention'] = region_attn

        if return_embeddings:
            output['embeddings'] = {
                'hgt': hgt_emb,
                'cell': cell_emb,
                'fused': fused,
                'attended': attended,
            }

        if self.use_bayesian_head:
            mean, std = self.prediction_head(attended, cognition)
            output['mean'] = mean
            output['std'] = std
        else:
            mean = self.prediction_head(attended)
            output['mean'] = mean

        return output

    def forward_fusion_only(
        self,
        region_pseudobulk=None,
        region_mask=None,
        pseudobulk=None,
        ccc_edge_index=None,
        ccc_edge_type=None,
        ccc_edge_attr=None,
        cell_data=None,
        cell_offsets=None,
        cell_type_mask=None,
        pathology=None,
        blood_block=None,
    ) -> dict[str, torch.Tensor]:
        """Run encoder branches + fusion + pathology encoding, stop before attention.

        The prefix :meth:`forward_encoder_only` shares, exposed as its own entry
        point for callers that need the two attention INPUTS rather than the
        attended vector. Two things they get from it: the fused cell-type
        embeddings a caller would otherwise have to obtain by re-running the
        branches, and a seam at which the branch compute can be placed under
        ``torch.no_grad`` while attention alone stays in the autograd graph
        (attribution on the attention weights never differentiates the branches,
        and their activation graph is the dominant memory cost of a whole-roster
        batch).

        ``cell_type_mask`` is validated but not applied and not returned: it
        conditions attention, which is the caller's to run and which the caller
        already holds the mask for.

        Returns:
            dict with 'fused' [B, n_cell_types, d_fused] and 'path_emb' [B, d_cond]
        """
        # Handle single-region vs multi-region input
        if region_pseudobulk is not None:
            B = region_pseudobulk.size(0)
            device = region_pseudobulk.device
            if region_mask is None:
                region_mask = torch.ones(B, self.n_regions, dtype=torch.bool, device=device)
        elif pseudobulk is not None:
            B = pseudobulk.size(0)
            device = pseudobulk.device
            region_pseudobulk = torch.zeros(
                B, self.n_regions, self.n_cell_types, self.n_genes,
                device=device, dtype=pseudobulk.dtype,
            )
            region_pseudobulk[:, PFC_REGION_IDX, :, :] = pseudobulk
            region_mask = torch.zeros(B, self.n_regions, dtype=torch.bool, device=device)
            region_mask[:, PFC_REGION_IDX] = True
        else:
            raise ValueError("Must provide either region_pseudobulk or pseudobulk")

        if cell_type_mask is not None and cell_type_mask.shape != (B, self.n_cell_types):
            raise ValueError(
                f"cell_type_mask shape must be [{B}, {self.n_cell_types}], "
                f"got {list(cell_type_mask.shape)}"
            )

        if cell_data is None or cell_offsets is None:
            raise ValueError(
                "Must provide (cell_data, cell_offsets)"
            )
        if pathology is None:
            raise ValueError("pathology tensor is required")

        # Branch 1: HGT input pipeline + region handling + HGT
        region_encoded = self._encode_hgt_input_per_region(region_pseudobulk, region_mask)
        hgt_node_features, region_context, _ = self.region_handler(region_encoded, region_mask)

        if self.use_hgt_encoder:
            if ccc_edge_index is None:
                ccc_edge_index = torch.zeros(2, 0, dtype=torch.long, device=device)
                ccc_edge_type = torch.zeros(0, dtype=torch.long, device=device)
                ccc_edge_attr = torch.zeros(0, 1, device=device)

            hgt_emb = self.hgt_encoder(
                hgt_node_features, ccc_edge_index, ccc_edge_type, ccc_edge_attr,
            )
        else:
            hgt_emb = torch.zeros(B, self.n_cell_types, self.d_embed, device=device)

        # Branch 2: Cell transformer
        if self.use_cell_transformer:
            cell_emb, _ = self.cell_transformer(
                cell_data, cell_offsets, return_attention=False,
            )
        else:
            cell_emb = torch.zeros(B, self.n_cell_types, self.n_pma_seeds * self.d_embed, device=device)

        # Fusion + pathology
        blood_kv, blood_mask = self._blood_tokens_for(blood_block)
        if self.blood_tokens is None:
            fused = self.fusion_layer(hgt_emb, cell_emb)
        else:
            fused = self.fusion_layer(
                hgt_emb, cell_emb, extra_kv=blood_kv, extra_mask=blood_mask)
        path_emb = self.pathology_encoder(pathology, region_context)
        return {"fused": fused, "path_emb": path_emb}

    def forward_encoder_only(
        self,
        region_pseudobulk=None,
        region_mask=None,
        pseudobulk=None,
        ccc_edge_index=None,
        ccc_edge_type=None,
        ccc_edge_attr=None,
        cell_data=None,
        cell_offsets=None,
        cell_type_mask=None,
        pathology=None,
        blood_block=None,
        return_attention_weights: bool | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run encoder branches + fusion + attention, skip prediction head.

        Used by validation to run the deterministic encoder once and reuse
        the attended vector for both predictions (via head with median weights)
        and metrics, avoiding a redundant full forward pass.

        ``return_attention_weights`` is the same opt-out
        :meth:`forward_with_cached_cell_emb` carries: ``None`` applies the
        eval-mode rule, ``False`` skips the weight recovery and leaves
        ``attended`` untouched.

        Returns:
            dict with 'attended' [B, d_fused] and 'attention_weights'
        """
        branches = self.forward_fusion_only(
            region_pseudobulk=region_pseudobulk,
            region_mask=region_mask,
            pseudobulk=pseudobulk,
            ccc_edge_index=ccc_edge_index,
            ccc_edge_type=ccc_edge_type,
            ccc_edge_attr=ccc_edge_attr,
            cell_data=cell_data,
            cell_offsets=cell_offsets,
            cell_type_mask=cell_type_mask,
            pathology=pathology,
            blood_block=blood_block,
        )
        fused = branches["fused"]
        path_emb = branches["path_emb"]
        if self.use_pathology_attention:
            attended, attention_weights = self.pathology_attention(
                fused, path_emb, cell_type_mask=cell_type_mask,
                return_attention_weights=self._want_attention_weights(
                    return_attention_weights
                ),
            )
        else:
            if cell_type_mask is not None:
                mask = cell_type_mask.unsqueeze(-1).float()
                attended = (fused * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            else:
                attended = fused.mean(dim=1)
            attention_weights = None

        return {"attended": attended, "attention_weights": attention_weights}

    def _want_attention_weights(self, requested: bool | None) -> bool:
        """Whether pathology attention should recover its discarded weight tensor.

        ``None`` means the caller expressed no preference and gets the eval-mode
        rule: weights in eval, none in training. Any other value is the caller's
        own, so a caller that reads only ``attended`` can decline the second
        einsum and softmax that SDPA leaves to be redone.

        One resolver for both entry points, so the two cannot come to disagree
        about what an unspecified request means.
        """
        return (not self.training) if requested is None else bool(requested)

    def get_region_importance(self) -> dict[str, float]:
        """
        Get region importance weights from RegionHandler.

        Returns:
            Dict mapping region name to importance weight
        """
        return self.region_handler.get_region_importance_dict()

    def get_hgt_layer_scales(self) -> dict[str, torch.Tensor]:
        """
        Get HGT LayerScale values for interpretability.

        Returns:
            Dict with 'scales' [n_layers, n_node_types], 'cell_types' list,
            and 'per_cell_type' {name: [n_layers]} mapping.
        """
        result = self.hgt_encoder.get_layer_scales()
        # Add cell type names for interpretability
        result['cell_types'] = list(self.node_types)
        scales = result['scales']
        result['per_cell_type'] = {
            ct: scales[:, idx].clone()
            for idx, ct in enumerate(self.node_types)
        }
        return result

    def num_parameters(self, trainable_only: bool = True) -> dict[str, int]:
        """
        Count parameters, total and per component.

        Args:
            trainable_only: If True, count only parameters with requires_grad.

        Returns:
            Dict with 'total' and per-component counts:
                'hgt_gene_gate', 'hgt_input_proj', 'region_handler',
                'hgt_encoder', 'cell_transformer', 'fusion_layer',
                'pathology_encoder', 'pathology_attention', 'prediction_head'.
        """
        def _count(module: nn.Module) -> int:
            return sum(
                p.numel() for p in module.parameters()
                if not trainable_only or p.requires_grad
            )

        components = {
            'hgt_gene_gate': self.hgt_gene_gate,
            'hgt_input_proj': self.hgt_input_proj,
            'region_handler': self.region_handler,
            'hgt_encoder': self.hgt_encoder,
            'cell_transformer': self.cell_transformer,
            'fusion_layer': self.fusion_layer,
            'pathology_encoder': self.pathology_encoder,
            'pathology_attention': self.pathology_attention,
            'prediction_head': self.prediction_head,
        }

        counts = {name: _count(mod) for name, mod in components.items()}
        counts['total'] = _count(self)
        return counts

    def extra_repr(self) -> str:
        return (
            f"n_genes={self.n_genes}, n_cell_types={self.n_cell_types}, "
            f"d_embed={self.d_embed}, d_fused={self.d_fused}, d_cond={self.d_cond}, "
            f"n_regions={self.n_regions}, use_bayesian_head={self.use_bayesian_head}"
        )


def _cfg_get(cfg, key, default, section_name="model"):
    """Get config value with warning when using default."""
    val = cfg.get(key)
    if val is None:
        warnings.warn(
            f"Config key '{section_name}.{key}' not found, using default={default}. "
            f"Check for typos if you expected this to be set.",
            stacklevel=3,
        )
        return default
    return val


def build_model_from_config(model_cfg, blood_token_layout=None) -> CognitiveResilienceModel:
    """Build a CognitiveResilienceModel from a config dict/DictConfig.

    Single source of truth for model construction. Used by both the
    Lightning training module and inference Predictor to ensure identical
    model architecture.

    Args:
        model_cfg: Model config section (config.model) with nested keys
            for hgt, set_transformer, pathology_attention, gene_gate,
            head, and fusion sub-configs.
        blood_token_layout: optional :class:`src.data.serum_film.BloodTokenLayout`. When omitted
            and ``model_cfg.blood_tokens.enabled`` is set, the layout is read from
            ``model_cfg.blood_tokens.path`` so every builder of this model, training, re-inference
            and interpretability alike, constructs the same submodules from the same config
            without each having to plumb the layout through itself.

    Returns:
        Configured CognitiveResilienceModel instance.
    """
    bt_cfg = model_cfg.get("blood_tokens", {}) or {}
    if blood_token_layout is None and bool(bt_cfg.get("enabled", False)):
        path = bt_cfg.get("path")
        if path is None:
            raise ValueError(
                "model.blood_tokens.enabled is set with no model.blood_tokens.path. The layout, "
                "how many platforms there are and which columns each occupies, is a property of "
                "the block's own file and is read from it rather than assumed.")
        # Local import: the layout lives with the loader that produces the block, and importing it
        # at module scope would make every model build read the data package.
        from src.data.serum_film import load_blood_token_layout
        blood_token_layout = load_blood_token_layout(path)

    head_type = model_cfg.get("head", {}).get("type", "deterministic")
    use_bayesian = head_type == "bayesian"
    use_torch_compile = model_cfg.get("use_torch_compile", False)
    fusion_cfg = model_cfg.get("fusion", {})
    # node_types and edge_categories are intentionally not configurable —
    # they are fixed to the 31 Allen ABC cell types (CELL_TYPE_ORDER) and
    # 5 CellChatDB edge categories (ALL_EDGE_TYPES) from constants.py.
    return CognitiveResilienceModel(
        n_genes=model_cfg.n_genes,
        n_cell_types=model_cfg.n_cell_types,
        d_embed=model_cfg.d_embed,
        d_fused=model_cfg.d_fused,
        d_cond=model_cfg.pathology_attention.d_cond,
        n_regions=N_REGIONS,
        n_hgt_layers=model_cfg.hgt.n_layers,
        n_hgt_heads=model_cfg.hgt.n_heads,
        n_cell_transformer_heads=_cfg_get(model_cfg.set_transformer, "n_heads", 4, "model.set_transformer"),
        n_isab_layers=model_cfg.set_transformer.n_isab_layers,
        n_inducing_points=model_cfg.set_transformer.n_inducing_points,
        n_attention_heads=model_cfg.pathology_attention.n_heads,
        use_bayesian_head=use_bayesian,
        d_head_hidden=model_cfg.head.d_hidden,
        dropout=_cfg_get(model_cfg, "dropout", 0.1, "model"),
        n_pathology_features=_cfg_get(model_cfg.pathology_attention, "n_pathology_features", 3, "model.pathology_attention"),
        n_pma_seeds=_cfg_get(model_cfg.set_transformer, "n_pma_seeds", 1, "model.set_transformer"),
        use_hgt_encoder=model_cfg.get("use_hgt_encoder", True),
        use_cell_transformer=model_cfg.get("use_cell_transformer", True),
        use_pathology_attention=model_cfg.get("use_pathology_attention", True),
        condition_on_cell_type=_cfg_get(model_cfg.set_transformer, "condition_on_cell_type", True, "model.set_transformer"),
        use_gradient_checkpointing=model_cfg.get("use_gradient_checkpointing", False),
        use_torch_compile=use_torch_compile,
        target_mean=model_cfg.head.get("target_mean", 0.0) or 0.0,
        fusion_type=fusion_cfg.get("type", "concat"),
        fusion_n_heads=fusion_cfg.get("n_heads", 4),
        return_attention_in_training=model_cfg.get("return_attention_in_training", False),
        gene_gate_enabled=model_cfg.get("gene_gate", {}).get("enabled", True),
        blood_token_layout=blood_token_layout,
    )
