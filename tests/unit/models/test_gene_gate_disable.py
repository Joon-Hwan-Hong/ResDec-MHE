"""Gate-disable flag for GeneAttentionGate and the no-gene-gate ablation wiring.

The canonical model keeps both gene gates enabled (default). The
ablation_no_gene_gate config flips them to pass-through via
model.gene_gate.enabled=false, threaded through build_model_from_config ->
CognitiveResilienceModel -> the hgt gate and the CellTransformer gate.
"""
from __future__ import annotations

import warnings

import torch
from omegaconf import OmegaConf

from src.models.components.gene_attention_gate import GeneAttentionGate
from src.models.full_model import build_model_from_config


def test_disabled_gate_is_passthrough():
    gate = GeneAttentionGate(n_cell_types=2, n_genes=3, enabled=False)
    x = torch.randn(4, 2, 3)
    assert torch.equal(gate(x), x)


def test_enabled_gate_modifies_input():
    gate = GeneAttentionGate(n_cell_types=2, n_genes=3, enabled=True)
    x = torch.randn(4, 2, 3)
    assert not torch.equal(gate(x), x)


def test_ablation_config_disables_both_gates():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cfg = OmegaConf.merge(
            OmegaConf.load("configs/default.yaml"),
            OmegaConf.load("configs/ablations/ablation_no_gene_gate.yaml"),
        )
        cfg.model.n_genes = 10
        model = build_model_from_config(cfg.model)
    assert model.hgt_gene_gate.enabled is False
    assert model.cell_transformer.gene_gate.enabled is False


def test_canonical_keeps_both_gates_enabled():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cfg = OmegaConf.load("configs/default.yaml")
        cfg.model.n_genes = 10
        model = build_model_from_config(cfg.model)
    assert model.hgt_gene_gate.enabled is True
    assert model.cell_transformer.gene_gate.enabled is True
