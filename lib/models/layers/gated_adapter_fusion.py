"""
Gated Adapter Fusion Module (GAFM)

This module is the core contribution of GAFTrack. It adaptively fuses the
RGB and TIR search-region features output by the shared ViT-B/16 backbone.

Design rationale:
  - Gate MLP: learns per-sample, per-scene importance weights for each modality.
    A global average pool summarises each stream, the concatenated descriptor is
    passed through an MLP + softmax to produce normalised weights (w_rgb, w_tir).
    A minimum weight floor (min_weight) prevents complete modality suppression.
  - Adapter residuals (LoRA-style): two small bottleneck MLPs let the module
    project each modality's features into a shared fusion space without modifying
    the frozen backbone weights. Output layers are zero-initialised so training
    starts from the identity (pure weighted sum) and learns incrementally.
  - Final LayerNorm stabilises the fused representation.

Ablation flags:
  - use_gate=False  → equal weights (0.5 / 0.5), no gate MLP
  - use_adapter=False → skip adapter residuals, pure weighted sum
  Both flags disabled corresponds to the simple-average baseline.
"""

import torch
import torch.nn as nn


class GatedAdapterFusion(nn.Module):
    """
    GAFM: Gated Adapter Fusion Module.

    Fuses paired RGB and TIR search-region token sequences via:
      1. Gate MLP     — learns sample-adaptive modality weights
      2. Adapter MLPs — lightweight feature adaptation per modality
      3. Weighted sum + LayerNorm

    Args:
        dim (int):       token feature dimension (768 for ViT-B/16)
        reduction (int): gate MLP intermediate dimension = dim // reduction
        min_weight (float): weight floor to prevent complete modality suppression
        use_gate (bool):    enable gate MLP (ablation flag)
        use_adapter (bool): enable adapter residuals (ablation flag)
    """

    def __init__(self, dim=768, reduction=4, min_weight=0.05,
                 use_gate=True, use_adapter=True):
        super().__init__()
        self.dim = dim
        self.min_weight = min_weight
        self.use_gate = use_gate
        self.use_adapter = use_adapter

        if self.use_gate:
            # Gate MLP: (2C) → mid → 2  (softmax gives w_rgb, w_tir)
            mid = max(dim // reduction, 32)
            self.gate_fc = nn.Sequential(
                nn.Linear(dim * 2, mid),
                nn.GELU(),
                nn.Linear(mid, 2),
            )

        if self.use_adapter:
            # Bottleneck adapters for RGB and TIR streams.
            # Zero-init on output layer → training starts from identity mapping.
            bottleneck = max(dim // 12, 32)
            self.adapter_rgb = nn.Sequential(
                nn.Linear(dim, bottleneck),
                nn.GELU(),
                nn.Linear(bottleneck, dim),
            )
            self.adapter_tir = nn.Sequential(
                nn.Linear(dim, bottleneck),
                nn.GELU(),
                nn.Linear(bottleneck, dim),
            )
            # Zero-init output layers (LoRA-style: start as identity)
            nn.init.zeros_(self.adapter_rgb[-1].weight)
            nn.init.zeros_(self.adapter_rgb[-1].bias)
            nn.init.zeros_(self.adapter_tir[-1].weight)
            nn.init.zeros_(self.adapter_tir[-1].bias)

        # Final LayerNorm for stable downstream feature distribution
        self.norm = nn.LayerNorm(dim)

    def compute_gate(self, feat_rgb, feat_tir):
        """
        Compute per-sample modality weights.

        Args:
            feat_rgb: (B, N, C)  RGB search tokens
            feat_tir: (B, N, C)  TIR search tokens
        Returns:
            gate_weights: (B, 2)  [w_rgb, w_tir], sum to 1, each ≥ min_weight
        """
        if not self.use_gate:
            # Ablation: uniform 50/50 weighting
            B = feat_rgb.shape[0]
            return torch.ones(B, 2, device=feat_rgb.device) * 0.5

        # Global average pool → compact scene descriptors
        rgb_global = feat_rgb.mean(dim=1)   # (B, C)
        tir_global = feat_tir.mean(dim=1)   # (B, C)
        gate_input = torch.cat([rgb_global, tir_global], dim=-1)  # (B, 2C)
        gate_logits = self.gate_fc(gate_input)   # (B, 2)
        gate_weights = torch.softmax(gate_logits, dim=-1)

        # Clamp to [min_weight, 1-min_weight] and renormalise
        if self.min_weight > 0:
            gate_weights = torch.clamp(gate_weights, min=self.min_weight)
            gate_weights = gate_weights / gate_weights.sum(dim=-1, keepdim=True)

        return gate_weights

    def forward(self, feat_rgb, feat_tir):
        """
        Fuse RGB and TIR search-region features.

        Args:
            feat_rgb: (B, N, C)  RGB search tokens from backbone
            feat_tir: (B, N, C)  TIR search tokens from backbone
        Returns:
            fused:        (B, N, C)  fused search features
            gate_weights: (B, 2)    [w_rgb, w_tir] for logging / aux losses
        """
        gate_weights = self.compute_gate(feat_rgb, feat_tir)  # (B, 2)
        # Broadcast weights over token and channel dimensions
        w_rgb = gate_weights[:, 0:1].unsqueeze(-1)  # (B, 1, 1)
        w_tir = gate_weights[:, 1:2].unsqueeze(-1)  # (B, 1, 1)

        if self.use_adapter:
            # Residual feature adaptation (skip connection preserves original features)
            feat_rgb = feat_rgb + self.adapter_rgb(feat_rgb)
            feat_tir = feat_tir + self.adapter_tir(feat_tir)

        # Adaptive weighted fusion
        fused = w_rgb * feat_rgb + w_tir * feat_tir  # (B, N, C)
        fused = self.norm(fused)
        return fused, gate_weights
