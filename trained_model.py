from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
from torchvision import models
from transformers import GPT2Config, GPT2LMHeadModel


@dataclass(frozen=True)
class ModelConfig:
    max_seq_length: int = 128
    num_layers: int = 4
    num_heads: int = 8
    embed_dim: int = 512
    vocab_size: int = 50257  # GPT-2 default


class VisualGroundingEncoder(nn.Module):
    """
    Matches the checkpoint under:
      - encoder.backbone.*
      - encoder.projection.*
      - encoder.pos_embedding  (1, 49, 512)
    """

    def __init__(self, embed_dim: int = 512):
        super().__init__()
        # Checkpoint contains backbone weights; don't download ImageNet weights.
        resnet = models.resnet50(weights=None)
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])

        self.projection = nn.Sequential(
            nn.Conv2d(2048, embed_dim, kernel_size=1),
            nn.Dropout(0.1),
        )

        # 7x7 -> 49 visual tokens
        self.pos_embedding = nn.Parameter(torch.randn(1, 49, embed_dim) * 0.02)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        x = self.backbone(images)          # (B, 2048, 7, 7)
        x = self.projection(x)             # (B, D, 7, 7)
        x = x.flatten(2).transpose(1, 2)   # (B, 49, D)
        return x + self.pos_embedding


class ReportGenerator(nn.Module):
    """
    Matches checkpoint keys under:
      - generator.decoder.transformer.*
      - generator.cross_attention.*
      - generator.layer_norm.*
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        gpt_config = GPT2Config(
            vocab_size=cfg.vocab_size,
            n_positions=cfg.max_seq_length,
            n_embd=cfg.embed_dim,
            n_layer=cfg.num_layers,
            n_head=cfg.num_heads,
            resid_pdrop=0.1,
            embd_pdrop=0.1,
            attn_pdrop=0.1,
        )
        self.decoder = GPT2LMHeadModel(gpt_config)

        self.cross_attention = nn.MultiheadAttention(
            embed_dim=cfg.embed_dim,
            num_heads=cfg.num_heads,
            dropout=0.1,
            batch_first=True,
        )
        self.layer_norm = nn.LayerNorm(cfg.embed_dim)

    def forward(
        self,
        visual_features: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ):
        text = self.decoder.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask,
        ).last_hidden_state  # (B, T, D)

        attn_out, attn_weights = self.cross_attention(
            query=text,
            key=visual_features,
            value=visual_features,
            need_weights=True,
        )

        fused = self.layer_norm(text + attn_out)
        logits = self.decoder.lm_head(fused)
        return logits, attn_weights


class RadiologyReportModel(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.encoder = VisualGroundingEncoder(embed_dim=cfg.embed_dim)
        self.generator = ReportGenerator(cfg)

    def forward(self, images, input_ids, attention_mask=None):
        visual_features = self.encoder(images)
        logits, attention_weights = self.generator(visual_features, input_ids, attention_mask)
        return logits, attention_weights


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())

