from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from configs.config import ModelConfig

from .attention import CausalMultiHeadAttention
from .dense_ffn import DenseFeedForward
from .expert import BatchedExperts
from .switch_ffn import SwitchFeedForward, SwitchStats


def _trunc_normal_fan_in(tensor: torch.Tensor, fan_in: int, init_scale: float) -> None:
    std = math.sqrt(init_scale / float(fan_in))
    nn.init.trunc_normal_(tensor, mean=0.0, std=std, a=-2.0 * std, b=2.0 * std)


class TransformerBlock(nn.Module):
    """Pre-LN Decoder block supporting either DenseFeedForward or SwitchFeedForward."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalMultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.dropout)
        self.resid_dropout = nn.Dropout(cfg.dropout)

        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.is_switch = cfg.ffn_type == "switch"
        if self.is_switch:
            self.ffn: nn.Module = SwitchFeedForward(
                d_model=cfg.d_model,
                d_ff=cfg.d_ff,
                n_experts=cfg.n_experts,
                top_k=cfg.top_k,
                capacity_factor=cfg.capacity_factor,
                eval_capacity_factor=cfg.eval_capacity_factor,
                drop_tokens=cfg.drop_tokens,
                shuffle_batch_overflow=cfg.shuffle_batch_overflow,
                router_jitter=cfg.router_jitter,
                router_fp32=cfg.router_fp32,
                dropout=cfg.dropout,
                moe_impl=cfg.moe_impl,
            )
        else:
            self.ffn = DenseFeedForward(cfg.d_model, cfg.d_ff, cfg.dropout)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, SwitchStats | None]:
        x = x + self.resid_dropout(self.attn(self.ln1(x)))
        h = self.ln2(x)
        if self.is_switch:
            ffn_out, stats = self.ffn(h)
        else:
            ffn_out = self.ffn(h)
            stats = None
        x = x + self.resid_dropout(ffn_out)
        return x, stats


@dataclass
class ModelOutput:
    logits: torch.Tensor
    ce_loss: torch.Tensor | None
    aux_loss: torch.Tensor
    loss: torch.Tensor | None
    layer_stats: list[SwitchStats]


class TransformerLM(nn.Module):
    """Decoder-only Transformer language model shared by Dense and Switch configurations."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg

        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.seq_len, cfg.d_model)
        self.emb_dropout = nn.Dropout(cfg.dropout)

        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.token_emb.weight

        self._init_weights()

    def _init_weights(self) -> None:
        scale = self.cfg.init_scale
        for module in self.modules():
            if isinstance(module, nn.Linear):
                _trunc_normal_fan_in(module.weight, module.in_features, scale)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, BatchedExperts):
                _trunc_normal_fan_in(module.w1, module.d_model, scale)
                _trunc_normal_fan_in(module.w2, module.d_ff, scale)
            elif isinstance(module, nn.Embedding):
                _trunc_normal_fan_in(module.weight, self.cfg.d_model, scale)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def switch_layers(self) -> list[SwitchFeedForward]:
        return [b.ffn for b in self.blocks if isinstance(b.ffn, SwitchFeedForward)]

    def set_eval_capacity_factor(self, cf: float) -> None:
        for layer in self.switch_layers():
            layer.router.eval_capacity_factor = cf

    def set_drop_tokens(self, enabled: bool) -> list[bool]:
        prev: list[bool] = []
        for layer in self.switch_layers():
            prev.append(layer.router.drop_tokens)
            layer.router.drop_tokens = enabled
        return prev

    def restore_drop_tokens(self, prev: list[bool]) -> None:
        for layer, flag in zip(self.switch_layers(), prev, strict=True):
            layer.router.drop_tokens = flag

    def configure_optimizer_groups(self, weight_decay: float) -> list[dict]:
        decay: list[nn.Parameter] = []
        no_decay: list[nn.Parameter] = []
        seen: set[int] = set()
        for param in self.parameters():
            if not param.requires_grad or id(param) in seen:
                continue
            seen.add(id(param))
            if param.ndim >= 2:
                decay.append(param)
            else:
                no_decay.append(param)
        return [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        aux_loss_coef: float = 0.0,
    ) -> ModelOutput:
        bsz, seq_len = input_ids.shape
        if seq_len > self.cfg.seq_len:
            raise ValueError(
                f"Input sequence length ({seq_len}) exceeds model seq_len ({self.cfg.seq_len})"
            )

        positions = torch.arange(seq_len, device=input_ids.device)
        x = self.emb_dropout(self.token_emb(input_ids) + self.pos_emb(positions))

        layer_stats: list[SwitchStats] = []
        aux_loss = torch.zeros((), device=input_ids.device, dtype=torch.float32)

        for block in self.blocks:
            x, stats = block(x)
            if stats is not None:
                layer_stats.append(stats)
                aux_loss = aux_loss + stats.aux_loss

        x = self.ln_f(x)
        logits = self.lm_head(x)

        ce_loss: torch.Tensor | None = None
        total_loss: torch.Tensor | None = None
        if targets is not None:
            ce_loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            if self.cfg.ffn_type == "switch" and aux_loss_coef > 0.0:
                total_loss = ce_loss + aux_loss_coef * aux_loss
            else:
                total_loss = ce_loss

        return ModelOutput(
            logits=logits,
            ce_loss=ce_loss,
            aux_loss=aux_loss,
            loss=total_loss,
            layer_stats=layer_stats,
        )

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> torch.Tensor:
        """Autoregressive sampling with token dropping temporarily disabled (SPEC A4)."""
        was_training = self.training
        prev_drop = self.set_drop_tokens(False)
        self.eval()
        try:
            seq = input_ids
            for _ in range(max_new_tokens):
                ctx = seq[:, -self.cfg.seq_len :]
                logits = self(ctx).logits[:, -1, :]
                if temperature <= 0.0:
                    next_id = logits.argmax(dim=-1, keepdim=True)
                else:
                    scaled = logits / temperature
                    if top_k is not None and 0 < top_k < scaled.size(-1):
                        top_vals, _ = torch.topk(scaled, top_k)
                        scaled = scaled.masked_fill(scaled < top_vals[:, -1:], float("-inf"))
                    probs = F.softmax(scaled, dim=-1)
                    next_id = torch.multinomial(probs, num_samples=1)
                seq = torch.cat([seq, next_id], dim=1)
            return seq
        finally:
            self.restore_drop_tokens(prev_drop)
            if was_training:
                self.train()
