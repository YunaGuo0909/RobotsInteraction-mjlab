"""Reactive motion generator (proposal sec. 6.2): MDM-style conditional diffusion.

Architecture (Motion Diffusion Model, Tevet et al. 2022, adapted to reaction):
  * The model denoises the REACTOR future x^R_{t:t+H} (H frames, FEAT_DIM each).
  * Conditioning = the ACTOR past+present x^A_{t-W:t} (W frames), encoded by a
    transformer ENCODER, then injected into the REACTOR DECODER via cross-attention.
  * Prediction target = x0 (the clean motion), the standard MDM parameterization,
    which is more stable than eps-prediction for short motion sequences.
  * Diffusion = cosine-schedule DDPM; sampling is ancestral DDPM (optionally with
    classifier-free guidance by dropping the actor condition during training).

Sizes are deliberately small to fit the RTX 4080 16 GB with huge headroom
(<50 MB params), since the dataset is modest.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gen_motion_repr import FEAT_DIM


# --------------------------------------------------------------------------- #
# Positional encoding + timestep embedding
# --------------------------------------------------------------------------- #
class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 256):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d)

    def forward(self, x):  # x: (B,L,d)
        return x + self.pe[:, : x.size(1)]


class TimestepEmbed(nn.Module):
    """Sinusoidal diffusion-timestep embedding -> MLP -> (B,d)."""

    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = d_model
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model)
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:  # t: (B,)
        half = self.d_model // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device).float() / half
        )
        args = t.float()[:, None] * freqs[None]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if self.d_model % 2:
            emb = F.pad(emb, (0, 1))
        return self.mlp(emb)


# --------------------------------------------------------------------------- #
# The reactive MDM transformer
# --------------------------------------------------------------------------- #
class ReactiveMDM(nn.Module):
    def __init__(
        self,
        feat_dim: int = FEAT_DIM,
        W: int = 30,
        H: int = 20,
        d_model: int = 256,
        nhead: int = 4,
        num_enc_layers: int = 4,
        num_dec_layers: int = 4,
        ff: int = 1024,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.feat_dim, self.W, self.H, self.d_model = feat_dim, W, H, d_model

        self.in_reactor = nn.Linear(feat_dim, d_model)
        self.in_actor = nn.Linear(feat_dim, d_model)
        self.out = nn.Linear(d_model, feat_dim)

        self.pos = PositionalEncoding(d_model, max_len=W + H + 4)
        self.t_embed = TimestepEmbed(d_model)

        # Actor (condition) encoder.
        enc_layer = nn.TransformerEncoderLayer(
            d_model, nhead, ff, dropout, batch_first=True, activation="gelu"
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_enc_layers)

        # Reactor decoder with cross-attention to the actor memory.
        dec_layer = nn.TransformerDecoderLayer(
            d_model, nhead, ff, dropout, batch_first=True, activation="gelu"
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_dec_layers)

        # learnable "no-condition" memory token for classifier-free guidance.
        self.null_memory = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

    def encode_actor(self, cond: torch.Tensor) -> torch.Tensor:
        """cond: (B,W,feat) -> memory (B,W,d)."""
        h = self.in_actor(cond)
        h = self.pos(h)
        return self.encoder(h)

    def forward(
        self,
        x_t: torch.Tensor,        # (B,H,feat) noised reactor
        t: torch.Tensor,          # (B,) diffusion step
        cond: Optional[torch.Tensor] = None,  # (B,W,feat) actor, or None
        memory: Optional[torch.Tensor] = None,  # precomputed actor memory
        drop_mask: Optional[torch.Tensor] = None,  # (B,) bool, drop condition
    ) -> torch.Tensor:
        """Predict x0 (clean reactor motion), shape (B,H,feat)."""
        B = x_t.size(0)
        if memory is None:
            memory = self.encode_actor(cond) if cond is not None else None

        if memory is None:
            memory = self.null_memory.expand(B, 1, self.d_model)
        elif drop_mask is not None:
            null = self.null_memory.expand(B, memory.size(1), self.d_model)
            m = drop_mask.view(B, 1, 1)
            memory = torch.where(m, null, memory)

        # decoder input: noised reactor + timestep token prepended.
        h = self.in_reactor(x_t)                 # (B,H,d)
        temb = self.t_embed(t).unsqueeze(1)      # (B,1,d)
        h = torch.cat([temb, h], dim=1)          # (B,H+1,d)
        h = self.pos(h)
        h = self.decoder(h, memory)              # cross-attend to actor
        h = h[:, 1:]                             # drop the timestep token
        return self.out(h)                       # (B,H,feat) = predicted x0


# --------------------------------------------------------------------------- #
# Gaussian diffusion (cosine schedule), x0-prediction, DDPM ancestral sampler.
# --------------------------------------------------------------------------- #
class GaussianDiffusion:
    def __init__(self, n_steps: int = 100, device: str = "cuda"):
        self.n_steps = n_steps
        self.device = device
        # cosine schedule (Nichol & Dhariwal 2021)
        s = 0.008
        ts = torch.linspace(0, n_steps, n_steps + 1)
        f = torch.cos(((ts / n_steps) + s) / (1 + s) * math.pi / 2) ** 2
        acp = f / f[0]
        betas = (1 - acp[1:] / acp[:-1]).clamp(1e-4, 0.999)
        self.betas = betas.to(device)
        self.alphas = (1.0 - self.betas)
        self.acp = torch.cumprod(self.alphas, 0)            # alpha_bar_t
        self.acp_prev = F.pad(self.acp[:-1], (1, 0), value=1.0)
        self.sqrt_acp = torch.sqrt(self.acp)
        self.sqrt_1macp = torch.sqrt(1 - self.acp)
        # posterior variance
        self.post_var = self.betas * (1 - self.acp_prev) / (1 - self.acp)

    def q_sample(self, x0, t, noise):
        a = self.sqrt_acp[t].view(-1, 1, 1)
        b = self.sqrt_1macp[t].view(-1, 1, 1)
        return a * x0 + b * noise

    def training_loss(self, model: ReactiveMDM, x0, cond, cfg_drop_prob=0.1):
        B = x0.size(0)
        t = torch.randint(0, self.n_steps, (B,), device=x0.device)
        noise = torch.randn_like(x0)
        x_t = self.q_sample(x0, t, noise)
        drop = torch.rand(B, device=x0.device) < cfg_drop_prob
        x0_pred = model(x_t, t, cond=cond, drop_mask=drop)
        return F.mse_loss(x0_pred, x0)

    @torch.no_grad()
    def sample(self, model: ReactiveMDM, cond, H, feat_dim, guidance=1.0):
        """Ancestral DDPM sampling of the reactor future. cond: (B,W,feat)."""
        B = cond.size(0)
        device = cond.device
        x = torch.randn(B, H, feat_dim, device=device)
        memory = model.encode_actor(cond)
        use_cfg = guidance != 1.0
        for i in reversed(range(self.n_steps)):
            t = torch.full((B,), i, device=device, dtype=torch.long)
            x0 = model(x, t, memory=memory)
            if use_cfg:
                x0_u = model(x, t, memory=None)
                x0 = x0_u + guidance * (x0 - x0_u)
            # posterior mean of q(x_{t-1}|x_t,x0)
            a_bar = self.acp[i]
            a_bar_prev = self.acp_prev[i]
            beta = self.betas[i]
            coef_x0 = (torch.sqrt(a_bar_prev) * beta) / (1 - a_bar)
            coef_xt = (torch.sqrt(self.alphas[i]) * (1 - a_bar_prev)) / (1 - a_bar)
            mean = coef_x0 * x0 + coef_xt * x
            if i > 0:
                var = self.post_var[i]
                mean = mean + torch.sqrt(var) * torch.randn_like(x)
            x = mean
        return x  # (B,H,feat), still normalized


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
