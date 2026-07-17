"""Self-contained reactive-generator bridge for the mjlab dual closed-loop.

Ports robot_project/dyadic/closedloop/generator_bridge.py into the mjlab uv env
(pure torch/numpy, no jax). Loads the CLEAN reactive-MDM checkpoint
(models/generator/reactive_mdm_clean.pt, root-velocity repr) and exposes:

  * rolling_horizon(actor_qpos, reactor_seed) -> full reactor qpos (T,26)  [OPEN-LOOP]
  * replan(actor_hist, reactor_hist, seed)    -> reactor future (H,26)     [CLOSED-LOOP]
  * sample_candidates(...)                     -> K reactor futures         [RANKING]

qpos layout is our (26,) = [root xyz(3), root quat wxyz(4), 19 joints], identical
to mjlab's H1 model qpos order.
"""

from __future__ import annotations

import os

import numpy as np
import torch

from .gen_model import GaussianDiffusion, ReactiveMDM
from .gen_motion_repr import FEAT_DIM, feat_to_qpos, qpos_to_feat

_DEF_CKPT = os.path.abspath(
  os.path.join(os.path.dirname(__file__), "..", "..", "models", "generator",
               "reactive_mdm_clean.pt")
)


class Generator:
  def __init__(self, ckpt_path: str = _DEF_CKPT, device: str = "cuda:0"):
    if device.startswith("cuda") and not torch.cuda.is_available():
      device = "cpu"
    self.device = device
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    self.cfg = ck["cfg"]
    self.W = self.cfg["W"]
    self.H = self.cfg["H"]
    self.model = ReactiveMDM(
      feat_dim=self.cfg["feat_dim"], W=self.cfg["W"], H=self.cfg["H"],
      d_model=self.cfg["d_model"],
    ).to(device)
    self.model.load_state_dict(ck["model"])
    self.model.eval()
    self.diff = GaussianDiffusion(n_steps=self.cfg["n_steps"], device=device)
    self._mean = torch.tensor(ck["stats"]["mean"], device=device)
    self._std = torch.tensor(ck["stats"]["std"], device=device)
    self.mode = self.cfg.get("root_mode", "vel")

  @torch.no_grad()
  def _sample_chunk(self, actor_win_qpos, cond_anchor, react_anchor, guidance, seed):
    cond_np = qpos_to_feat(actor_win_qpos, cond_anchor, root_mode=self.mode)
    cond = ((torch.from_numpy(cond_np.astype(np.float32)).to(self.device)
             - self._mean) / self._std).unsqueeze(0)
    torch.manual_seed(seed)
    x = self.diff.sample(self.model, cond, self.H, FEAT_DIM, guidance=guidance)
    x = (x[0] * self._std + self._mean).cpu().numpy()
    return feat_to_qpos(x, react_anchor, root_mode=self.mode)  # (H,26)

  # ---------------------------------------------------------------- open-loop
  def rolling_horizon(self, actor_qpos, reactor_seed, guidance=1.0, seed=0):
    """Full reactor qpos (T,26) from actor qpos (T,26). First W frames = seed."""
    W, H = self.W, self.H
    T = actor_qpos.shape[0]
    gen = reactor_seed.copy().astype(np.float32)
    step = max(H // 2, 1)
    t = W
    while t < T:
      h = min(H, T - t)
      if self.mode == "vel":
        cond_anchor = (actor_qpos[t - W - 1, :3].copy() if t - W - 1 >= 0
                       else actor_qpos[t - W, :3].copy())
        react_anchor = gen[t - 1, :3].copy()
      else:
        cond_anchor = react_anchor = actor_qpos[t - 1, :3].copy()
      chunk = self._sample_chunk(actor_qpos[t - W:t], cond_anchor, react_anchor,
                                 guidance, seed + t)[:h]
      if t == W:
        gen[t:t + h] = chunk
      else:
        ov = min(H - step, h)
        if ov > 0:
          w = np.linspace(0, 1, ov + 2)[1:-1].reshape(-1, 1)
          gen[t:t + ov] = (1 - w) * gen[t:t + ov] + w * chunk[:ov]
          gen[t + ov:t + h] = chunk[ov:h]
        else:
          gen[t:t + h] = chunk
      t += step
    return gen

  # --------------------------------------------------------------- closed-loop
  def replan(self, actor_hist, reactor_hist, guidance=1.0, seed=0):
    """Corrected reactor future (H,26) from CURRENT simulated history."""
    W = self.W
    actor_win = np.asarray(actor_hist[-W:], np.float32)
    if actor_win.shape[0] < W:
      pad = np.repeat(actor_win[:1], W - actor_win.shape[0], axis=0)
      actor_win = np.concatenate([pad, actor_win], axis=0)
    if self.mode == "vel":
      cond_anchor = actor_win[0, :3].copy()
      react_anchor = np.asarray(reactor_hist, np.float32)[-1, :3].copy()
    else:
      cond_anchor = react_anchor = actor_win[-1, :3].copy()
    return self._sample_chunk(actor_win, cond_anchor, react_anchor, guidance, seed)

  def sample_candidates(self, actor_hist, reactor_hist, K, guidance=1.0, base_seed=0):
    """K reactor futures (each (H,26)) from CURRENT history, varying the seed."""
    return [self.replan(actor_hist, reactor_hist, guidance, base_seed + 1000 * k)
            for k in range(K)]
