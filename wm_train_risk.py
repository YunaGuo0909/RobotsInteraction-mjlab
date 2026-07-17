"""v8 W2 risk-head training (proposal sec. 6.5 Stage A).

Loads the raw per-step rollout log from wm_collect_rollouts.py, constructs
windowed training examples with outcome labels (fall-within-{10,25,50},
dyadic-fall-within-25, mean joint tracking error over next 25 steps), splits
TRAIN/VAL *by clip* (held-out clips), trains the MLP risk head, and reports
held-out AUROC (fall prediction) and R2 (error regression).

Labeling notes:
  * Trajectories are segmented per env on episode done OR clip-wrap/RSI (a
    time_step decrease), so each segment is one continuous tracking attempt.
  * A per-agent "fall event" = first step in the segment where the pelvis-z rule
    fires (z<0.5 or z>ref+0.4) -- the SAME rule the sim-oracle candidate scorer
    uses, so the learned head targets the oracle's notion of failure.
  * Windows are only emitted from ALIVE states (neither agent fallen yet). A
    horizon-h label is valid iff (>=h future steps in segment) OR (a fall occurs
    within the observed future); invalid horizons are masked out of loss/metrics.

Run: uv run python wm_train_risk.py
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import tyro

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..",
                                                 "robot_project")))
from dyadic.worldmodel.risk_head import (  # noqa: E402
  ERR_H, FALL_KEYS, HORIZONS, REG_KEYS, RiskHead,
)

FALL_Z, FALL_HI = 0.5, 0.4


def build_windows(d, min_future=3):
  """Raw per-step log -> (X, Yfall, Mfall, Yreg, Mreg, clip_idx) windows."""
  feats = d["feats"].astype(np.float32)  # (T,N,368)
  fall_a = d["fall_a"]; fall_b = d["fall_b"]
  err_a = d["err_a"].astype(np.float32); err_b = d["err_b"].astype(np.float32)
  clip_id = d["clip_id"].astype(np.int64)
  ts = d["time_step"].astype(np.int64)
  done = d["done"]
  T, N = fall_a.shape

  X, Yf, Mf, Yr, Mr, C = [], [], [], [], [], []
  # segment breaks: done at t (episode ended after t) or wrap (ts[t+1] < ts[t])
  for e in range(N):
    seg_start = 0
    breaks = []
    for t in range(T):
      wrap = t + 1 < T and ts[t + 1, e] < ts[t, e]
      if done[t, e] or wrap or t == T - 1:
        breaks.append(t)
    for end in breaks:
      idx = np.arange(seg_start, end + 1)
      seg_start = end + 1
      L = len(idx)
      if L < min_future + 1:
        continue
      fa = fall_a[idx, e]; fb = fall_b[idx, e]
      ea = err_a[idx, e]; eb = err_b[idx, e]
      # first fall (local index) per agent, +inf if none
      fia = int(np.argmax(fa)) if fa.any() else 10**9
      fib = int(np.argmax(fb)) if fb.any() else 10**9
      fid = min(fia, fib)
      for i in range(L):
        if fa[i] or fb[i]:
          continue  # only emit ALIVE states
        fut = L - 1 - i  # observed future steps in segment
        if fut < min_future:
          continue
        yf = np.zeros(len(FALL_KEYS), np.float32)
        mf = np.zeros(len(FALL_KEYS), np.float32)
        # fall_b @ {10,25,50}
        for j, h in enumerate(HORIZONS):
          hit = (fib > i) and (fib <= i + h)
          valid = (fut >= h) or (fib <= i + h and fib < 10**9)
          yf[j] = 1.0 if hit else 0.0
          mf[j] = 1.0 if valid else 0.0
        # fall_dyadic @ 25
        h = 25
        hit = (fid > i) and (fid <= i + h)
        valid = (fut >= h) or (fid <= i + h and fid < 10**9)
        yf[3] = 1.0 if hit else 0.0
        mf[3] = 1.0 if valid else 0.0
        # regression: mean err over next ERR_H (available)
        n = min(ERR_H, fut)
        yr = np.array([
          np.clip(eb[i + 1:i + 1 + n].mean(), 0, 3.0),
          np.clip(ea[i + 1:i + 1 + n].mean(), 0, 3.0),
        ], np.float32)
        mr = np.array([1.0, 1.0], np.float32) if n >= 5 else np.zeros(2, np.float32)
        X.append(feats[idx[i], e])
        Yf.append(yf); Mf.append(mf); Yr.append(yr); Mr.append(mr)
        C.append(clip_id[idx[i], e])
  return (np.stack(X), np.stack(Yf), np.stack(Mf), np.stack(Yr),
          np.stack(Mr), np.array(C))


def auroc(y, p, m):
  """Mann-Whitney AUROC over masked (m==1) entries; None if single-class."""
  sel = m > 0.5
  y = y[sel]; p = p[sel]
  npos = int(y.sum()); nneg = int((1 - y).sum())
  if npos == 0 or nneg == 0:
    return None
  order = np.argsort(p, kind="mergesort")
  ranks = np.empty(len(p)); ranks[order] = np.arange(1, len(p) + 1)
  # average ranks for ties
  _, inv, cnt = np.unique(p, return_inverse=True, return_counts=True)
  csum = np.cumsum(cnt)
  avg = np.empty(len(cnt))
  start = 0
  for k in range(len(cnt)):
    avg[k] = (start + 1 + csum[k]) / 2.0
    start = csum[k]
  ranks = avg[inv]
  auc = (ranks[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)
  return float(auc)


def r2(y, p, m):
  sel = m > 0.5
  y = y[sel]; p = p[sel]
  ss_res = float(((y - p) ** 2).sum())
  ss_tot = float(((y - y.mean()) ** 2).sum())
  return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


def main(
  data_path: str = "mjlab_motions/wm_data/rollouts.npz",
  out_model: str = "../models/worldmodel/risk_head_v8.pt",
  out_json: str = "../robot_project/results/worldmodel_v8_train.json",
  val_frac: float = 0.2,
  epochs: int = 40,
  batch: int = 4096,
  lr: float = 1e-3,
  seed: int = 0,
  device: str = "cuda:0",
):
  if device.startswith("cuda") and not torch.cuda.is_available():
    device = "cpu"
  d = np.load(data_path, allow_pickle=True)
  clip_names = [str(x) for x in d["clip_names"]]
  X, Yf, Mf, Yr, Mr, C = build_windows(d)
  print(f"windows: {len(X)}  feat_dim={X.shape[1]}")
  print(f"fall_b@25 base rate: {Yf[:, 1][Mf[:, 1] > 0].mean():.3f}  "
        f"dyadic@25: {Yf[:, 3][Mf[:, 3] > 0].mean():.3f}")

  # --- split BY CLIP ---
  rng = np.random.default_rng(seed)
  clips = np.unique(C)
  rng.shuffle(clips)
  n_val = max(1, int(round(len(clips) * val_frac)))
  val_clips = set(clips[:n_val].tolist())
  is_val = np.array([c in val_clips for c in C])
  tr, va = ~is_val, is_val
  val_clip_names = sorted(clip_names[c] for c in val_clips)
  print(f"held-out clips ({n_val}): {val_clip_names}")
  print(f"train windows {tr.sum()}  val windows {va.sum()}")

  Xt = torch.tensor(X[tr]); mean = Xt.mean(0); std = Xt.std(0)
  model = RiskHead(in_dim=X.shape[1]).to(device)
  model.set_norm(mean.to(device), std.to(device))

  def T(a):
    return torch.tensor(a, device=device)

  Xtr, Yftr, Mftr, Yrtr, Mrtr = T(X[tr]), T(Yf[tr]), T(Mf[tr]), T(Yr[tr]), T(Mr[tr])
  Xva, Yfva, Mfva, Yrva, Mrva = T(X[va]), T(Yf[va]), T(Mf[va]), T(Yr[va]), T(Mr[va])

  # per-target pos_weight (train) for BCE
  pos = (Yftr * Mftr).sum(0); neg = ((1 - Yftr) * Mftr).sum(0)
  pos_w = (neg / pos.clamp_min(1)).clamp(1, 50)
  opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
  bce = nn.BCEWithLogitsLoss(reduction="none", pos_weight=pos_w)
  n = Xtr.shape[0]
  for ep in range(epochs):
    perm = torch.randperm(n, device=device)
    model.train()
    tot = 0.0
    for s in range(0, n, batch):
      bi = perm[s:s + batch]
      fl, rg = model(Xtr[bi])
      lf = (bce(fl, Yftr[bi]) * Mftr[bi]).sum() / Mftr[bi].sum().clamp_min(1)
      lr_ = (((rg - Yrtr[bi]) ** 2) * Mrtr[bi]).sum() / Mrtr[bi].sum().clamp_min(1)
      loss = lf + lr_
      opt.zero_grad(); loss.backward(); opt.step()
      tot += float(loss) * len(bi)
    if (ep + 1) % 10 == 0 or ep == 0:
      model.eval()
      with torch.no_grad():
        fl, rg = model(Xva)
        pf = torch.sigmoid(fl).cpu().numpy()
        pr = rg.cpu().numpy()
      yfv = Yf[va]; mfv = Mf[va]; yrv = Yr[va]; mrv = Mr[va]
      a25 = auroc(yfv[:, 1], pf[:, 1], mfv[:, 1])
      ady = auroc(yfv[:, 3], pf[:, 3], mfv[:, 3])
      rr = r2(yrv[:, 0], pr[:, 0], mrv[:, 0])
      print(f"ep{ep + 1:3d} loss={tot / n:.4f}  "
            f"val AUROC fall_b@25={a25}  dyadic@25={ady}  err_b R2={rr:.3f}")

  # final held-out metrics
  model.eval()
  with torch.no_grad():
    fl, rg = model(Xva)
    pf = torch.sigmoid(fl).cpu().numpy(); pr = rg.cpu().numpy()
  yfv = Yf[va]; mfv = Mf[va]; yrv = Yr[va]; mrv = Mr[va]
  metrics = {
    "auroc_fall_b_10": auroc(yfv[:, 0], pf[:, 0], mfv[:, 0]),
    "auroc_fall_b_25": auroc(yfv[:, 1], pf[:, 1], mfv[:, 1]),
    "auroc_fall_b_50": auroc(yfv[:, 2], pf[:, 2], mfv[:, 2]),
    "auroc_fall_dyadic_25": auroc(yfv[:, 3], pf[:, 3], mfv[:, 3]),
    "r2_err_b_25": r2(yrv[:, 0], pr[:, 0], mrv[:, 0]),
    "r2_err_a_25": r2(yrv[:, 1], pr[:, 1], mrv[:, 1]),
    "n_train": int(tr.sum()), "n_val": int(va.sum()),
    "val_clips": val_clip_names,
    "base_rate_fall_b_25": float(Yf[:, 1][Mf[:, 1] > 0].mean()),
  }
  os.makedirs(os.path.dirname(out_model), exist_ok=True)
  torch.save({
    "state_dict": model.state_dict(),
    "in_dim": X.shape[1], "fall_keys": FALL_KEYS, "reg_keys": REG_KEYS,
    "val_clips": val_clip_names, "metrics": metrics,
  }, out_model)
  os.makedirs(os.path.dirname(out_json), exist_ok=True)
  with open(out_json, "w") as f:
    json.dump(metrics, f, indent=2)
  print("\n=== HELD-OUT METRICS ===")
  print(json.dumps(metrics, indent=2))
  print(f"saved model -> {out_model}")


if __name__ == "__main__":
  tyro.cli(main)
