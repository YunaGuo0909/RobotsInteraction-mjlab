"""Train risk_head_v19: SmolVLA-NATIVE candidate risk head (v19-C1).

Reuses the risk_head_v17 architecture/trainer VERBATIM (feature 406 = prop_b 51
+ prop_a 51 + candidate joints 16x19; label fall@25). The ONLY change vs v17 is
the training data: v17 trained on v16-tracker GT-chunk shards (one non-
counterfactual chunk per state); v19 trains on wm_collect_risk_v19's SIM-ORACLE
forks -- K=6 SmolVLA candidates per state, each with its OWN counterfactual
fall label. That both (a) matches the SmolVLA candidate distribution seen at
deploy and (b) supplies the good-vs-bad-at-the-same-state signal ranking needs.

By-CLIP split (held-out clips never seen in train) -> honest ranking-relevant
AUROC. Target >= 0.80.

  MUJOCO_GL=egl uv run python wm_train_risk_v19.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO.parent))
from robot_project.dyadic.worldmodel.risk_head_v17 import (  # noqa: E402
  FALL_H,
  RiskHeadV17,
)

DATA = REPO.parent / "mjlab_motions" / "wm_risk_v19"
OUT = REPO.parent / "models" / "worldmodel" / "risk_head_v19.pt"
# Held-out clips for AUROC (by-clip). Pick MIXED-label clips (both fell/survived
# candidates) so AUROC is meaningful; the degenerate all-positive cerebellum-
# regression clips (6589/3317/1025/7441) stay in TRAIN.
VAL_CLIPS = ("2016", "7103", "6387", "3950")


def load():
  manifest = json.loads((DATA / "manifest.json").read_text())
  Xtr, ytr, Xva, yva, va_key = [], [], [], [], []
  per_clip = {}
  for m in manifest:
    p = Path(m["path"])
    if not p.exists():
      continue
    with np.load(p) as z:
      X, y, meta = z["X"], z["y"], z["meta"]
    if X.shape[0] == 0:
      continue
    is_val = m["clip"] in VAL_CLIPS
    if is_val:
      Xva.append(X); yva.append(y)
      # per-tick key = (clip, seed, step) so within-tick ranking can group.
      for row in meta:
        va_key.append((m["clip"], m["seed"], int(row[0])))
    else:
      Xtr.append(X); ytr.append(y)
    per_clip.setdefault(m["clip"], [0, 0])
    per_clip[m["clip"]][0] += int(y.size)
    per_clip[m["clip"]][1] += int(y.sum())
  Xtr = np.concatenate(Xtr); ytr = np.concatenate(ytr)
  Xva = np.concatenate(Xva); yva = np.concatenate(yva)
  return Xtr, ytr, Xva, yva, va_key, per_clip


def within_tick_rank(scores, labels, keys):
  """Deploy-relevant metric: at each replan tick (same state, K candidates),
  do FALLING candidates get higher fall-prob than SURVIVING ones? Pairwise
  accuracy over mixed-label ticks (= the P5 ranking objective)."""
  from collections import defaultdict
  g = defaultdict(list)
  for s, y, k in zip(scores, labels, keys):
    g[k].append((s, y))
  wins = ties = tot = 0
  n_mixed = 0
  for _, rows in g.items():
    pos = [s for s, y in rows if y > 0.5]
    neg = [s for s, y in rows if y <= 0.5]
    if not pos or not neg:
      continue
    n_mixed += 1
    for sp in pos:
      for sn in neg:
        tot += 1
        if sp > sn:
          wins += 1
        elif sp == sn:
          ties += 1
  acc = (wins + 0.5 * ties) / tot if tot else float("nan")
  return acc, n_mixed, tot


def auroc(scores, labels):
  order = np.argsort(-scores)
  y = labels[order]
  P, N = y.sum(), (1 - y).sum()
  if P == 0 or N == 0:
    return float("nan")
  tp = np.cumsum(y); fp = np.cumsum(1 - y)
  return float(np.trapz(tp / P, fp / N))


def main(dropout: float = 0.5, wd: float = 3e-2, lr: float = 5e-4,
         steps: int = 6001):
  dev = "cuda:0" if torch.cuda.is_available() else "cpu"
  Xtr, ytr, Xva, yva, va_key, per_clip = load()
  print("per-clip rows/pos:", json.dumps(per_clip), flush=True)
  print(f"train {len(Xtr)} (pos {ytr.sum():.0f}={ytr.mean()*100:.1f}%) | "
        f"val {len(Xva)} (pos {yva.sum():.0f}={yva.mean()*100:.1f}%) | "
        f"val_clips={VAL_CLIPS} | dropout={dropout} wd={wd}", flush=True)
  mean = torch.from_numpy(Xtr.mean(0)); std = torch.from_numpy(Xtr.std(0))
  model = RiskHeadV17(dropout=dropout).to(dev)
  model.set_norm(mean.to(dev), std.to(dev))
  Xtr_t = torch.from_numpy(Xtr).to(dev); ytr_t = torch.from_numpy(ytr).to(dev)
  Xva_t = torch.from_numpy(Xva).to(dev)
  pos_w = torch.tensor([(1 - ytr).sum() / max(ytr.sum(), 1.0)], device=dev)
  opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
  lossf = torch.nn.BCEWithLogitsLoss(pos_weight=pos_w)
  n, bs, best, best_wt = len(Xtr_t), 1024, 0.0, None
  for step in range(steps):
    model.train()
    bi = torch.randint(0, n, (bs,), device=dev)
    loss = lossf(model(Xtr_t[bi]), ytr_t[bi])
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 500 == 0 or step == steps - 1:
      model.eval()
      with torch.no_grad():
        sc = model.fall_prob(Xva_t).cpu().numpy()
      au = auroc(sc, yva)
      wt, nmix, npair = within_tick_rank(sc, yva, va_key)
      print(f"[{step}] loss {float(loss):.4f} val_AUROC {au:.4f} "
            f"within_tick_rank {wt:.4f} ({nmix} mixed ticks, {npair} pairs)",
            flush=True)
      if au > best:
        best = au
        best_wt = wt
        OUT.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(),
                    "in_dim": model.x_mean.numel(), "fall_h": FALL_H,
                    "val_auroc": au, "within_tick_rank": wt,
                    "train_pos_frac": float(ytr.mean()),
                    "val_clips": list(VAL_CLIPS)}, OUT)
  print(f"DONE best val AUROC {best:.4f} within_tick_rank {best_wt:.4f} -> {OUT}",
        flush=True)


if __name__ == "__main__":
  import tyro
  tyro.cli(main)
