"""Train the v17-native risk head (W3c) on the v16-tracker W1 shards.

  MUJOCO_GL=egl uv run python wm_train_risk_v17.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent
MUJOCO = REPO.parent
sys.path.insert(0, str(MUJOCO))
from robot_project.dyadic.worldmodel.risk_head_v17 import (  # noqa: E402
  FALL_H, N_JOINTS, RiskHeadV17, build_feat_v17,
)
from robot_project.vla.dataset_v17 import val_clip_ids  # noqa: E402

DATA = MUJOCO / "mjlab_motions" / "vla_data_v16"
OUT = MUJOCO / "models" / "worldmodel" / "risk_head_v17.pt"


def load_rows():
  idx = json.loads((DATA / "index.json").read_text())["shards"]
  meta = {f"{s['clip']}_{s['seed']}": s for s in idx}
  val_ids = val_clip_ids(30)
  feats, labels, is_val = [], [], []
  for p in sorted(DATA.glob("*.npz")):
    if p.name.endswith(".tmp.npz"):
      continue
    stem = p.stem
    clip = stem.rsplit("_", 1)[0]
    m = meta.get(stem)
    if m is None:
      continue
    try:
      with np.load(p) as z:
        pa, pb = z["proprio_a"], z["proprio_b"]
        ca, cb = z["chunk_a"][:, :, :N_JOINTS], z["chunk_b"][:, :, :N_JOINTS]
        ss = z["sim_step"]
    except Exception:  # noqa: BLE001
      continue
    survived, clip_steps = int(m["survived"]), int(m["clip_steps"])
    fell = survived < clip_steps
    T = pa.shape[0]
    lab = np.zeros(T, dtype=np.float32)
    if fell:
      lab[(survived - ss) <= FALL_H] = 1.0
    v = clip in val_ids
    # ego = b (reactor at deploy) and ego = a (symmetry) -> both give examples.
    for pe, pact, ch in ((pb, pa, cb), (pa, pb, ca)):
      feats.append(np.concatenate(
        [pe, pact, ch.reshape(T, -1)], axis=1).astype(np.float32))
      labels.append(lab)
      is_val.append(np.full(T, v))
  X = np.concatenate(feats); y = np.concatenate(labels); vv = np.concatenate(is_val)
  return X, y, vv


def auroc(scores, labels):
  order = np.argsort(-scores)
  y = labels[order]
  P, N = y.sum(), (1 - y).sum()
  if P == 0 or N == 0:
    return float("nan")
  tp = np.cumsum(y)
  fp = np.cumsum(1 - y)
  tpr = tp / P
  fpr = fp / N
  return float(np.trapz(tpr, fpr))


def main():
  dev = "cuda:0" if torch.cuda.is_available() else "cpu"
  X, y, vv = load_rows()
  Xtr, ytr = X[~vv], y[~vv]
  Xva, yva = X[vv], y[vv]
  print(f"train {len(Xtr)} (pos {ytr.sum():.0f}={ytr.mean()*100:.1f}%) | "
        f"val {len(Xva)} (pos {yva.sum():.0f}={yva.mean()*100:.1f}%)", flush=True)
  mean = torch.from_numpy(Xtr.mean(0))
  std = torch.from_numpy(Xtr.std(0))
  model = RiskHeadV17().to(dev)
  model.set_norm(mean.to(dev), std.to(dev))
  Xtr_t = torch.from_numpy(Xtr).to(dev); ytr_t = torch.from_numpy(ytr).to(dev)
  Xva_t = torch.from_numpy(Xva).to(dev); yva_np = yva
  pos_w = torch.tensor([(1 - ytr).sum() / max(ytr.sum(), 1.0)], device=dev)
  opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
  lossf = torch.nn.BCEWithLogitsLoss(pos_weight=pos_w)
  n, bs = len(Xtr_t), 1024
  best = 0.0
  for step in range(4001):
    model.train()
    bi = torch.randint(0, n, (bs,), device=dev)
    logit = model(Xtr_t[bi])
    loss = lossf(logit, ytr_t[bi])
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 500 == 0 or step == 4000:
      model.eval()
      with torch.no_grad():
        sc = model.fall_prob(Xva_t).cpu().numpy()
      au = auroc(sc, yva_np)
      print(f"[{step}] loss {float(loss):.4f} val_AUROC {au:.4f}", flush=True)
      if au > best:
        best = au
        torch.save({"state_dict": model.state_dict(), "in_dim": model.x_mean.numel(),
                    "fall_h": FALL_H, "val_auroc": au,
                    "train_pos_frac": float(ytr.mean())}, OUT)
  print(f"DONE best val AUROC {best:.4f} -> {OUT}", flush=True)


if __name__ == "__main__":
  main()
