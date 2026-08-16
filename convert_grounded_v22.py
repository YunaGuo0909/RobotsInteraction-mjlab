"""Convert the v22 physics-grounded dyadic refs (data/retargeted_h1_grounded_v22/,
qpos_p1/qpos_p2, 26-dim, physically settled) into mjlab tracking motion NPZs
(dual_npz_grounded/).

Same machinery as convert_refined_v21c.py, but: (1) source = the grounded v22 dir,
(2) clip list = the 712 feasibility-filtered scenarios from
train_set_feasible_grounded_v22.json (key "scenarios"), (3) per-clip input_fps
read from each npz, (4) per-clip try/except so one bad clip doesn't abort.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

import mjlab  # noqa: F401
from qpos_to_motion_npz import _build_h1_sim, _load_qpos, _replay_to_npz


def _clip_names(path: str) -> list[str]:
  obj = json.load(open(path))
  if isinstance(obj, list):
    return [str(c) for c in obj]
  for key in ("scenarios", "clips"):
    if key in obj:
      return [str(c) for c in obj[key]]
  raise KeyError(f"{path}: expected a list or a 'scenarios'/'clips' key")


def main():
  clip_json = (
    sys.argv[1]
    if len(sys.argv) > 1
    else "../robot_project/dyadic/closedloop/train_set_feasible_grounded_v22.json"
  )
  src_dir = Path("../data/retargeted_h1_grounded_v22")
  out = Path("mjlab_motions/dual_npz_grounded")
  out.mkdir(parents=True, exist_ok=True)
  clips = _clip_names(clip_json)

  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  scene, sim, robot, joint_idx = _build_h1_sim(device, 50.0)

  ok = 0
  fail = []
  for i, c in enumerate(clips):
    srcf = src_dir / f"{c}.npz"
    if not srcf.exists():
      fail.append((c, "missing src"))
      continue
    try:
      fps = float(np.load(srcf)["fps"])
      qa = _load_qpos(str(srcf), "qpos_p1")
      qb = _load_qpos(str(srcf), "qpos_p2")
      _replay_to_npz(qa, str(out / f"{c}_a.npz"), robot, scene, sim, joint_idx,
                     fps, 50.0, check_velocity=False)
      _replay_to_npz(qb, str(out / f"{c}_b.npz"), robot, scene, sim, joint_idx,
                     fps, 50.0, check_velocity=False)
      ok += 1
    except Exception as e:
      fail.append((c, f"{type(e).__name__}: {e}"))
    if (i + 1) % 100 == 0:
      print(f"  [{i+1}/{len(clips)}] ok={ok} fail={len(fail)}", flush=True)

  print(f"\nDONE: {ok}/{len(clips)} converted -> {out}   failures={len(fail)}")
  for c, e in fail[:20]:
    print(f"  FAIL {c}: {e}")


if __name__ == "__main__":
  main()
