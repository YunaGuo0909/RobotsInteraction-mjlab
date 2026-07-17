"""Convert the feasible-set dyadic pairs to mjlab motion NPZs (builds H1 sim once).

Reads the feasible clip list from scenario_set_mjlab_feasible.json and emits
mjlab_motions/dual_npz/<clip>_{a,b}.npz for any pair not already present.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import tyro

import mjlab  # noqa: F401
from qpos_to_motion_npz import _build_h1_sim, _load_qpos, _replay_to_npz


def main(
  feasible_json: str = "../robot_project/dyadic/closedloop/scenario_set_mjlab_feasible.json",
  retarget_dir: str = "../data/retargeted_h1",
  out_dir: str = "mjlab_motions/dual_npz",
  input_fps: float = 30.0,
  output_fps: float = 50.0,
  device: str = "cuda:0",
):
  if device.startswith("cuda") and not torch.cuda.is_available():
    device = "cpu"
  clips = json.loads(Path(feasible_json).read_text())["scenarios"]
  out = Path(out_dir)
  out.mkdir(parents=True, exist_ok=True)
  todo = [c for c in clips if not (out / f"{c}_a.npz").exists()]
  print(f"{len(clips)} feasible pairs; {len(todo)} need conversion: {todo}")
  if not todo:
    return
  scene, sim, robot, joint_idx = _build_h1_sim(device, output_fps)
  for c in todo:
    src = Path(retarget_dir) / f"{c}.npz"
    qa = _load_qpos(str(src), "qpos_p1")
    qb = _load_qpos(str(src), "qpos_p2")
    assert qa.shape[0] == qb.shape[0]
    print(f"--- clip {c}: A {qa.shape} B {qb.shape} ---")
    _replay_to_npz(qa, str(out / f"{c}_a.npz"), robot, scene, sim, joint_idx,
                   input_fps, output_fps, check_velocity=True)
    _replay_to_npz(qb, str(out / f"{c}_b.npz"), robot, scene, sim, joint_idx,
                   input_fps, output_fps, check_velocity=True)
  print("DONE.")


if __name__ == "__main__":
  tyro.cli(main)
