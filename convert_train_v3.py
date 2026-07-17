"""Convert the train_set_v3 clips (SMOOTHED sources) to mjlab dual motion NPZs.

Reads clip ids from train_set_v3.json, sources data/retargeted_h1_smooth/, and
FORCE-overwrites <repo>/mjlab_motions/dual_npz/<clip>_{a,b}.npz (the ROOT-level
dir the multi-clip training task registers from). The 20 previously-converted
feasible clips are re-converted so training sees the smoothed references too.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import tyro

import mjlab  # noqa: F401
from qpos_to_motion_npz import _build_h1_sim, _load_qpos, _replay_to_npz


def main(
  train_json: str = "../robot_project/dyadic/closedloop/train_set_v3.json",
  retarget_dir: str = "../data/retargeted_h1_smooth",
  out_dir: str = "../mjlab_motions/dual_npz",
  input_fps: float = 30.0,
  output_fps: float = 50.0,
  device: str = "cuda:0",
):
  if device.startswith("cuda") and not torch.cuda.is_available():
    device = "cpu"
  clips = json.loads(Path(train_json).read_text())["scenarios"]
  out = Path(out_dir)
  out.mkdir(parents=True, exist_ok=True)
  print(f"{len(clips)} v3 clips; FORCE re-converting all from {retarget_dir}")
  scene, sim, robot, joint_idx = _build_h1_sim(device, output_fps)
  for i, c in enumerate(clips):
    src = Path(retarget_dir) / f"{c}.npz"
    qa = _load_qpos(str(src), "qpos_p1")
    qb = _load_qpos(str(src), "qpos_p2")
    assert qa.shape[0] == qb.shape[0]
    print(f"--- [{i + 1}/{len(clips)}] clip {c}: {qa.shape[0]} frames ---")
    _replay_to_npz(qa, str(out / f"{c}_a.npz"), robot, scene, sim, joint_idx,
                   input_fps, output_fps, check_velocity=True)
    _replay_to_npz(qb, str(out / f"{c}_b.npz"), robot, scene, sim, joint_idx,
                   input_fps, output_fps, check_velocity=True)
  print("DONE.")


if __name__ == "__main__":
  tyro.cli(main)
