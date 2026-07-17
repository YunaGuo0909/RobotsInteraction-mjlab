"""Batch-convert all bilateral-candidate dyadic pairs to mjlab motion NPZs.

Reuses qpos_to_motion_npz.pair semantics but builds the H1 sim ONCE and replays
every pair through it (avoids re-compiling the scene per clip). Emits
dual_npz/<clip>_a.npz and dual_npz/<clip>_b.npz for each clip in the scenario set.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

import qpos_to_motion_npz as Q


def main(
  scenario_json: str = "../robot_project/dyadic/closedloop/scenario_set_bilateral.json",
  retarget_dir: str = "../data/retargeted_h1",
  out_dir: str = "../mjlab_motions/dual_npz",
  input_fps: float = 30.0,
  output_fps: float = 50.0,
  device: str = "cuda:0",
):
  if device.startswith("cuda") and not torch.cuda.is_available():
    device = "cpu"
  clips = json.load(open(scenario_json))["scenarios"]
  out = Path(out_dir)
  out.mkdir(parents=True, exist_ok=True)

  scene, sim, robot, joint_idx = Q._build_h1_sim(device, output_fps)

  summary = []
  for i, clip in enumerate(clips):
    src = Path(retarget_dir) / f"{clip}.npz"
    print(f"\n===== [{i + 1}/{len(clips)}] clip {clip} =====")
    qa = Q._load_qpos(str(src), "qpos_p1")
    qb = Q._load_qpos(str(src), "qpos_p2")
    assert qa.shape[0] == qb.shape[0]
    a_path = out / f"{clip}_a.npz"
    b_path = out / f"{clip}_b.npz"
    Q._replay_to_npz(
      qa, str(a_path), robot, scene, sim, joint_idx,
      input_fps, output_fps, check_velocity=True,
    )
    Q._replay_to_npz(
      qb, str(b_path), robot, scene, sim, joint_idx,
      input_fps, output_fps, check_velocity=True,
    )
    import numpy as np
    na = np.load(a_path)["joint_pos"].shape[0]
    summary.append((clip, qa.shape[0], na))

  print("\n===== SUMMARY (clip, src_frames@30, out_frames@50) =====")
  for c, sf, of in summary:
    print(f"  {c}: {sf} -> {of}")
  print(f"Total pairs converted: {len(summary)}")


if __name__ == "__main__":
  import tyro

  tyro.cli(main)
