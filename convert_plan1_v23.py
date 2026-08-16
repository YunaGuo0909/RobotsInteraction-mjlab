"""Build the mjlab motion NPZ pairs (dual_npz/<clip>_{a,b}.npz) that the v23
collector needs but that don't exist yet, for the Plan-1 action-reaction set.

Routes by source: interx -> data/retargeted_interx_stable, interhuman ->
data/retargeted_h1 (both carry qpos_p1/qpos_p2 @ 30 fps). Builds the H1 sim ONCE
(reusing qpos_to_motion_npz semantics) and FK-replays each missing pair to 50 fps.
Skip-existing, resumable.

  MUJOCO_GL=egl uv run python convert_plan1_v23.py [--n 300]
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import tyro

import qpos_to_motion_npz as Q

REPO_ROOT = Path(__file__).resolve().parent
MUJOCO_ROOT = REPO_ROOT.parent
PLAN1 = (MUJOCO_ROOT / "robot_project" / "dyadic" / "closedloop"
         / "plan1_action_reaction.json")
RETARGET = {"interx": MUJOCO_ROOT / "data" / "retargeted_interx_stable",
            "interhuman": MUJOCO_ROOT / "data" / "retargeted_h1"}
OUT = MUJOCO_ROOT / "mjlab_motions" / "dual_npz"


def main(n: int | None = None, input_fps: float = 30.0, output_fps: float = 50.0,
         device: str = "cuda:0") -> None:
  if device.startswith("cuda") and not torch.cuda.is_available():
    device = "cpu"
  clips = json.loads(PLAN1.read_text())["clips"]
  OUT.mkdir(parents=True, exist_ok=True)

  todo = []
  for e in clips:
    c = str(e["clip"])
    if (OUT / f"{c}_a.npz").exists() and (OUT / f"{c}_b.npz").exists():
      continue
    src = RETARGET[e["src"]] / f"{c}.npz"
    if src.exists():
      todo.append((c, src))
  if n:
    todo = todo[:n]
  print(f"[convert-v23] {len(todo)} pairs to build -> {OUT}", flush=True)
  if not todo:
    return

  scene, sim, robot, joint_idx = Q._build_h1_sim(device, output_fps)
  n_ok = n_err = 0
  for i, (clip, src) in enumerate(todo):
    print(f"\n===== [{i + 1}/{len(todo)}] {clip} =====", flush=True)
    try:
      qa = Q._load_qpos(str(src), "qpos_p1")
      qb = Q._load_qpos(str(src), "qpos_p2")
      assert qa.shape[0] == qb.shape[0]
      Q._replay_to_npz(qa, str(OUT / f"{clip}_a.npz"), robot, scene, sim,
                       joint_idx, input_fps, output_fps, check_velocity=True)
      Q._replay_to_npz(qb, str(OUT / f"{clip}_b.npz"), robot, scene, sim,
                       joint_idx, input_fps, output_fps, check_velocity=True)
      n_ok += 1
    except Exception as ex:  # noqa: BLE001
      import traceback
      n_err += 1
      print(f"[ERROR] {clip}: {ex}\n{traceback.format_exc()}", flush=True)
  print(f"\n[convert-v23] DONE {n_ok} ok, {n_err} errors", flush=True)


if __name__ == "__main__":
  tyro.cli(main)
