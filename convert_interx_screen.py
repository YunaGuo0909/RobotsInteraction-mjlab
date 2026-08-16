"""Convert the 2334 Inter-X tier1 stabilized clips to mjlab dual motion NPZs.

Reads clip ids from interx_screen.json ("scenarios"), sources
data/retargeted_interx_stable/<clip>.npz (keys qpos_p1, qpos_p2 @ 30 fps),
writes <repo>/mjlab_motions/dual_npz/<clip>_{a,b}.npz at 50 fps with the
velocity-consistency assert. SKIP-EXISTING (both _a and _b present) so the
batch is retry-safe. Failures are logged and skipped, never abort the batch.

Inter-X clip ids are strings like G001T000A001R005 -> NO namespace collision
with InterHuman's integer ids already in dual_npz.
"""

from __future__ import annotations

import json
import traceback
from pathlib import Path

import torch
import tyro

import mjlab  # noqa: F401
from qpos_to_motion_npz import _build_h1_sim, _load_qpos, _replay_to_npz


def main(
  train_json: str = "../robot_project/dyadic/closedloop/interx_screen.json",
  retarget_dir: str = "../data/retargeted_interx_stable",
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
  print(f"{len(clips)} Inter-X clips from {retarget_dir}; skip-existing")
  scene, sim, robot, joint_idx = _build_h1_sim(device, output_fps)
  n_done = n_skip = n_fail = 0
  fails = []
  for i, c in enumerate(clips):
    pa = out / f"{c}_a.npz"
    pb = out / f"{c}_b.npz"
    if pa.exists() and pb.exists():
      n_skip += 1
      continue
    src = Path(retarget_dir) / f"{c}.npz"
    try:
      qa = _load_qpos(str(src), "qpos_p1")
      qb = _load_qpos(str(src), "qpos_p2")
      assert qa.shape[0] == qb.shape[0]
      _replay_to_npz(qa, str(pa), robot, scene, sim, joint_idx,
                     input_fps, output_fps, check_velocity=True)
      _replay_to_npz(qb, str(pb), robot, scene, sim, joint_idx,
                     input_fps, output_fps, check_velocity=True)
      n_done += 1
      if n_done % 50 == 0:
        print(f"  [{i + 1}/{len(clips)}] done={n_done} skip={n_skip} "
              f"fail={n_fail}", flush=True)
    except Exception as e:  # noqa: BLE001
      n_fail += 1
      fails.append((c, repr(e)))
      # remove any partial output so a retry re-attempts cleanly
      for p in (pa, pb):
        if p.exists():
          p.unlink()
      print(f"  FAIL {c}: {e}", flush=True)
      traceback.print_exc()
  print(f"DONE. converted={n_done} skipped={n_skip} failed={n_fail}")
  if fails:
    print("FAILURES:")
    for c, e in fails:
      print(f"  {c}: {e}")


if __name__ == "__main__":
  tyro.cli(main)
