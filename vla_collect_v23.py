"""v23: expert VLA-rollout collection on the Plan-1 strong-reaction set (2271
Inter-X + InterHuman clips).

Thin wrapper over ``vla_collect.rollout_and_record`` (the same collector used for
v16/v20 data), pointed at:
  * out dir       mjlab_motions/vla_data_v23/
  * clip manifest robot_project/dyadic/closedloop/plan1_v23_clips.json
  * caption map   mjlab_motions/vla_captions_v23.json (Plan-1 rich annotations)

Motion refs are read from mjlab_motions/dual_npz/<clip>_{a,b}.npz. Clips whose
dual_npz pair is missing are SKIPPED here (run convert_plan1_v23.py first to build
them from data/retargeted_{interx_stable,h1}). Both egos are rendered per shard;
the v23 dataset selects the reactor ego. Retry-safe / skip-existing / incremental
index.json, identical to vla_collect_v20.

  MUJOCO_GL=egl PYTHONUNBUFFERED=1 uv run python vla_collect_v23.py collect \
    --seeds 0 [--n 200] [--skip-rendered]
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import tyro

import vla_collect
from vla_collect import REPO_ROOT, rollout_and_record  # noqa: F401
from mjlab.utils.torch import configure_torch_backends

MUJOCO_ROOT = REPO_ROOT.parent
CLIPS_FILE = (MUJOCO_ROOT / "robot_project" / "dyadic" / "closedloop"
             / "plan1_v23_clips.json")
CAPTIONS_V23 = MUJOCO_ROOT / "mjlab_motions" / "vla_captions_v23.json"
DUAL_NPZ = MUJOCO_ROOT / "mjlab_motions" / "dual_npz"
DEFAULT_OUT = str(MUJOCO_ROOT / "mjlab_motions" / "vla_data_v23")
# Reuse already-rendered shards for these clips instead of re-rendering.
REUSE_DIRS = [MUJOCO_ROOT / "mjlab_motions" / "vla_data_interx",
              MUJOCO_ROOT / "mjlab_motions" / "vla_data_v16"]
DEFAULT_CKPT = str(
  REPO_ROOT / "logs" / "rsl_rl" / "h1_dual_tracking_noise"
  / "2026-07-29_15-37-33_v18a_noise" / "model_31999.pt")
DEFAULT_TASK = "Mjlab-Tracking-Flat-Unitree-H1-Dual"


def _set_out_dir(out_dir: Path) -> None:
  out_dir.mkdir(parents=True, exist_ok=True)
  vla_collect.VLA_DATA_DIR = out_dir


def _caption_map() -> dict[str, str]:
  out: dict[str, str] = {}
  if CAPTIONS_V23.exists():
    raw = json.loads(CAPTIONS_V23.read_text())
    for k, v in raw.items():
      out[str(k)] = (v[0] if isinstance(v, list) and v else
                     (v if isinstance(v, str) else "interact with your partner"))
  return out


def _shard_ok(path: Path) -> bool:
  if not path.exists():
    return False
  try:
    with np.load(path) as z:
      _ = z["images_a"].shape
      _ = z["chunk_a"][0]
      _ = z["proprio_a"][0]
    return True
  except Exception:  # noqa: BLE001
    return False


def _already_rendered(clip: str, seed: int) -> bool:
  for d in REUSE_DIRS:
    if _shard_ok(d / f"{clip}_{seed}.npz"):
      return True
  return False


def _save_atomic(arrays: dict[str, np.ndarray], final: Path) -> int:
  tmp = final.with_suffix(".tmp.npz")
  np.savez_compressed(tmp, **cast(dict[str, Any], arrays))
  os.replace(tmp, final)
  return final.stat().st_size


def _collect_one(clip_id, seed, checkpoint_file, task_id, device) -> dict:
  arrays, info, _ = rollout_and_record(
    clip_id, seed, checkpoint_file, task_id, device, save_check_frames=False)
  final = vla_collect.VLA_DATA_DIR / f"{clip_id}_{seed}.npz"
  info["bytes_on_disk"] = _save_atomic(arrays, final)
  info["path"] = str(final)
  return info


def collect(
  checkpoint_file: str = DEFAULT_CKPT,
  out_dir: str = DEFAULT_OUT,
  clips_file: str = str(CLIPS_FILE),
  seeds: tuple[int, ...] = (0,),
  n: int | None = None,
  skip_rendered: bool = True,
  task_id: str = DEFAULT_TASK,
  device: str | None = None,
) -> None:
  configure_torch_backends()
  device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  out = Path(out_dir)
  _set_out_dir(out)
  captions = _caption_map()

  man = json.loads(Path(clips_file).read_text())
  clip_list = [str(c) for c in man["scenarios"]]
  if n:
    clip_list = clip_list[:n]

  index_path = out / "index.json"
  index = []
  if index_path.exists():
    try:
      index = json.loads(index_path.read_text()).get("shards", [])
    except Exception:  # noqa: BLE001
      index = []
  done_stems = {f"{r['clip']}_{r['seed']}" for r in index}

  n_ok = n_new = n_err = n_skip_nomotion = n_skip_reuse = 0
  for cid in clip_list:
    for seed in seeds:
      stem = f"{cid}_{seed}"
      final = out / f"{stem}.npz"
      if _shard_ok(final):
        n_ok += 1
        done_stems.add(stem)
        continue
      if skip_rendered and _already_rendered(cid, seed):
        n_skip_reuse += 1
        continue
      if not ((DUAL_NPZ / f"{cid}_a.npz").exists()
              and (DUAL_NPZ / f"{cid}_b.npz").exists()):
        n_skip_nomotion += 1
        continue
      try:
        info = _collect_one(cid, seed, checkpoint_file, task_id, device)
        info["caption"] = captions.get(cid, "interact with your partner")
        if stem not in done_stems:
          index.append(info)
          done_stems.add(stem)
        n_new += 1
        print(json.dumps({k: info.get(k) for k in
                          ("clip", "seed", "clip_steps", "survived", "n_ticks",
                           "bytes_on_disk")}), flush=True)
      except Exception as e:  # noqa: BLE001
        import traceback
        n_err += 1
        print(f"[ERROR] {stem}: {e}\n{traceback.format_exc()}", flush=True)
      index_path.write_text(json.dumps(
        {"checkpoint": checkpoint_file, "task_id": task_id,
         "n_clips": len(clip_list), "seeds": list(seeds), "shards": index},
        indent=2))
  print(f"\nDONE: {n_ok} pre-existing, {n_new} new, {n_err} errors, "
        f"{n_skip_reuse} reuse-skipped, {n_skip_nomotion} no-motion-skipped; "
        f"index -> {index_path}", flush=True)


if __name__ == "__main__":
  tyro.extras.subcommand_cli_from_dict({"collect": collect})
