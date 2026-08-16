"""Recollect expert VLA rollouts on the v16 300-clip library.

Thin wrapper over ``vla_collect.py`` that:
  * points the output at ``mjlab_motions/vla_data_v16/`` (``--out-dir``),
  * drives the v16 dual tracker (``model_31999.pt``) over the 300 clips in
    ``train_set_v16_candidates.json``, seeds 0 and 1,
  * writes shards ATOMICALLY (``<stem>.tmp.npz`` -> os.replace) so a killed
    process never leaves a half-written shard that skip-existing would trust,
  * skips shards that already exist AND load cleanly (resumable), and
  * optionally downscales the ego images (``--image-size``) if the disk
    estimate warrants it.

The heavy lifting (env build, policy load, ego cameras, per-tick recording)
is reused verbatim from ``vla_collect.rollout_and_record`` -- we only override
the module-level output dir and add the atomic/validated shard I/O + a caption
map built from the (v16-extended) real captions.

Smoke (1 clip, measures bytes/tick + disk estimate):
  MUJOCO_GL=egl uv run python vla_collect_v16.py smoke \
    --checkpoint-file logs/rsl_rl/h1_dual_tracking/2026-07-21_16-56-55/model_31999.pt

Full (retry supervisor calls this; it is itself resumable):
  MUJOCO_GL=egl uv run python vla_collect_v16.py collect \
    --checkpoint-file logs/rsl_rl/h1_dual_tracking/2026-07-21_16-56-55/model_31999.pt \
    --seeds 0 1
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import tyro

import vla_collect  # same dir
from vla_collect import REPO_ROOT, rollout_and_record  # noqa: F401
from mjlab.utils.torch import configure_torch_backends

MUJOCO_ROOT = REPO_ROOT.parent
V16_CANDIDATES = (
  MUJOCO_ROOT / "robot_project" / "dyadic" / "closedloop"
  / "train_set_v16_candidates.json"
)
CAPTIONS_REAL = MUJOCO_ROOT / "mjlab_motions" / "vla_captions_real.json"
DEFAULT_CKPT = "logs/rsl_rl/h1_dual_tracking/2026-07-21_16-56-55/model_31999.pt"
DEFAULT_TASK = "Mjlab-Tracking-Flat-Unitree-H1-Dual"


def _set_out_dir(out_dir: Path) -> None:
  """Redirect the collector's module-global output dir."""
  out_dir.mkdir(parents=True, exist_ok=True)
  vla_collect.VLA_DATA_DIR = out_dir


def _caption_map() -> dict[str, str]:
  """clip_id -> a single representative caption (first of the real caption set)."""
  out: dict[str, str] = {}
  if CAPTIONS_REAL.exists():
    raw = json.loads(CAPTIONS_REAL.read_text())
    for k, v in raw.items():
      out[str(k)] = (v[0] if isinstance(v, list) and v else
                     (v if isinstance(v, str) else "interact with your partner"))
  return out


def _shard_ok(path: Path) -> bool:
  """True iff the shard exists and loads (CRC-checks the two big arrays)."""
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


def _save_atomic(arrays: dict[str, np.ndarray], final: Path) -> int:
  """Write via a .tmp.npz sibling (savez won't re-append .npz) then os.replace."""
  tmp = final.with_suffix(".tmp.npz")
  np.savez_compressed(tmp, **cast(dict[str, Any], arrays))
  os.replace(tmp, final)
  return final.stat().st_size


def _maybe_downscale(arrays: dict[str, np.ndarray], size: int) -> dict[str, np.ndarray]:
  if size >= vla_collect.IMG_SIZE:
    return arrays
  from PIL import Image
  for key in ("images_a", "images_b"):
    ims = arrays[key]
    out = np.empty((ims.shape[0], size, size, 3), dtype=np.uint8)
    for i, im in enumerate(ims):
      out[i] = np.asarray(Image.fromarray(im).resize((size, size), Image.BILINEAR))
    arrays[key] = out
  return arrays


def _collect_one(
  clip_id: str, seed: int, checkpoint_file: str, task_id: str, device: str,
  image_size: int,
) -> dict:
  arrays, info, _ = rollout_and_record(
    clip_id, seed, checkpoint_file, task_id, device, save_check_frames=False
  )
  arrays = _maybe_downscale(arrays, image_size)
  final = vla_collect.VLA_DATA_DIR / f"{clip_id}_{seed}.npz"
  info["bytes"] = int(sum(a.nbytes for a in arrays.values()))
  info["bytes_on_disk"] = _save_atomic(arrays, final)
  info["path"] = str(final)
  return info


def collect(
  checkpoint_file: str = DEFAULT_CKPT,
  out_dir: str = str(MUJOCO_ROOT / "mjlab_motions" / "vla_data_v16"),
  clips_file: str = str(V16_CANDIDATES),
  clips: tuple[str, ...] = (),
  seeds: tuple[int, ...] = (0, 1),
  task_id: str = DEFAULT_TASK,
  image_size: int = vla_collect.IMG_SIZE,
  device: str | None = None,
) -> None:
  configure_torch_backends()
  device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  out = Path(out_dir)
  _set_out_dir(out)
  captions = _caption_map()

  if clips:
    clip_list = list(clips)
  else:
    manifest = json.loads(Path(clips_file).read_text())
    clip_list = [str(c) for c in manifest["scenarios"]]

  index_path = out / "index.json"
  index = []
  if index_path.exists():
    try:
      index = json.loads(index_path.read_text()).get("shards", [])
    except Exception:  # noqa: BLE001
      index = []
  done_stems = {f"{r['clip']}_{r['seed']}" for r in index}

  n_ok = n_new = n_err = 0
  for cid in clip_list:
    for seed in seeds:
      stem = f"{cid}_{seed}"
      final = out / f"{stem}.npz"
      if _shard_ok(final):
        n_ok += 1
        continue
      print(f"\n===== collect {stem} =====", flush=True)
      try:
        info = _collect_one(cid, seed, checkpoint_file, task_id, device, image_size)
        info["caption"] = captions.get(cid, "interact with your partner")
        if stem not in done_stems:
          index.append(info)
          done_stems.add(stem)
        n_new += 1
        print(json.dumps({k: info[k] for k in
                          ("clip", "seed", "clip_steps", "survived", "n_ticks",
                           "bytes_on_disk")}), flush=True)
      except Exception as e:  # noqa: BLE001
        import traceback
        n_err += 1
        print(f"[ERROR] {stem}: {e}\n{traceback.format_exc()}", flush=True)
      # persist index incrementally so a crash keeps progress.
      index_path.write_text(json.dumps(
        {"checkpoint": checkpoint_file, "task_id": task_id,
         "image_size": image_size, "n_clips": len(clip_list),
         "seeds": list(seeds), "shards": index}, indent=2))

  print(f"\nDONE: {n_ok} pre-existing, {n_new} new, {n_err} errors; "
        f"index -> {index_path}", flush=True)


def smoke(
  checkpoint_file: str = DEFAULT_CKPT,
  out_dir: str = str(MUJOCO_ROOT / "mjlab_motions" / "vla_data_v16"),
  clips: tuple[str, ...] = ("6971",),
  seed: int = 0,
  task_id: str = DEFAULT_TASK,
  image_size: int = vla_collect.IMG_SIZE,
  device: str | None = None,
) -> None:
  """Collect one clip end-to-end, verify shapes, print a full-run disk estimate."""
  configure_torch_backends()
  device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  _set_out_dir(Path(out_dir))
  infos = []
  for cid in clips:
    info = _collect_one(cid, seed, checkpoint_file, task_id, device, image_size)
    print(json.dumps({k: info[k] for k in
                      ("clip", "seed", "clip_steps", "survived", "n_ticks",
                       "bytes", "bytes_on_disk")}, indent=2), flush=True)
    infos.append(info)
  last = Path(infos[-1]["path"])
  with np.load(last) as z:
    print(f"\n--- shapes: {last.name} ---", flush=True)
    for k in z.files:
      print(f"  {k}: {z[k].shape} {z[k].dtype}", flush=True)
  # disk estimate: 300 clips x 2 seeds, extrapolate per-tick on-disk bytes.
  n_ticks = sum(i["n_ticks"] for i in infos)
  disk_per_tick = sum(i["bytes_on_disk"] for i in infos) / max(n_ticks, 1)
  raw_per_tick = sum(i["bytes"] for i in infos) / max(n_ticks, 1)
  # mean recorded ticks/shard from the v16 library: use this shard's ticks as a
  # per-second proxy and the 300-clip mean full-stand ~ upper-bound survival.
  mean_ticks_per_shard = n_ticks / len(infos)
  n_shards = 300 * 2
  est_ticks = mean_ticks_per_shard * n_shards
  print("\n--- disk estimate (300 clips x 2 seeds) ---", flush=True)
  print(json.dumps({
    "image_size": image_size,
    "raw_bytes_per_tick": round(raw_per_tick),
    "disk_bytes_per_tick": round(disk_per_tick),
    "mean_ticks_per_shard_smoke": round(mean_ticks_per_shard, 1),
    "est_total_ticks": round(est_ticks),
    "est_raw_gib": round(raw_per_tick * est_ticks / 1024**3, 2),
    "est_disk_gib": round(disk_per_tick * est_ticks / 1024**3, 2),
  }, indent=2), flush=True)


if __name__ == "__main__":
  tyro.extras.subcommand_cli_from_dict({"smoke": smoke, "collect": collect})
