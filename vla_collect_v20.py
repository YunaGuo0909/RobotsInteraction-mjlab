"""Expert VLA-rollout collection on the 874 Inter-X simple-interaction
clips (train_set_interx_feasible.json).

Thin wrapper over ``vla_collect.rollout_and_record``, pointed at:
  * out dir       mjlab_motions/vla_data_interx/
  * clip manifest robot_project/dyadic/closedloop/train_set_interx_feasible.json
  * caption map   mjlab_motions/vla_captions_interx.json (clip -> [captions],
    the rich Inter-X action-reaction annotations; index.json stores caption[0]).

Retry-safe: atomic <stem>.tmp.npz -> os.replace, skip-existing (validated load),
incremental index.json. Both egos recorded per shard. Tracker checkpoint is a
flag so the 20-clip smoke can A/B the hardened cerebellum vs the v16 tracker.

  # 20-clip smoke A/B (writes into a scratch subdir, prints survival fractions):
  MUJOCO_GL=egl uv run python vla_collect_v20.py smoke \
    --checkpoint-file <ckpt> --n 20 --out-dir <scratch>

  # full collect (detached; resumable):
  MUJOCO_GL=egl PYTHONUNBUFFERED=1 uv run python vla_collect_v20.py collect \
    --checkpoint-file <ckpt> --seeds 0
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import tyro

import vla_collect  # the base collector (same dir)
from vla_collect import REPO_ROOT, rollout_and_record  # noqa: F401
from mjlab.utils.torch import configure_torch_backends

MUJOCO_ROOT = REPO_ROOT.parent
FEASIBLE = (
  MUJOCO_ROOT / "robot_project" / "dyadic" / "closedloop"
  / "train_set_interx_feasible.json"
)
CAPTIONS_INTERX = MUJOCO_ROOT / "mjlab_motions" / "vla_captions_interx.json"
DEFAULT_OUT = str(MUJOCO_ROOT / "mjlab_motions" / "vla_data_interx")
# hardened cerebellum (v18-A noise) -- default deploy-matched tracker.
DEFAULT_CKPT = str(
  REPO_ROOT / "logs" / "rsl_rl" / "h1_dual_tracking_noise"
  / "2026-07-29_15-37-33_v18a_noise" / "model_31999.pt"
)
V16_CKPT = "logs/rsl_rl/h1_dual_tracking/2026-07-21_16-56-55/model_31999.pt"
# the hardened cerebellum was trained on the noise task; both share the same
# clean play env so either task id loads it, but the plain dual-multi task is the
# one rollout_and_record builds. Use it (clean, deterministic) for collection.
DEFAULT_TASK = "Mjlab-Tracking-Flat-Unitree-H1-Dual"


def _set_out_dir(out_dir: Path) -> None:
  out_dir.mkdir(parents=True, exist_ok=True)
  vla_collect.VLA_DATA_DIR = out_dir


def _caption_map() -> dict[str, str]:
  """clip -> representative caption (index 0, the val convention)."""
  out: dict[str, str] = {}
  if CAPTIONS_INTERX.exists():
    raw = json.loads(CAPTIONS_INTERX.read_text())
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


def _clip_list(clips_file: str, clips: tuple[str, ...],
               n: int | None, balanced: bool) -> list[str]:
  if clips:
    return list(clips)
  man = json.loads(Path(clips_file).read_text())
  per = man.get("per_clip", [])
  ids = [str(c) for c in man["scenarios"]]
  if n is None or n >= len(ids):
    return ids
  if balanced and per:
    # round-robin across categories for a balanced subsample.
    from collections import defaultdict, OrderedDict
    bycat: dict[str, list[str]] = defaultdict(list)
    cat = {str(r["clip"]): r.get("category", "?") for r in per}
    for cid in ids:
      bycat[cat.get(cid, "?")].append(cid)
    order = OrderedDict((k, iter(v)) for k, v in bycat.items())
    out: list[str] = []
    while len(out) < n and order:
      for k in list(order.keys()):
        try:
          out.append(next(order[k]))
        except StopIteration:
          del order[k]
        if len(out) >= n:
          break
    return out
  return ids[:n]


def collect(
  checkpoint_file: str = DEFAULT_CKPT,
  out_dir: str = DEFAULT_OUT,
  clips_file: str = str(FEASIBLE),
  clips: tuple[str, ...] = (),
  seeds: tuple[int, ...] = (0,),
  n: int | None = None,
  balanced: bool = True,
  task_id: str = DEFAULT_TASK,
  device: str | None = None,
) -> None:
  configure_torch_backends()
  device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  out = Path(out_dir)
  _set_out_dir(out)
  captions = _caption_map()
  clip_list = _clip_list(clips_file, clips, n, balanced)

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
        if stem not in done_stems:  # rebuild index entry for a pre-existing shard
          done_stems.add(stem)
        continue
      print(f"\n===== collect {stem} =====", flush=True)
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
  print(f"\nDONE: {n_ok} pre-existing, {n_new} new, {n_err} errors; "
        f"index -> {index_path}", flush=True)


def smoke(
  checkpoint_file: str = DEFAULT_CKPT,
  out_dir: str = str(MUJOCO_ROOT / "mjlab_motions" / "vla_data_interx_smoke"),
  n: int = 20,
  seed: int = 0,
  task_id: str = DEFAULT_TASK,
  device: str | None = None,
) -> None:
  """Collect n balanced clips, report per-clip survival fraction + a mean so the
  hardened-cerebellum vs v16-tracker choice is data-driven."""
  configure_torch_backends()
  device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  _set_out_dir(Path(out_dir))
  clip_list = _clip_list(str(FEASIBLE), (), n, True)
  fracs, rows = [], []
  for cid in clip_list:
    try:
      info = _collect_one(cid, seed, checkpoint_file, task_id, device)
      frac = info["survived"] / max(info["clip_steps"], 1)
      fracs.append(frac)
      rows.append({"clip": cid, "survived": info["survived"],
                   "clip_steps": info["clip_steps"], "frac": round(frac, 3),
                   "n_ticks": info["n_ticks"]})
      print(json.dumps(rows[-1]), flush=True)
    except Exception as e:  # noqa: BLE001
      print(f"[ERROR] {cid}: {e}", flush=True)
  full = sum(1 for f in fracs if f >= 0.99)
  print("\n=== SMOKE SUMMARY ===", flush=True)
  print(json.dumps({
    "checkpoint": checkpoint_file, "n": len(fracs),
    "mean_survival_frac": round(float(np.mean(fracs)), 3) if fracs else None,
    "n_full_survive": full,
    "full_survive_rate": round(full / max(len(fracs), 1), 3),
  }, indent=2), flush=True)


if __name__ == "__main__":
  tyro.extras.subcommand_cli_from_dict({"smoke": smoke, "collect": collect})
